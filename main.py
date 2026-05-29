"""
Papeer — FastAPI backend  (v0.2)

Start:
    uv run python main.py
    # or with hot-reload:
    uv run uvicorn main:app --reload --port 8000

The browser UI is served at http://localhost:8000
API docs at http://localhost:8000/docs
"""

import asyncio
import json
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from backend.btw_handler import handle_btw
from backend.paper_loader import load_arxiv, load_document, load_webpage
from backend.rag_graph import build_graph, serialize_state
from backend.vector_store import add_paper, list_papers

load_dotenv()

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Papeer — Research Paper Assistant",
    description="Agentic RAG for exploring and verifying academic papers.",
    version="0.2.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# LangGraph graph compiled once and shared across all requests.
_graph = build_graph()

SESSIONS_FILE = Path("sessions.json")
_rename_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


# ── Session helpers ───────────────────────────────────────────────────────────

def _load_sessions() -> dict:
    try:
        return json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_sessions(sessions: dict) -> None:
    SESSIONS_FILE.write_text(json.dumps(sessions, indent=2), encoding="utf-8")


def _generate_session_name(first_message: str) -> str:
    try:
        resp = _rename_llm.invoke([
            {
                "role": "system",
                "content": (
                    "Generate a concise 3-5 word title for a research chat session "
                    "based on the user's first message. Return only the title, "
                    "no punctuation at the end, no quotes."
                ),
            },
            {"role": "user", "content": first_message[:500]},
        ])
        return resp.content.strip()
    except Exception:
        return "New Session"


def _build_initial_state(prompt: str, session_id: str) -> dict:
    return {
        "messages": [HumanMessage(content=prompt)],
        "session_id": session_id,
        "query": prompt,
        "route": None,
        "retrieved_docs": [],
        "retrieval_attempts": 0,
        "claim_verdict": None,
        "claim_source": None,
        "superseding_papers": [],
        "answer": None,
        "is_relevant": None,
        "rewrite_count": 0,
        "citations": None,
    }


# ── Frontend ──────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def serve_ui():
    return FileResponse("frontend/index.html")


# ── Sessions API ──────────────────────────────────────────────────────────────

@app.get("/api/sessions", summary="List all sessions")
async def list_sessions():
    sessions = _load_sessions()
    return sorted(sessions.values(), key=lambda s: s["created_at"], reverse=True)


@app.post("/api/sessions", status_code=201, summary="Create a new session")
async def create_session():
    sessions = _load_sessions()
    sid = str(uuid.uuid4())
    sessions[sid] = {
        "id": sid,
        "name": "New Session",
        "created_at": datetime.now().isoformat(),
        "is_named": False,
    }
    _save_sessions(sessions)
    return sessions[sid]


# ── Papers API ────────────────────────────────────────────────────────────────

@app.get("/api/sessions/{session_id}/papers", summary="List papers in session")
async def get_papers(session_id: str):
    try:
        return list_papers(session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/sessions/{session_id}/papers", summary="Add a paper to a session")
async def upload_paper(
    session_id: str,
    source_type: str = Form(..., description="'file', 'url', or 'arxiv'"),
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    arxiv_query: Optional[str] = Form(None),
):
    """Ingest a paper from a file upload, a URL, or an ArXiv ID / title query."""
    try:
        if source_type == "file" and file:
            suffix = Path(file.filename or "upload").suffix or ".pdf"
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(await file.read())
                    tmp_path = tmp.name
                docs = load_document(tmp_path)
                for doc in docs:
                    doc.metadata.setdefault("title", Path(file.filename or "upload").stem)
                add_paper(docs, session_id)
                return {"status": "ok", "title": Path(file.filename or "upload").stem}
            finally:
                if tmp_path:
                    Path(tmp_path).unlink(missing_ok=True)

        elif source_type == "url" and url:
            docs = load_webpage(url.strip())
            title = (docs[0].metadata.get("title") or url[:60]) if docs else url[:60]
            add_paper(docs, session_id)
            return {"status": "ok", "title": title}

        elif source_type == "arxiv" and arxiv_query:
            docs = load_arxiv(arxiv_query.strip())
            title = (docs[0].metadata.get("title") or arxiv_query) if docs else arxiv_query
            add_paper(docs, session_id)
            return {"status": "ok", "title": title}

        raise HTTPException(status_code=400, detail="Invalid source_type or missing fields.")

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Chat API (SSE streaming) ──────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    is_first_message: bool = False


@app.post("/api/sessions/{session_id}/chat", summary="Send a message (SSE stream)")
async def chat(session_id: str, req: ChatRequest):
    """
    Returns a Server-Sent Event stream. Event types:

    - `session_name`  – fired first if the session was just auto-named
    - `token`         – one streamed token from generate_answer_node
    - `done`          – final payload: `{answer, state, citations}`
    - `error`         – `{message}` on failure
    """
    sessions = _load_sessions()
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found.")

    # Auto-rename on the first message in a session
    if req.is_first_message and not sessions[session_id].get("is_named"):
        name = _generate_session_name(req.message)
        sessions[session_id]["name"] = name
        sessions[session_id]["is_named"] = True
        _save_sessions(sessions)
    else:
        name = None

    input_state = _build_initial_state(req.message, session_id)
    config = {"configurable": {"thread_id": session_id}}
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def _run_graph() -> None:
        try:
            for chunk, meta in _graph.stream(input_state, config, stream_mode="messages"):
                if (
                    meta.get("langgraph_node") == "generate_answer"
                    and getattr(chunk, "content", None)
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, ("token", chunk.content))
            final = _graph.get_state(config).values
            loop.call_soon_threadsafe(queue.put_nowait, ("done", final))
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))

    threading.Thread(target=_run_graph, daemon=True).start()

    async def event_stream():
        if name:
            yield f"data: {json.dumps({'type': 'session_name', 'name': name})}\n\n"
        while True:
            kind, data = await queue.get()
            if kind == "token":
                yield f"data: {json.dumps({'type': 'token', 'content': data})}\n\n"
            elif kind == "done":
                snap = serialize_state(data)
                citations = data.get("citations") or []
                answer = data.get("answer") or ""
                yield f"data: {json.dumps({'type': 'done', 'answer': answer, 'state': snap, 'citations': citations})}\n\n"
                break
            else:
                yield f"data: {json.dumps({'type': 'error', 'message': data})}\n\n"
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── /btw API (SSE streaming) ──────────────────────────────────────────────────

class BtwRequest(BaseModel):
    query: str


@app.post("/api/btw", summary="Off-topic /btw side channel (SSE stream)")
async def btw_endpoint(req: BtwRequest):
    """Stream a web-searched answer for an off-topic question without saving it."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def _run() -> None:
        try:
            for chunk in handle_btw(req.query):
                loop.call_soon_threadsafe(queue.put_nowait, chunk)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=_run, daemon=True).start()

    async def event_stream():
        while True:
            chunk = await queue.get()
            if chunk is None:
                break
            yield f"data: {json.dumps({'type': 'token', 'content': chunk})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── History API ───────────────────────────────────────────────────────────────

@app.get("/api/sessions/{session_id}/history", summary="Get session chat history")
async def get_history(session_id: str):
    """Returns the conversation history from the SQLite LangGraph checkpointer."""
    config = {"configurable": {"thread_id": session_id}}
    try:
        state = _graph.get_state(config)
        if not state or not state.values:
            return []
        history = []
        for msg in state.values.get("messages", []):
            name = type(msg).__name__
            content = msg.content if isinstance(msg.content, str) else ""
            if name == "HumanMessage" and content:
                history.append({"role": "user", "content": content})
            elif name in ("AIMessage", "AIMessageChunk") and content:
                history.append({"role": "assistant", "content": content})
        return history
    except Exception:
        return []


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
