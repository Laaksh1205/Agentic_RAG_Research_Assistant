# Papeer — Research Paper Assistant

A conversational AI assistant for students and researchers to upload, explore, and verify academic papers through natural language chat.

---

## Project Description

Papeer is a Retrieval-Augmented Generation (RAG) application built with LangGraph, LangChain, FastAPI, and a custom single-page frontend. Users upload research papers (PDF, TXT, Markdown, web URL, or ArXiv ID) into isolated sessions, then ask questions about them. The system routes each query intelligently — answering directly from paper content, searching the web for current developments, or verifying whether a claim from a paper has been superseded by newer research.

The retrieval pipeline uses **HyDE** (Hypothetical Document Embedding), **hybrid BM25 + dense search** (Qdrant RRF), and a **cross-encoder re-ranker** (ms-marco MiniLM). Answers include **inline numbered citations** linking each fact to its source paper.

---

## Target Users

- **Students** reading and trying to understand dense academic papers
- **Researchers** who want to quickly cross-reference claims across multiple papers
- **Literature reviewers** checking whether findings or methods from older papers still hold today
- **Anyone** who wants a conversational interface to a set of documents without manual reading

---

## Features

| Feature | Description |
|---|---|
| **Paper Q&A** | Ask questions about uploaded papers; the system retrieves relevant chunks and generates grounded answers with inline numbered citations [1] [2] |
| **Inline Citation Tracking** | Every retrieved answer maps facts to source papers with [1] [2] style inline citations and a **Sources:** footer — citations are tracked in graph state |
| **Claim Verification** | Ask the assistant to verify a claim — it searches the web and ArXiv to determine if the claim is current or superseded, and returns links to newer papers if applicable |
| **Web Search** | For questions about current developments or explicit search requests, live Tavily results are incorporated |
| **Direct Answers** | General knowledge questions are answered without retrieval or web calls |
| **`/btw` Command** | A side-channel for off-topic questions outside the session context. The LLM decides to answer directly or search the web. These exchanges are **not stored in session history** |
| **Multi-session UI** | Open multiple independent sessions simultaneously, each with its own paper collection and conversation history |
| **Auto Session Naming** | Session titles are automatically generated (3–5 words) from the first message using the LLM |
| **Multiple Paper Sources** | Load papers via file upload (PDF, TXT, MD), web URL, or ArXiv ID/title search |
| **Graph State Inspector** | Each assistant turn exposes an expandable JSON view of the LangGraph state for debugging |
| **Streaming Responses** | Assistant responses stream token-by-token via Server-Sent Events with a live cursor animation |

---

## How to Use

### 1. Start a session
Launch the app and a default session is created automatically. Use **New Chat** in the sidebar to start additional sessions.

### 2. Upload papers
In the sidebar, choose one of three loading methods:
- **File Upload** — drag and drop a PDF, TXT, or MD file
- **Web URL** — paste one or more URLs (one per line)
- **ArXiv** — enter a paper title or ArXiv ID (e.g. `2303.08774`)

Loaded papers are listed under "Loaded Papers" in the sidebar.

### 3. Ask questions
Type in the chat input. Example queries:
- *"What methodology does the paper use for evaluation?"*
- *"Verify the claim that encoder-decoder models are the best approach for translation."*
- *"What are the latest developments in diffusion models?"*

### 4. Use `/btw` for off-topic questions
Prefix any message with `/btw` to ask a question outside the current paper context. These exchanges are not saved to the session:
```
/btw What is the difference between RLHF and DPO?
```

---

## Installation

Papeer uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Clone the repository
git clone <repo-url>
cd rag-papeer-project

# Install all dependencies (first run downloads BM25 + cross-encoder models ~45 MB)
uv sync

# Copy the example env file and fill in your keys
cp .env.example .env

# ── Primary: FastAPI + browser UI (recommended) ──────────────────────────────
uv run python main.py
# → http://localhost:8000

# or with hot-reload during development:
uv run uvicorn main:app --reload --port 8000

# ── Legacy: Streamlit interface ───────────────────────────────────────────────
uv run streamlit run app.py
```

To add a new dependency:
```bash
uv add <package-name>
```

To run a backend module directly (useful during development):
```bash
uv run python -m backend.<module_name>
```

---

## Required API Keys

All keys are loaded from a `.env` file in the project root via `python-dotenv`.

| Variable | Purpose | Where to Get It |
|---|---|---|
| `OPENAI_API_KEY` | LLM inference (`gpt-5-mini`) and embeddings (`text-embedding-3-small`) | [platform.openai.com](https://platform.openai.com) |
| `TAVILY_API_KEY` | Web search for current developments and claim verification | [tavily.com](https://tavily.com) |
| `QDRANT_URL` | Qdrant Cloud endpoint for the vector store | [cloud.qdrant.io](https://cloud.qdrant.io) |
| `QDRANT_API_KEY` | Authentication for Qdrant Cloud | [cloud.qdrant.io](https://cloud.qdrant.io) |
| `LANGCHAIN_API_KEY` *(optional)* | LangSmith observability — traces every LLM call and graph node | [smith.langchain.com](https://smith.langchain.com) |

`.env` file format:
```env
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your-qdrant-api-key

# Optional: enable LangSmith tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls_...
LANGCHAIN_PROJECT=papeer-rag
```

---

## Architecture

```
app.py (Streamlit UI)
│
├── backend/rag_graph.py       — LangGraph RAG workflow (router → retrieve/verify/direct → answer)
├── backend/btw_handler.py     — Off-topic /btw handler (streaming, not stored in history)
├── backend/vector_store.py    — Qdrant Cloud vector store with cached embeddings
├── backend/paper_loader.py    — Multi-source paper loader (PDF, TXT, MD, URL, ArXiv)
└── backend/models.py          — Pydantic models for routing and structured LLM outputs
```

### RAG Graph Decision Flow

```
User Query
    │
    ▼
 Router (LLM)
    │
    ├── direct_answer ──────────────────────────► Generate Answer
    │
    ├── retrieve ──► Agent (retriever + web tools) ──► Relevancy Check
    │                        │                              │
    │                        │◄── Query Rewrite (max 3) ────┘
    │                        └──────────────────────────────► Generate Answer
    │
    └── verify_claim ──► Web Search + ArXiv Search ──► Verdict + Paper Links
```

---

## How the Project Is Production Optimized

| Optimization | Details |
|---|---|
| **Embedding cache** | `CacheBackedEmbeddings` writes to `./embedding_cache/` so identical text is never re-embedded across sessions — reduces OpenAI API calls and latency |
| **Session isolation** | Each session gets its own Qdrant collection (`papeer_{session_id}`) and a separate LangGraph SQLite checkpointer thread — prevents cross-session data leakage |
| **Graph caching** | The LangGraph graph is built once with `@st.cache_resource` and reused across all Streamlit reruns |
| **Streaming responses** | `graph.stream()` is used with message mode so responses appear token-by-token rather than waiting for the full generation |
| **Session persistence** | `sessions.json` persists session metadata; SQLite stores full conversation state — app restarts restore the previous session seamlessly |
| **Temp file cleanup** | Uploaded files are written to a temp path, processed, then deleted regardless of success or failure |
| **Async evaluation** | The evaluation pipeline uses throttled concurrency (3 workers, 5 s throttle) to stay within API rate limits |
| **ArXiv reliability** | Claim verification uses two targeted Tavily searches (general web + `site:arxiv.org`) instead of the `arxiv` Python library, which had reliability issues |
| **Score-threshold retrieval** | `search()` retrieves `2k` candidates with cosine similarity scores and discards chunks below `RELEVANCE_THRESHOLD=0.30` — reduces contextually irrelevant noise in retrieved passages |

---

## Observability

Papeer integrates with [LangSmith](https://smith.langchain.com) for full trace visibility across every LangGraph node, LLM call, and tool invocation.

To enable:
1. Get a free API key at [smith.langchain.com](https://smith.langchain.com)
2. Set the following in your `.env`:
   ```env
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_API_KEY=ls_...
   LANGCHAIN_PROJECT=papeer-rag
   ```
3. Run the app normally — all traces appear in the LangSmith dashboard under the `papeer-rag` project

Each graph run produces a named trace with spans for: **Router**, **Agent**, **RelevancyCheck**, **QueryRewrite**, **VerifyClaim**, and **GenerateAnswer** — making it straightforward to identify latency bottlenecks and trace failure cases.

---

## Constraints and Why

| Constraint | Why |
|---|---|
| **Max 3 query rewrites** | The RAG graph caps query rewrites at 3 retries before falling back to a plain LLM answer. Without this cap, ambiguous or unanswerable queries would loop indefinitely, burning API tokens and blocking the user |
| **Chunk size 1000 / overlap 200** | Balances retrieval precision (smaller = more focused) against context preservation across chunk boundaries. The 200-char overlap ensures sentences split across chunks are still retrievable |
| **Tavily max 3 results for `/btw`** | Keeps the context window manageable for side-channel queries that are intentionally lightweight and unsaved |
| **`/btw` exchanges not stored** | These are deliberately out-of-context questions. Storing them would pollute session history and confuse the LLM's understanding of the paper-focused conversation |
| **Session-scoped Qdrant collections** | Prevents papers from one session leaking into another. Each collection is namespaced by session UUID |
| **Claim verification uses two searches** | A general web search catches blog posts and news; an `arxiv.org`-targeted search catches academic superseding work. One search alone misses one of these two important source types |
| **`k=4` default retrieval chunks** | Balances context richness against prompt length. Too few chunks miss relevant content; too many dilute focus and increase cost |

---

## Evaluation

Papeer includes an automated RAG evaluation pipeline (`evaluate.py`) built on [DeepEval](https://github.com/confident-ai/deepeval).

### Metrics (threshold: 0.7)

| Metric | What It Measures |
|---|---|
| **Contextual Precision** | Are the retrieved chunks relevant to the query? |
| **Contextual Recall** | Does the retrieved context cover all expected information? |
| **Contextual Relevancy** | Is the context relevant to both the input and the expected output? |
| **Answer Relevancy** | Does the generated answer actually address the question? |
| **Faithfulness** | Is the answer grounded in the retrieved context (no hallucination)? |

### Running Evaluation

```bash
uv run python evaluate.py
```

- On first run, synthetic golden test cases are generated from `documents/Openclaw_Research_Report.pdf` and cached to `goldens.json`
- Results are written to `eval_results.json` with per-test metric scores, pass/fail status, failure reasons, and case type (`synthetic` / `manual`)
- Subsequent runs reuse cached goldens unless `goldens.json` is deleted

### Test Case Coverage

| Type | Count | What It Tests |
|---|---|---|
| **Synthetic** (LLM-generated) | 10 | Factual Q&A across 5 document contexts, 2 goldens each |
| **Manual — out of scope** | 2 | Graceful fallback when answer is not in papers |
| **Manual — partial scope** | 1 | System acknowledges gaps (e.g. no CVE IDs) rather than hallucinating |
| **Manual — multi-chunk synthesis** | 1 | Aggregating facts across three or more report sections |
| **Manual — specific detail** | 1 | Precision retrieval of a narrow fact (VPS cost range) |
| **Total** | **15** | |

### Results (Baseline — Dense-Only Retrieval)

> [!NOTE]
> Results below are from the initial dense-only retrieval baseline (before hybrid BM25+dense search
> and cross-encoder re-ranking were added). Re-run `uv run python evaluate.py` to see updated scores.

| Metric | Avg Score | Pass Rate | Threshold |
|---|---|---|---|
| Contextual Precision | **0.98** | 9 / 9 ✅ | 0.7 |
| Contextual Recall | **1.00** | 9 / 9 ✅ | 0.7 |
| Contextual Relevancy | **0.55** | 4 / 9 ⚠️ | 0.7 |
| Answer Relevancy | **0.99** | 9 / 9 ✅ | 0.7 |
| Faithfulness | **0.98** | 9 / 9 ✅ | 0.7 |

**Contextual Relevancy was the primary gap.** The system retrieved factually accurate chunks (Precision 0.98, Recall 1.00) and generated grounded answers (Faithfulness 0.98), but a large share of retrieved passages were topically adjacent rather than directly on-topic — evident in scores as low as 0.09 on broad multi-section documents.

**Root cause:** plain cosine-similarity retrieval (`k=4`) has no keyword-overlap signal, so queries with specific terminology miss the most relevant chunks in favour of semantically near-by noise. This is addressed by:
1. **Hybrid BM25 + dense retrieval** — Qdrant RRF requires both keyword overlap (BM25) and semantic similarity (dense); passages must satisfy both signals.
2. **Cross-encoder re-ranking** — all candidates are re-scored by a joint query-document model (ms-marco MiniLM) that demotes false positives.

