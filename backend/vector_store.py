import os

from dotenv import load_dotenv
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_community.document_compressors import FlashrankRerank
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, SparseVectorParams, VectorParams

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────

EMBEDDING_DIM = 1536          # text-embedding-3-small
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# Cosine-similarity floor used only for legacy (dense-only) collections.
# Chunks below this score are treated as contextually irrelevant noise.
RELEVANCE_THRESHOLD = 0.30

# ── Singletons ────────────────────────────────────────────────────────────────

base_embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2")
embedding_file_store = LocalFileStore("./embedding_cache/")
embeddings = CacheBackedEmbeddings.from_bytes_store(
    base_embeddings,
    embedding_file_store,
    namespace=base_embeddings.model,
    query_embedding_cache=True,
    key_encoder="blake2b",
)

# BM25 sparse encoder — Qdrant/bm25 model (~20 MB) is downloaded on first use.
sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

qdrant_client = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
    timeout=120,
)

# Cross-encoder re-ranker — ms-marco MiniLM model (~25 MB) downloaded on first use.
# top_n=20 covers the maximum 2k candidates we ever retrieve; callers slice to k.
_reranker = FlashrankRerank(top_n=20)

# HyDE (Hypothetical Document Embedding) LLM — low temperature so the passage is
# factual-sounding and domain-appropriate rather than creative.
_hyde_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

_HYDE_PROMPT = (
    "Write a concise 2–3 sentence passage from an academic paper or technical document "
    "that would directly answer the following question. "
    "Write only the passage itself — no preamble, no 'Answer:', no explanation.\n\n"
    "Question: {query}"
)

# Session → hybrid-support cache.  Populated once per session_id so that
# _is_hybrid_collection() never fires more than one extra Qdrant API call.
_hybrid_cache: dict[str, bool] = {}


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_collection_name(session_id: str) -> str:
    return f"papeer_{session_id.replace('-', '_')}"


def _is_hybrid_collection(session_id: str) -> bool:
    """Return True if the session collection has sparse-vector support (hybrid mode).

    Results are cached per session_id — collection schemas are immutable at runtime,
    so a single API call is enough for the lifetime of the process.
    """
    if session_id not in _hybrid_cache:
        collection_name = get_collection_name(session_id)
        if not qdrant_client.collection_exists(collection_name):
            _hybrid_cache[session_id] = False
        else:
            try:
                info = qdrant_client.get_collection(collection_name)
                _hybrid_cache[session_id] = bool(
                    getattr(info.config.params, "sparse_vectors", None)
                )
            except Exception:
                _hybrid_cache[session_id] = False
    return _hybrid_cache[session_id]


def _generate_hypothetical_document(query: str) -> str:
    """HyDE Stage 0: generate a short academic passage that hypothetically answers the query.

    Embedding this passage instead of the raw query maps the search into document
    space — academic text matches academic text much better than a short question does.
    """
    try:
        response = _hyde_llm.invoke(
            [{"role": "user", "content": _HYDE_PROMPT.format(query=query)}]
        )
        return response.content.strip()
    except Exception:
        return query  # graceful fallback: use original query if LLM call fails


# ── Collection ────────────────────────────────────────────────────────────────

def get_vectorstore(session_id: str) -> QdrantVectorStore:
    """Return the QdrantVectorStore for this session, creating the collection if needed.

    New collections are provisioned with a named dense vector AND a sparse BM25
    vector to enable Qdrant's native hybrid retrieval (RRF fusion).

    Existing legacy collections (dense-only, created before v0.2) are detected via
    the _is_hybrid_collection() check and served with a dense-only QdrantVectorStore
    so that old data remains accessible without a migration.
    """
    collection_name = get_collection_name(session_id)
    is_new = not qdrant_client.collection_exists(collection_name)

    if is_new:
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            },
            sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams()},
        )
        _hybrid_cache[session_id] = True  # pre-populate cache for new collections

    if _is_hybrid_collection(session_id):
        return QdrantVectorStore(
            client=qdrant_client,
            collection_name=collection_name,
            embedding=embeddings,
            sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name=DENSE_VECTOR_NAME,
            sparse_vector_name=SPARSE_VECTOR_NAME,
        )

    # Legacy dense-only fallback
    return QdrantVectorStore(
        client=qdrant_client,
        collection_name=collection_name,
        embedding=embeddings,
    )


# ── Public API ────────────────────────────────────────────────────────────────

def add_paper(docs: list[Document], session_id: str) -> None:
    get_vectorstore(session_id).add_documents(docs)


def list_papers(session_id: str) -> list[str]:
    collection_name = get_collection_name(session_id)
    if not qdrant_client.collection_exists(collection_name):
        return []
    seen: set[str] = set()
    titles: list[str] = []
    offset = None
    while True:
        points, offset = qdrant_client.scroll(
            collection_name=collection_name,
            with_payload=True,
            limit=100,
            offset=offset,
        )
        for point in points:
            title = (point.payload or {}).get("metadata", {}).get("title")
            if title and title not in seen:
                seen.add(title)
                titles.append(title)
        if offset is None:
            break
    return titles


def search(query: str, session_id: str, k: int = 4) -> list[Document]:
    """Four-stage retrieval pipeline: HyDE → hybrid retrieval → score filter → re-rank.

    Stage 0 — HyDE (Hypothetical Document Embedding):
      A small LLM generates a hypothetical 2-3 sentence answer passage.
      This passage is used for Stage 1 retrieval because dense embeddings of
      academic text match other academic text much better than a short question does,
      reducing the query-document distribution mismatch inherent in dense retrieval.
      The *original* query is preserved for Stage 2 re-ranking.

    Stage 1 — Retrieval (2k candidates):
      • Hybrid collections: Qdrant RRF merges BM25 and dense cosine scores.
      • Legacy dense-only collections: cosine similarity with RELEVANCE_THRESHOLD floor.

    Stage 2 — Cross-encoder re-ranking:
      Candidates are scored by ms-marco MiniLM using the original query,
      demoting false positives that passed embedding-space filtering.

    Returns the top-k documents ordered by cross-encoder score.
    """
    fetch_k = min(k * 2, 20)

    # Stage 0: generate hypothetical answer for better retrieval
    hyde_doc = _generate_hypothetical_document(query)

    vs = get_vectorstore(session_id)

    # Stage 1: candidate retrieval using the hypothetical document
    if _is_hybrid_collection(session_id):
        candidates = vs.similarity_search(hyde_doc, k=fetch_k)
    else:
        results = vs.similarity_search_with_score(hyde_doc, k=fetch_k)
        candidates = [doc for doc, score in results if score >= RELEVANCE_THRESHOLD]
        if not candidates:
            candidates = [doc for doc, _ in results]

    if not candidates:
        return []

    # Stage 2: cross-encoder re-ranking using the ORIGINAL query
    reranked = _reranker.compress_documents(documents=candidates, query=query)
    return list(reranked)[:k]
