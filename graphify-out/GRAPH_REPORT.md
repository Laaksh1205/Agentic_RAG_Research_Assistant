# Graph Report - rag-papeer-project  (2026-05-29)

## Corpus Check
- 11 files · ~22,009 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 153 nodes · 210 edges · 12 communities
- Extraction: 87% EXTRACTED · 13% INFERRED · 0% AMBIGUOUS · INFERRED: 27 edges (avg confidence: 0.75)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `dc8b4676`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- [[_COMMUNITY_Multi-Source Paper Loaders & ArXiv Parsing|Multi-Source Paper Loaders & ArXiv Parsing]]
- [[_COMMUNITY_LangGraph RAG Workflow & Decision Routing|LangGraph RAG Workflow & Decision Routing]]
- [[_COMMUNITY_Multi-Session Qdrant Vector Store & btw Sidebar|Multi-Session Qdrant Vector Store & /btw Sidebar]]
- [[_COMMUNITY_Streamlit User Interface & State Management|Streamlit User Interface & State Management]]
- [[_COMMUNITY_Pydantic Models & State Schemas|Pydantic Models & State Schemas]]
- [[_COMMUNITY_DeepEval Evaluation & OpenClaw Security Case Study|DeepEval Evaluation & OpenClaw Security Case Study]]
- [[_COMMUNITY_Docker Deployment & AWS EC2 Infrastructure|Docker Deployment & AWS EC2 Infrastructure]]
- [[_COMMUNITY_Application Entry Point (main.py)|Application Entry Point (main.py)]]
- [[_COMMUNITY_Community 9|Community 9]]
- [[_COMMUNITY_Community 10|Community 10]]
- [[_COMMUNITY_Community 11|Community 11]]

## God Nodes (most connected - your core abstractions)
1. `load_document()` - 8 edges
2. `get_vectorstore()` - 8 edges
3. `Docker Deployment Guide` - 8 edges
4. `main()` - 7 edges
5. `search()` - 7 edges
6. `How to Login to Qdrant Cloud (Free Tier) and Get Your Credentials` - 7 edges
7. `upload_paper()` - 6 edges
8. `chat()` - 6 edges
9. `_stamp_title()` - 6 edges
10. `_is_hybrid_collection()` - 6 edges

## Surprising Connections (you probably didn't know these)
- `Session Isolation` --conceptually_related_to--> `get_collection_name()`  [INFERRED]
  README.md → backend/vector_store.py
- `Embedding Cache` --conceptually_related_to--> `get_vectorstore()`  [INFERRED]
  README.md → backend/vector_store.py
- `Off-topic Side Channel (/btw)` --conceptually_related_to--> `handle_btw()`  [INFERRED]
  README.md → backend/btw_handler.py
- `Query Rewrite Limit` --conceptually_related_to--> `query_rewrite_node()`  [INFERRED]
  README.md → backend/rag_graph.py
- `Claim Verification Flow` --conceptually_related_to--> `verify_claim_node()`  [INFERRED]
  README.md → backend/rag_graph.py

## Hyperedges (group relationships)
- **Isolated Multi-Session Qdrant Architecture** — backend_vector_store_get_collection_name, backend_vector_store_get_vectorstore, rag_papeer_project_readme_session_isolation, rag_papeer_project_qdrant_login_steps_endpoint_url [INFERRED 0.95]
- **LangGraph Agentic Decision Routing Workflow** — backend_rag_graph_router_node, backend_rag_graph_retrieve_from_vectorstore, backend_rag_graph_web_search, backend_rag_graph_relevancy_check_node, backend_rag_graph_query_rewrite_node, backend_rag_graph_verify_claim_node, backend_rag_graph_generate_answer_node, rag_papeer_project_graph_decision_flow [INFERRED 0.95]
- **OpenClaw (Moltbot) Case Study and Security Audit** — documents_openclaw_research_report_trademark_dispute, documents_openclaw_research_report_plaintext_secrets, documents_openclaw_research_report_security_vulnerabilities, documents_openclaw_research_report_rebranding_timeline [INFERRED 0.95]

## Communities (12 total, 0 thin omitted)

### Community 0 - "Multi-Source Paper Loaders & ArXiv Parsing"
Cohesion: 0.19
Nodes (18): _arxiv_api_lookup(), _arxiv_search(), _extract_arxiv_id(), load_arxiv(), _load_arxiv_by_id(), load_document(), load_markdown(), load_pdf() (+10 more)

### Community 1 - "LangGraph RAG Workflow & Decision Routing"
Cohesion: 0.16
Nodes (12): BtwRouteDecision, ClaimVerificationResult, RelevancyDecision, RouterDecision, SupersedingPaper, RAGState, Convert a RAGState values dict to a JSON-serialisable snapshot.      Truncates, RetrieverInput (+4 more)

### Community 2 - "Multi-Session Qdrant Vector Store & /btw Sidebar"
Cohesion: 0.22
Nodes (14): add_paper(), _generate_hypothetical_document(), get_collection_name(), get_vectorstore(), _is_hybrid_collection(), list_papers(), Return the QdrantVectorStore for this session, creating the collection if needed, Three-stage retrieval pipeline: hybrid retrieval → score filter → cross-encoder (+6 more)

### Community 3 - "Streamlit User Interface & State Management"
Cohesion: 0.21
Nodes (9): build_graph(), create_session(), generate_session_name(), get_graph(), load_session_chats(), maybe_rename_session(), save_sessions(), switch_session() (+1 more)

### Community 4 - "Pydantic Models & State Schemas"
Cohesion: 0.18
Nodes (9): handle_btw(), Off-topic side channel — never touches the vector store or checkpointer., query_rewrite_node(), verify_claim_node(), Off-topic Side Channel (/btw), Claim Verification Flow, Embedding Cache, Query Rewrite Limit (+1 more)

### Community 5 - "DeepEval Evaluation & OpenClaw Security Case Study"
Cohesion: 0.24
Nodes (9): Plaintext Secrets Storage Vulnerability, Rebranding Timeline (Clawdbot -> Moltbot -> OpenClaw), Arbitrary Code Execution Risk, Anthropic Trademark Dispute, generate_goldens(), load_goldens(), main(), Invoke the RAG graph and return (answer, retrieval_context_chunks). (+1 more)

### Community 6 - "Docker Deployment & AWS EC2 Infrastructure"
Cohesion: 0.5
Nodes (4): Search the web for current or supplementary information using Tavily., Search the web for current or supplementary information using Tavily., Search the web for current or supplementary information using Tavily., web_search()

### Community 7 - "Application Entry Point (main.py)"
Cohesion: 0.15
Nodes (16): btw_endpoint(), BtwRequest, _build_initial_state(), chat(), ChatRequest, create_session(), _generate_session_name(), get_history() (+8 more)

### Community 9 - "Community 9"
Cohesion: 0.09
Nodes (21): Accessing the app, code:bash (docker build -t <your-image-name> .), code:bash (# View running containers), code:bash (docker build -t rag-paper-app .), code:bash (docker login), code:bash (docker tag <your-image-name> <your-dockerhub-username>/<your), code:bash (docker tag rag-paper-app john/rag-paper-app:latest), code:bash (docker push <your-dockerhub-username>/<your-image-name>:<tag) (+13 more)

### Community 10 - "Community 10"
Cohesion: 0.17
Nodes (11): code:block1 (https://xxxx-xxxx-xxxx.us-east-1-0.aws.cloud.qdrant.io:6333), code:env (QDRANT_URL=https://xxxx-xxxx-xxxx.us-east-1-0.aws.cloud.qdra), Qdrant Endpoint & API Key Configuration, Qdrant Free Tier Cluster, How to Login to Qdrant Cloud (Free Tier) and Get Your Credentials, Quick Summary, Step 1: Create an Account, Step 2: Create a Free Cluster (+3 more)

### Community 11 - "Community 11"
Cohesion: 0.5
Nodes (4): Search the uploaded research paper vector store for relevant passages., Search the uploaded research paper vector store for relevant passages., Search the uploaded research paper vector store for relevant passages., retrieve_from_vectorstore()

## Knowledge Gaps
- **46 isolated node(s):** `Invoke the RAG graph and return (answer, retrieval_context_chunks).`, `Papeer — FastAPI backend  (v0.2)  Start:     uv run python main.py     # or with`, `Ingest a paper from a file upload, a URL, or an ArXiv ID / title query.`, `Returns a Server-Sent Event stream. Event types:      - `session_name`  – fired`, `Stream a web-searched answer for an off-topic question without saving it.` (+41 more)
  These have ≤1 connection - possible missing edges or undocumented components.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `build_graph()` connect `Streamlit User Interface & State Management` to `LangGraph RAG Workflow & Decision Routing`, `DeepEval Evaluation & OpenClaw Security Case Study`?**
  _High betweenness centrality (0.488) - this node is a cross-community bridge._
- **Why does `main()` connect `DeepEval Evaluation & OpenClaw Security Case Study` to `Multi-Source Paper Loaders & ArXiv Parsing`, `Multi-Session Qdrant Vector Store & /btw Sidebar`, `Streamlit User Interface & State Management`?**
  _High betweenness centrality (0.432) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `load_document()` (e.g. with `main()` and `upload_paper()`) actually correct?**
  _`load_document()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 3 inferred relationships involving `main()` (e.g. with `load_document()` and `build_graph()`) actually correct?**
  _`main()` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Invoke the RAG graph and return (answer, retrieval_context_chunks).`, `Papeer — FastAPI backend  (v0.2)  Start:     uv run python main.py     # or with`, `Ingest a paper from a file upload, a URL, or an ArXiv ID / title query.` to the rest of the system?**
  _46 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Community 9` be split into smaller, more focused modules?**
  _Cohesion score 0.09 - nodes in this community are weakly interconnected._