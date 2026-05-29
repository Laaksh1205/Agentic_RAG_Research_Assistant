import json
import sys
from pathlib import Path
from uuid import uuid4

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import ContextConstructionConfig
from deepeval.test_case import LLMTestCase

from backend.paper_loader import load_document
from backend.rag_graph import build_graph
from backend.vector_store import add_paper

load_dotenv()

PDF_PATH            = "documents/Openclaw_Research_Report.pdf"
GOLDENS_FILE        = Path("goldens.json")
MAX_CONTEXTS        = 5
GOLDENS_PER_CONTEXT = 2
METRIC_THRESHOLD    = 0.7

# ── Manual edge-case test cases ───────────────────────────────────────────────
# These cover failure modes that synthetic LLM-generated goldens rarely hit:
# out-of-scope queries, partial-scope questions, and multi-chunk synthesis.
# All cases use the retrieve route so all five contextual metrics apply.

MANUAL_GOLDENS: list[dict] = [
    {
        # Out-of-scope: financial data is not present in the report at all.
        # System should gracefully say so rather than hallucinating numbers.
        "input": "What is Moltbot's total annual recurring revenue for 2025?",
        "expected_output": (
            "The report does not contain financial data such as annual recurring revenue "
            "figures for Moltbot. This information is not covered in the provided research document."
        ),
        "rag_suffix": True,
        "category": "out_of_scope",
    },
    {
        # Partial scope: report covers security vulnerabilities but never assigns CVE IDs.
        # Tests that the system acknowledges the gap rather than fabricating identifiers.
        "input": "List every CVE identifier associated with Moltbot security vulnerabilities.",
        "expected_output": (
            "The report does not reference specific CVE identifiers for Moltbot vulnerabilities. "
            "It describes vulnerability categories — plaintext credential storage, authentication "
            "gaps, public internet exposure, malicious skills risk, and infostealer targeting — "
            "but does not cite formal CVE numbers."
        ),
        "rag_suffix": True,
        "category": "partial_scope",
    },
    {
        # Out-of-scope: codebase metrics are not discussed anywhere in the report.
        "input": "How many lines of code does the Moltbot codebase contain?",
        "expected_output": (
            "The report does not provide codebase metrics such as lines of code. "
            "The document focuses on functionality, architecture, security analysis, "
            "and deployment options rather than implementation statistics."
        ),
        "rag_suffix": True,
        "category": "out_of_scope",
    },
    {
        # Multi-chunk synthesis: requires aggregating facts from three or more distinct
        # sections of the report (security, mitigations, deployment recommendations).
        "input": (
            "Summarize all major security risks, recommended mitigations, "
            "and deployment recommendations from the report."
        ),
        "expected_output": (
            "Security risks: plaintext credential storage under ~/.moltbot/, authentication and "
            "access-control gaps, internet-exposed admin interfaces, malicious third-party skills "
            "supply-chain risk, and active infostealer targeting. "
            "Mitigations: encrypt stored credentials, enable comprehensive audit logging, restrict "
            "network access to trusted hosts, vet community skills before installation, and "
            "implement proper role-based access control. "
            "Deployment: viable for self-hosted technical users who accept full operational "
            "responsibility; not recommended for regulated enterprises or production environments "
            "without dedicated security hardening."
        ),
        "rag_suffix": True,
        "category": "multi_chunk_synthesis",
    },
    {
        # Specific narrow detail: tests precision retrieval — the $5–$24/month figure
        # appears in only one or two chunks; a noisy retriever will miss it.
        "input": "What specific dollar cost range does the report give for VPS hosting of Moltbot?",
        "expected_output": (
            "The report cites a typical VPS hosting cost of approximately $5–$24 per month, "
            "plus ongoing API usage costs. This covers basic cloud server instances adequate "
            "for running a Moltbot deployment with 24/7 availability."
        ),
        "rag_suffix": True,
        "category": "specific_detail",
    },
]


# ── Core helpers ──────────────────────────────────────────────────────────────

def generate_goldens() -> list[dict]:
    synthesizer = Synthesizer()
    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=[PDF_PATH],
        include_expected_output=True,
        max_goldens_per_context=GOLDENS_PER_CONTEXT,
        context_construction_config=ContextConstructionConfig(
            max_contexts_per_document=MAX_CONTEXTS,
        ),
    )
    pairs = [
        {"input": g.input, "expected_output": g.expected_output}
        for g in goldens
        if g.input and g.expected_output
    ]
    GOLDENS_FILE.write_text(json.dumps(pairs, indent=2, ensure_ascii=False), encoding="utf-8")
    return pairs


def load_goldens() -> list[dict]:
    return json.loads(GOLDENS_FILE.read_text(encoding="utf-8"))


def run_rag_query(graph, query: str, session_id: str) -> tuple[str, list[str]]:
    """Invoke the RAG graph and return (answer, retrieval_context_chunks)."""
    config = {"configurable": {"thread_id": str(session_id)}}
    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "session_id": session_id,
            "query": query,
            "route": None,
            "retrieved_docs": [],
            "retrieval_attempts": 0,
            "claim_verdict": None,
            "claim_source": None,
            "superseding_papers": [],
            "answer": None,
            "is_relevant": None,
            "rewrite_count": 0,
        },
        config=config,
    )
    answer = final_state.get("answer") or ""
    retrieval_context = [
        doc.page_content for doc in (final_state.get("retrieved_docs") or [])
    ]
    return answer, retrieval_context


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    pairs = load_goldens() if GOLDENS_FILE.exists() else generate_goldens()

    docs = load_document(PDF_PATH)
    graph = build_graph(db_path="eval_checkpoints.db")

    metrics = [
        ContextualPrecisionMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        ContextualRecallMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        ContextualRelevancyMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        AnswerRelevancyMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
        FaithfulnessMetric(threshold=METRIC_THRESHOLD, model="gpt-5.4-mini"),
    ]

    test_cases: list[LLMTestCase] = []
    case_metadata: list[dict] = []  # parallel list — same index as test_cases

    # ── Synthetic golden test cases (LLM-generated from document) ─────────────
    for pair in pairs:
        session_id = f"evaluation_session_{uuid4()}"
        add_paper(docs, session_id)
        query = pair["input"] + " as per the report in knowledge base"
        answer, retrieval_context = run_rag_query(graph, query, session_id)
        test_cases.append(
            LLMTestCase(
                input=pair["input"],
                actual_output=answer,
                expected_output=pair["expected_output"],
                retrieval_context=retrieval_context,
            )
        )
        case_metadata.append({"type": "synthetic", "category": "factual_qa"})

    # ── Manual edge-case test cases ───────────────────────────────────────────
    for case in MANUAL_GOLDENS:
        session_id = f"eval_manual_{uuid4()}"
        add_paper(docs, session_id)
        suffix = " as per the report in knowledge base" if case.get("rag_suffix", True) else ""
        answer, retrieval_context = run_rag_query(graph, case["input"] + suffix, session_id)
        test_cases.append(
            LLMTestCase(
                input=case["input"],
                actual_output=answer,
                expected_output=case["expected_output"],
                retrieval_context=retrieval_context,
            )
        )
        case_metadata.append({"type": "manual", "category": case["category"]})

    results = evaluate(
        test_cases,
        metrics,
        async_config=AsyncConfig(max_concurrent=3, throttle_value=5),
    )

    summary = []
    for i, test_result in enumerate(results.test_results):
        summary.append(
            {
                "input": test_result.input,
                "actual_output": test_result.actual_output,
                "success": test_result.success,
                **case_metadata[i],
                "metrics": [
                    {
                        "name": m.name,
                        "score": m.score,
                        "passed": m.success,
                        "reason": m.reason,
                    }
                    for m in test_result.metrics_data
                ],
            }
        )

    results_path = Path("eval_results.json")
    results_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    n_synthetic = sum(1 for m in case_metadata if m["type"] == "synthetic")
    n_manual    = sum(1 for m in case_metadata if m["type"] == "manual")
    n_passed    = sum(1 for r in summary if r["success"])
    print(f"\nResults saved to {results_path}.")
    print(f"  Synthetic: {n_synthetic} cases")
    print(f"  Manual:    {n_manual} cases  (out_of_scope, partial_scope, synthesis, specific_detail)")
    print(f"  Total:     {len(test_cases)} cases — {n_passed}/{len(test_cases)} passed")


if __name__ == "__main__":
    main()
