"""Milestone 4 End-to-End 3-Domain Evaluation & Optimization Benchmark.

Runs completely offline using a temporary ChromaDB index and in-memory analytics
so persistent workspace data is never modified.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from app.analytics_agent import QueryAnalyticsModule
from app.clarification_agent import ClarificationAgent
from app.ingestion import make_chunk_spans, prepare_document
from app.memory_agent import ConversationMemoryAgent
from app.orchestrator import QueryOrchestrator
from app.query_understanding import QueryUnderstandingAgent
from app.response_agent import ResponseGenerationAgent
from app.retrieval_agent import RetrievalAgent

QUERIES = json.loads(Path(__file__).with_name("m4_queries.json").read_text(encoding="utf-8"))
SAMPLE_ROOT = Path(__file__).resolve().parents[1] / "sample_data"
DOMAINS = ("education", "business", "healthcare")


def run_benchmark():
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    import app.vector_store as vs

    orig_client = vs._client
    orig_collection = vs._collection
    client = chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False))
    try:
        client.delete_collection("m4_eval_collection")
    except Exception:
        pass
    col = client.get_or_create_collection(
        name="m4_eval_collection",
        metadata={"hnsw:space": "cosine", "embedding_backend": "local_hash"},
    )
    vs._client = client
    vs._collection = col

    try:
        # 1. Ingest all 3 domains
        indexed_docs = []
        for domain in DOMAINS:
            for path in sorted((SAMPLE_ROOT / domain).glob("*.txt")):
                doc_id, records = prepare_document(path.name, path.read_bytes(), domain)
                count = vs.index_records(records)
                indexed_docs.append((domain, path.name, doc_id, count))

        print("=== 1. Multi-Domain Ingestion (3 Domains) ===")
        for d, name, doc_id, count in indexed_docs:
            print(f"  [{d}] {name} (id={doc_id}) -> {count} chunks")

        # 2. Chunk Size & Threshold Evaluation on multi-section text
        print("\n=== 2. Chunk Size & Threshold Evaluation ===")
        combined_text = "\n\n".join(
            (SAMPLE_ROOT / d / f).read_text(encoding="utf-8")
            for d, f, _, _ in indexed_docs
        )
        for c_size, c_overlap in [(400, 80), (800, 150), (1200, 200)]:
            spans = make_chunk_spans(combined_text, size=c_size, overlap=c_overlap)
            avg_len = round(sum(len(s[0]) for s in spans) / max(1, len(spans)), 1)
            print(f"  chunk_size={c_size}, overlap={c_overlap} -> chunks={len(spans)}, avg_chars={avg_len}")

        # 3. Before vs After Optimization (Retrieval & Latency across 9 answerable + 4 gap queries)
        print("\n=== 3. Before vs. After Retrieval & Routing Optimization ===")
        answerable = [q for q in QUERIES if q["expected_filename"]]
        ambiguous = [q for q in QUERIES if q["expected_type"] == "ambiguous"]
        gap_queries = [q for q in QUERIES if q["expected_filename"] is None and q["expected_type"] != "ambiguous"]

        def eval_pipeline(hybrid_rerank: bool) -> dict:
            analytics = QueryAnalyticsModule(db_path=":memory:")
            orch = QueryOrchestrator(
                query_agent=QueryUnderstandingAgent(use_llm=False),
                retrieval_agent=RetrievalAgent(hybrid_rerank=hybrid_rerank),
                response_agent=ResponseGenerationAgent(use_llm=False),
                clarification_agent=ClarificationAgent(use_llm=False),
                memory_agent=ConversationMemoryAgent(),
                analytics_agent=analytics,
            )

            top1_hits = 0
            cited_ok = 0
            routing_ok = 0
            clarify_ok = 0
            gap_rejected = 0
            latencies = []
            rel_scores = []

            for item in QUERIES:
                t0 = time.perf_counter()
                # Test WITHOUT domain filter on answerable queries when measuring cross-domain ranking
                res = orch.resolve(item["question"], top_k=3, domain=None if item in answerable else item["domain"])
                latencies.append((time.perf_counter() - t0) * 1000)

                if item in answerable:
                    qtype_match = res["query_analysis"]["query_type"] == item["expected_type"]
                    routing_ok += int(qtype_match)
                    top1 = res["sources"][0]["filename"] if res["sources"] else None
                    top1_hits += int(top1 == item["expected_filename"])
                    if res["sources"]:
                        rel_scores.append(res["sources"][0]["relevance_score"])
                    ans_lower = res["answer"].lower()
                    kw_ok = all(kw in ans_lower for kw in item["expected_keywords"])
                    has_cite = item["expected_filename"] in res["answer"] and "passage" in res["answer"]
                    cited_ok += int(kw_ok and has_cite)
                elif item in ambiguous:
                    routing_ok += int(res["query_analysis"]["query_type"] == "ambiguous")
                    clarify_ok += int(res["status"] == "needs_clarification")
                else:
                    routing_ok += int(res["query_analysis"]["query_type"] == item["expected_type"])
                    gap_rejected += int(not res["sources"] or res["confidence"]["label"] in {"low", "none"})

            return {
                "top1_cross_domain": f"{top1_hits}/{len(answerable)}",
                "top1_pct": round(100 * top1_hits / len(answerable), 1),
                "cited_grounded": f"{cited_ok}/{len(answerable)}",
                "routing_accuracy": f"{routing_ok}/{len(QUERIES)}",
                "clarification_accuracy": f"{clarify_ok}/{len(ambiguous)}",
                "gap_rejection": f"{gap_rejected}/{len(gap_queries)}",
                "avg_top_relevance": round(sum(rel_scores) / max(1, len(rel_scores)), 4),
                "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
                "analytics": analytics,
            }

        baseline = eval_pipeline(hybrid_rerank=False)
        optimized = eval_pipeline(hybrid_rerank=True)

        print(f"  Baseline (vector-only): Cross-domain Top-1={baseline['top1_cross_domain']} ({baseline['top1_pct']}%), Grounded={baseline['cited_grounded']}, Routing={baseline['routing_accuracy']}, Clarify={baseline['clarification_accuracy']}, GapReject={baseline['gap_rejection']}, AvgRel={baseline['avg_top_relevance']}, Latency={baseline['avg_latency_ms']}ms")
        print(f"  Optimized (hybrid)    : Cross-domain Top-1={optimized['top1_cross_domain']} ({optimized['top1_pct']}%), Grounded={optimized['cited_grounded']}, Routing={optimized['routing_accuracy']}, Clarify={optimized['clarification_accuracy']}, GapReject={optimized['gap_rejection']}, AvgRel={optimized['avg_top_relevance']}, Latency={optimized['avg_latency_ms']}ms")

        # 4. Multi-turn Memory & Domain Switching across 3 Domains
        print("\n=== 4. Multi-Turn Memory & 3-Domain Context Switching ===")
        orch = QueryOrchestrator(
            retrieval_agent=RetrievalAgent(hybrid_rerank=True),
            response_agent=ResponseGenerationAgent(use_llm=False),
        )
        sid = "m4-e2e-session"
        t1 = orch.resolve("What is the minimum attendance requirement?", domain="education", session_id=sid)
        t2 = orch.resolve("What about medical exceptions?", session_id=sid)
        t3 = orch.resolve("How many days of annual leave do employees receive?", session_id=sid)
        t4 = orch.resolve("How do I request it?", session_id=sid)
        t5 = orch.resolve("How do patients request prescription refills?", session_id=sid)
        t6 = orch.resolve("How long does it take?", session_id=sid)

        print(f"  Turn 1 (edu)  -> topic={t1['memory']['active_topic']}, src={[s['filename'] for s in t1['sources']]}")
        print(f"  Turn 2 (edu+) -> follow_up={t2['memory']['context_used']}, resolved='{t2['resolved_query']}'")
        print(f"  Turn 3 (biz)  -> domain_switched_to={t3['memory']['active_domain']}, src={[s['filename'] for s in t3['sources']]}")
        print(f"  Turn 4 (biz+) -> follow_up={t4['memory']['context_used']}, resolved='{t4['resolved_query']}'")
        print(f"  Turn 5 (hc)   -> domain_switched_to={t5['memory']['active_domain']}, src={[s['filename'] for s in t5['sources']]}")
        print(f"  Turn 6 (hc+)  -> follow_up={t6['memory']['context_used']}, resolved='{t6['resolved_query']}'")

        # 5. Analytics & Knowledge Gap Clustering Check
        print("\n=== 5. Analytics & Knowledge Gap Detection ===")
        dash = optimized["analytics"].get_dashboard()
        print(f"  Total tracked queries: {dash['summary']['total_queries']}")
        print(f"  Clarification rate   : {dash['summary']['clarification_rate']:.1%}")
        print(f"  Detected gaps        : {dash['summary']['knowledge_gaps_count']}")
        for gap in dash["knowledge_gaps"]:
            print(f"    - [{gap['severity'].upper()}] domain={gap['domain']} theme='{gap['theme']}' count={gap['occurrence_count']} samples={gap['sample_queries']}")
    finally:
        vs._client = orig_client
        vs._collection = orig_collection


if __name__ == "__main__":
    run_benchmark()
