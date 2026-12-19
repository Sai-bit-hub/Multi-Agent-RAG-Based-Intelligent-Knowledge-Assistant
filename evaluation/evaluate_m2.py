"""M2 query-type and retrieval evaluation over education and business samples."""
import json
import argparse
from pathlib import Path

from app.config import MIN_RELEVANCE_SCORE
from app.orchestrator import QueryOrchestrator
from app.query_understanding import classify_with_rules
from app.retrieval_agent import RetrievalAgent
from app.response_agent import ResponseGenerationAgent
from app.ingestion import prepare_document
from app.vector_store import collection_count, index_records, list_documents

QUERIES = json.loads(Path(__file__).with_name("m2_queries.json").read_text(encoding="utf-8"))


def index_sample_documents():
    sample_root = Path(__file__).resolve().parents[1] / "sample_data"
    existing = {(item["filename"], item["domain"]) for item in list_documents()}
    for domain in ("education", "business"):
        for path in sorted((sample_root / domain).glob("*.txt")):
            if (path.name, domain) in existing:
                print(f"SAMPLE already indexed: {domain}/{path.name}")
                continue
            _, records = prepare_document(path.name, path.read_bytes(), domain)
            indexed = index_records(records)
            print(f"SAMPLE indexed: {domain}/{path.name} ({indexed} chunks)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-samples", action="store_true", help="index the bundled education/business TXT samples before evaluating")
    args = parser.parse_args()
    if args.index_samples:
        index_sample_documents()

    correct = 0
    for item in QUERIES:
        actual = classify_with_rules(item["question"])["query_type"]
        correct += actual == item["expected_type"]
        print(f"CLASSIFY [{item['domain']}] expected={item['expected_type']} actual={actual}: {item['question']}")
    print(f"\nRule classifier accuracy: {correct}/{len(QUERIES)} = {correct / max(1, len(QUERIES)):.1%}")

    if collection_count() == 0:
        print("Retrieval metrics: skipped (the Chroma index is empty). Index the sample_data documents first.")
        return

    retrieval_agent = RetrievalAgent()
    cutoffs = (1, 3, 5)
    hit_counts = {k: 0 for k in cutoffs}
    applicable = 0
    low_relevance = 0
    unavailable_rejected = 0
    for item in QUERIES:
        analysis = classify_with_rules(item["question"])
        result = retrieval_agent.retrieve(item["question"], analysis, top_k=5, domain=item["domain"])
        names = [source["filename"] for source in result["sources"]]
        weak = [candidate for candidate in result["candidates"] if candidate["relevance_score"] < result["threshold"]]
        expected = item["expected_filename"]
        if expected:
            applicable += 1
            low_relevance += bool(weak)
            for k in cutoffs:
                hit_counts[k] += expected in names[:k]
            weak_summary = [(candidate["filename"], round(candidate["relevance_score"], 3)) for candidate in weak]
            score_summary = [(source["filename"], round(source["relevance_score"], 3)) for source in result["sources"]]
            print(f"RETRIEVAL expected={expected} retrieved={score_summary} filtered_low={weak_summary} status={result['status']}")
        elif item["expected_type"] != "ambiguous":
            unavailable_rejected += not result["sources"]
            print(f"UNAVAILABLE retrieved={names} rejected={not result['sources']}")
    print(f"\nMinimum relevance score: {MIN_RELEVANCE_SCORE:.2f}")
    for k in cutoffs:
        print(f"Top-{k} hit rate: {hit_counts[k]}/{applicable} = {hit_counts[k] / max(1, applicable):.1%}")
    print(f"Low-relevance expected-answer queries: {low_relevance}/{applicable}")
    print(f"Unavailable query rejection: {unavailable_rejected}/1")

    pipeline = QueryOrchestrator(response_agent=ResponseGenerationAgent(use_llm=False))
    answered = 0
    unavailable_safe = 0
    for item in QUERIES:
        result = pipeline.resolve(item["question"], top_k=5, domain=item["domain"])
        expected = item["expected_filename"]
        if expected:
            cited = expected in result["answer"] and "passage" in result["answer"]
            passed = result["answer_status"] == "answered_local" and cited and any(source["filename"] == expected for source in result["sources"])
            answered += passed
            print(f"PIPELINE [{item['domain']}] {item['expected_type']}: {'answered with citation' if passed else result['status']}")
        elif item["expected_type"] == "ambiguous":
            passed = result["status"] == "needs_clarification"
            print(f"PIPELINE [{item['domain']}] ambiguous: {'clarification requested' if passed else result['status']}")
        else:
            passed = not result["sources"] and result["confidence"]["label"] == "none"
            unavailable_safe += passed
            print(f"PIPELINE [{item['domain']}] unavailable: {'no-evidence response' if passed else 'unexpected source returned'}")
    print(f"\nKeyless end-to-end answers with citation: {answered}/{applicable}")
    print(f"Keyless unavailable-query no-evidence handling: {unavailable_safe}/1")


if __name__ == "__main__":
    main()
