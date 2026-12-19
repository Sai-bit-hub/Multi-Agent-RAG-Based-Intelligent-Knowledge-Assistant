import json
from pathlib import Path
from app.vector_store import search

queries = json.loads(Path("evaluation/test_queries.json").read_text(encoding="utf-8"))
hits_at = {1: 0, 3: 0, 5: 0}
reciprocal_ranks = []

for item in queries:
    hits = search(item["question"], top_k=5, domain=item["domain"])
    filenames = [h["metadata"].get("filename") for h in hits]
    expected = item["expected_filename"]
    rank = next((i + 1 for i, name in enumerate(filenames) if name == expected), None)
    for k in hits_at:
        if rank is not None and rank <= k:
            hits_at[k] += 1
    reciprocal_ranks.append(1 / rank if rank else 0)
    print(f'\nQ: {item["question"]}\nExpected: {expected}\nRetrieved: {filenames}\nRank: {rank or "not found"}')

n = len(queries) or 1
print("\n=== Retrieval evaluation ===")
for k, count in hits_at.items():
    print(f"Hit@{k}: {count}/{n} = {count/n:.2%}")
print(f"MRR: {sum(reciprocal_ranks)/n:.3f}")
print("Note: Results depend on indexed sample files and should be supplemented with human relevance labels.")
