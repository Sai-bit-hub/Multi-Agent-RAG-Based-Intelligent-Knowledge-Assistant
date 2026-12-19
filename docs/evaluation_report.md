# Retrieval Evaluation Report

Run `python -m evaluation.evaluate` after indexing both sample domain files.

The script reports Hit@1, Hit@3, Hit@5 and MRR using expected source filenames. This is a small smoke-test dataset, not a statistically robust benchmark.

Record:
- Number of queries per domain.
- Human-labeled relevant chunks per query.
- Hit@1 / Hit@3 / Hit@5.
- MRR and failure examples.
- Whether failures came from extraction, chunk boundaries, embeddings, metadata filters or query wording.

Proposed initial targets (not measured results): Hit@1 >= 0.70, Hit@3 >= 0.85, Hit@5 >= 0.90. Report actual measurements honestly.
