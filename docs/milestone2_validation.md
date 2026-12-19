# Milestone 2 Validation Record

## Automated checks run

From the project root:

```powershell
.venv\Scripts\python.exe -m compileall -q app tests evaluation
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m evaluation.evaluate_m2 --index-samples
```

- Python compilation: passed.
- Unit, metadata, offline-embedding, and orchestration tests: **20 passed**.
- Deterministic query classification: **9/9 (100%)** on the fixed M2 query set, including factual, procedural, comparative, ambiguous, and unavailable-information examples from education and business domains.
- API smoke check: `GET /` returned 200 HTML; `GET /documents` returned 200; ambiguous query returned `needs_clarification`; a factual query against an empty index returned `no_results` with confidence `none`.

## Keyless retrieval and pipeline evaluation

I ran `evaluate_m2 --index-samples` against a temporary Chroma path using `EMBEDDING_BACKEND=local_hash`, `QUERY_CLASSIFIER_BACKEND=rules`, `GENERATION_BACKEND=extractive`, and an empty API-key value. The temporary index was removed after evaluation; the app's persistent index remains unchanged.

- Rule classifier: **9/9 (100%)** on the fixed query set.
- Retrieval across six answerable queries from Education and Business: **Top-1 6/6, Top-3 6/6, Top-5 6/6**.
- Filtered low-relevance answerable queries: **0/6**.
- Unavailable-information query rejected: **1/1**.
- Keyless end-to-end pipeline: **6/6** answerable requests returned a cited local answer; **2/2** ambiguous requests asked for clarification; **1/1** unavailable request returned no evidence with confidence `none`.

This is a small smoke test with two short TXT documents (one chunk each), not a broad semantic benchmark. The default local pipeline does not require an API key. Real user documents can be indexed from the app after the server restarts with the local defaults.

## Coverage in the automated tests

- Query-type classification against representative two-domain examples.
- Structured query routing and clarification for ambiguous requests.
- Relevance-score conversion, descending ranking, low-score filtering, and metadata preservation.
- Sequential handoff from query understanding through retrieval to response generation.
- Unavailable-information and empty-index behavior.
- Safe generation-failure fallback while preserving source passages.
- Successful LLM prompt construction and structured classifier JSON handling (with mocked model responses; no paid calls).
- Local feature-hash normalization, deterministic output, and a related-versus-unrelated retrieval sanity check.
- Local extractive answer formatting and source citation.
- Keyless M2 evaluation can index the bundled samples into a temporary Chroma path with `--index-samples` and exercise the full pipeline without changing the app's existing index.
