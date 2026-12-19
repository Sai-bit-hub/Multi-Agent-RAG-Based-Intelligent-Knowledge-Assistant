# Milestone 2 — Multi-Agent Query Resolution

## Sequential flow

`QueryUnderstandingAgent → RetrievalAgent → ResponseGenerationAgent`

`QueryOrchestrator` passes structured outputs through the stages and returns one JSON response with `request_id`, `status`, `query_analysis`, `retrieval`, `answer`, `answer_status`, `confidence`, `sources`, `stages`, `errors`, and total elapsed time. The existing `/query` endpoint and UI use this contract.

## Query Understanding Agent

The agent classifies requests as `factual`, `procedural`, `comparative`, or `ambiguous`. Deterministic rules are the default and require no API key. An optional JSON-only OpenAI classifier prompt can be selected with `QUERY_CLASSIFIER_BACKEND=openai`; unavailable or malformed model output falls back to the rules. Results carry the category, confidence, route, clarification flag, reason, and method. Ambiguous queries stop before retrieval and receive a clarification request.

## Retrieval Agent

The agent accepts the original question and classification, calls the Milestone 1 Chroma search, converts cosine distance to a `relevance_score` (`1 - distance`), sorts descending, and filters below a configurable threshold. The local hash backend uses `LOCAL_MIN_RELEVANCE_SCORE=0.08`; other backends use `MIN_RELEVANCE_SCORE` (default `0.30`). A request can override either with `min_relevance_score` from 0 to 1. Returned sources preserve document, domain, file, chunk, page/section when present, distance, relevance, and rank. PDF page numbers and DOCX heading sections are retained during ingestion. Empty indexes skip embedding calls.

## Response Generation Agent

The default extractive generator selects sentences from retrieved passages and includes inline `[filename, passage N]` citations, so it needs no model or API key. An optional OpenAI generator can be selected with `GENERATION_BACKEND=openai`; its prompt limits claims to retrieved passages and varies instructions by query type. The response includes a confidence label (`high`, `medium`, `low`, or `none`) and score derived from retrieved relevance. This is an application heuristic, not a calibrated probability. If no passages pass the threshold, the answer says the knowledge base lacks sufficient evidence.

## Error handling

- Classifier errors use deterministic classification and add a stage warning.
- Ambiguous requests route to clarification without retrieval.
- Retrieval errors return a safe error status without exposing internal traces.
- Generation errors retain retrieved sources and return a safe fallback.
- Empty and filtered-out results return an insufficient-evidence status and no fabricated answer.

## Validation

Run from the project root:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m evaluation.evaluate_m2 --index-samples
```

The test suite covers two-domain intent examples, all four categories, score sorting/filtering, PDF/DOCX source location metadata, empty-index handling, sequential handoff, unavailable information, and generation failure. The M2 evaluation script always reports deterministic classifier accuracy. Use `--index-samples` to locally embed the bundled education and business TXT samples, then report retrieval Top-1/3/5 hit rates, filtered low-relevance cases, unavailable-query rejection, and keyless end-to-end citation checks. Default local evaluation needs no API key.

## Current limits

The default feature-hash embedding is dependency-free and offline, but captures token and character overlap rather than full language semantics. `sentence_transformers` is an optional stronger local embedding backend; it needs a one-time model download. Confidence is a heuristic based on similarity scores and needs calibration against human labels. Page numbers and headings are available for PDF and DOCX; TXT and CSV do not have those structures. Comparative retrieval is a single semantic query; richer multi-query retrieval and reranking are possible follow-ups.
