# Technical Documentation — Multi-Agent RAG Knowledge Assistant

## 1. Overview & Technology Stack
The Multi-Agent RAG Knowledge Assistant is a modular Python + FastAPI + ChromaDB + SQLite + HTML/JS knowledge retrieval platform supporting offline local defaults and optional OpenAI cloud backends.

| Layer | Technology / Module | Role |
|---|---|---|
| API Server | FastAPI (`app/main.py`) | HTTP endpoints, request validation, static UI serving |
| Schemas | Pydantic v2 (`app/schemas.py`) | Request/response contract models |
| Ingestion | `app/ingestion.py` (PyMuPDF, python-docx, pandas) | Text/table extraction, page & heading location capture, boundary-aware chunking |
| Vector Store | ChromaDB (`app/vector_store.py`) | Persistent cosine-similarity index (`./chroma_db`), local feature-hash / sentence-transformers / OpenAI embeddings |
| Orchestrator | `app/orchestrator.py` | Coordinates Memory, Query Understanding, Clarification, Retrieval, Generation, Transparency, and Analytics |
| Agents | `app/query_understanding.py`, `app/clarification_agent.py`, `app/memory_agent.py`, `app/retrieval_agent.py`, `app/response_agent.py` | Specialized intent classification, disambiguation, session memory, hybrid reranked retrieval, and grounded synthesis |
| Analytics | `app/analytics_agent.py` (SQLite `./analytics.db`) | Query telemetry, confidence trends, and thematic knowledge gap clustering |
| Frontend & Voice | `web/index.html` (Web Speech API) | Upload, multi-turn Q&A, Clarification UI, Voice STT/TTS, Response Transparency Panel, Analytics Dashboard |

## 2. Knowledge Ingestion Pipeline (`app/ingestion.py`)
1. **Upload & Validation**: `POST /documents/upload` enforces a 15 MB limit and accepts `.pdf`, `.docx`, `.txt`, and `.csv`.
2. **Extraction & Location Retention**:
   - **PDF (`PyMuPDF`)**: extracts per-page text and records `page_number`.
   - **DOCX (`python-docx`)**: extracts paragraphs and table rows while tracking active heading `section` metadata.
   - **TXT / CSV**: UTF-8 decoding and `pandas` tabular serialization.
3. **Cleaning & Chunking**: normalizes whitespace/null bytes, splits text with `make_chunk_spans(size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)` preferring paragraph/sentence boundaries, and assigns deterministic SHA-256 `document_id` and `chunk_id` values.
4. **Vector Indexing**: embeds chunks via `embed_texts` and upserts into the backend-specific ChromaDB collection `knowledge_base_{EMBEDDING_BACKEND}`.

## 3. Multi-Agent Query Resolution Pipeline (`app/orchestrator.py`)
1. **Conversation Memory (`ConversationMemoryAgent`)**:
   - Retrieves or creates `SessionMemory` (`session_id`), processes pending clarification replies via `ClarificationAgent.refine_query`, resolves pronouns/ellipses (`resolve_context`), handles domain context switching (`education`, `business`, `healthcare`), detects missing prior context (`context_insufficient`), and builds a relevance-pruned summary bounded by `max_context_chars=1200` and `max_turns=10`.
2. **Query Understanding (`QueryUnderstandingAgent`)**:
   - Classifies the resolved query as `factual`, `procedural`, `comparative`, or `ambiguous` via deterministic rules (`classify_with_rules`) or optional JSON-only OpenAI classification (`QUERY_CLASSIFIER_BACKEND=openai`).
3. **Clarification (`ClarificationAgent`)**:
   - Checks for vague patterns, ambiguous cross-domain terminology, unresolved pronouns, and multi-part queries (`detect_multi_part`).
   - Cross-domain or vague multi-part queries pause for targeted follow-up clarification; clear same-domain multi-part queries proceed to `_retrieve_multi_part` and merge/deduplicate chunks.
4. **Retrieval (`RetrievalAgent`)**:
   - Over-fetches `max(top_k * 2, 10)` candidates when `hybrid_rerank=True`, computes cosine `relevance_score = 1 - distance` and `_lexical_overlap_score` (keyword + bigram phrase bonus), reranks by `0.78 * vector + 0.22 * lexical`, filters below `MIN_RELEVANCE_SCORE` (`0.08` for `local_hash`, `0.30` otherwise), and attaches `[filename, passage N]` `citation_tag` values.
5. **Response Generation & Transparency (`ResponseGenerationAgent`)**:
   - Generates grounded answers with inline `[filename, passage N]` citations via local extractive sentence selection (`GENERATION_BACKEND=extractive`) or optional OpenAI chat completion (`GENERATION_BACKEND=openai`).
   - Computes heuristic `confidence_indicator` (`high`, `medium`, `low`, `none`) and `_build_transparency` (`used_documents`, `citation_map`, candidate/filtered counts, threshold, and low-confidence flags).
6. **Analytics & Gap Detection (`QueryAnalyticsModule`)**:
   - Persists every resolution event to SQLite (`./analytics.db`) independently of ChromaDB and clusters unanswered/low-confidence queries by domain + Jaccard/keyword overlap into prioritized knowledge gaps.

## 4. API Endpoints (`app/main.py`)
- `GET /` — Serves `web/index.html`.
- `GET /health` — Service health, indexed chunk count, active backend settings, active session count, milestone version (`4.0`).
- `GET /documents` — Lists indexed documents with domain, file type, and chunk count.
- `POST /documents/upload` — Uploads and indexes a document (`file`, `domain`).
- `POST /query` — Executes full multi-agent resolution (`QueryRequest`).
- `POST /sessions`, `GET /sessions/{session_id}`, `DELETE /sessions/{session_id}` — Session memory lifecycle management.
- `GET /analytics` — Filtered and grouped analytics dashboard (`domain`, `query_type`, `confidence_level`, `status`, `start_date`, `end_date`, `group_by`).
- `GET /analytics/gaps` — Detected thematic knowledge gaps (`domain`, `start_date`, `end_date`, `min_occurrences`).
- `GET /analytics/events` — Filtered query event log (`limit`, filters).
- `DELETE /analytics` — Clears analytics SQLite log without affecting ChromaDB.

## 5. Configuration & Execution
Environment variables (`.env.example`):
- `EMBEDDING_BACKEND` (`local_hash` default | `sentence_transformers` | `openai`)
- `QUERY_CLASSIFIER_BACKEND` (`rules` default | `openai`)
- `GENERATION_BACKEND` (`extractive` default | `openai`)
- `LOCAL_EMBEDDING_DIM` (`1024`), `CHROMA_PATH` (`./chroma_db`), `ANALYTICS_DB_PATH` (`./analytics.db`)
- `CHUNK_SIZE` (`1200`), `CHUNK_OVERLAP` (`200`), `LOCAL_MIN_RELEVANCE_SCORE` (`0.08`), `MIN_RELEVANCE_SCORE` (`0.30`)

Run locally (Windows PowerShell):
```powershell
.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload
```
Run verification & benchmark:
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m evaluation.evaluate_m4
```
