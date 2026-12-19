# System Architecture — Complete Platform (Milestones 1–4)

## Logical Components
1. **Client UI (`web/index.html`)**: Four-view workspace (`Add documents`, `Ask a question`, `Document library`, `Analytics & gaps`) with interactive clarification cards, multi-turn history, Response Transparency Panel, and analytics dashboard.
2. **Voice Interaction Layer (`web/index.html`)**: Browser Web Speech API `SpeechRecognition` / `webkitSpeechRecognition` (with Start/Stop/Restart controls, language selection, live interim transcripts, and permission/error handling) and `window.speechSynthesis` (with sentence-chunked playback, Start/Pause/Resume/Stop controls, voice/speed selection, and auto-read toggle).
3. **FastAPI Backend (`app/main.py`)**: Validates requests via Pydantic schemas and exposes upload, document listing, query resolution, session lifecycle, and analytics/gap endpoints.
4. **Knowledge Base Ingestion Pipeline (`app/ingestion.py`)**: Format-specific extraction (`PyMuPDF` for PDFs with page numbers, `python-docx` for DOCX with heading sections/tables, UTF-8 TXT, `pandas` CSV), whitespace cleaning, overlapping boundary-aware chunking, SHA-256 deduplication IDs, and metadata tagging.
5. **Embedding & Vector Store (`app/vector_store.py`)**: Supports offline deterministic feature-hash embeddings (`local_hash`, default), optional local `sentence_transformers`, or optional OpenAI `text-embedding-3-small`, stored in persistent local ChromaDB (`./chroma_db`) with cosine distance.
6. **Multi-Agent Orchestrator (`app/orchestrator.py`)**: Coordinates Memory -> Query Understanding -> Clarification -> Retrieval (including multi-part sub-query merging) -> Response Generation -> Transparency Mapping -> Analytics Logging.
7. **Agents**:
   - **Conversation Memory Agent (`app/memory_agent.py`)**: Manages ephemeral per-session turns, resolves pronouns/ellipses, handles domain context switching (`education`, `business`, `healthcare`), detects missing prior context, and prunes history within a strict character/turn budget.
   - **Query Understanding Agent (`app/query_understanding.py`)**: Classifies queries as `factual`, `procedural`, `comparative`, or `ambiguous` using deterministic rules (default) or optional JSON-only OpenAI classification.
   - **Clarification Agent (`app/clarification_agent.py`)**: Detects vague requests, ambiguous cross-domain terminology, unresolved references, and multi-part queries; generates targeted follow-up questions/options; refines original queries with user replies.
   - **Retrieval Agent (`app/retrieval_agent.py`)**: Converts cosine distance to `relevance_score`, applies over-fetching + hybrid lexical-semantic reranking, filters weak matches below `MIN_RELEVANCE_SCORE`, and preserves source/citation metadata.
   - **Response Generation Agent (`app/response_agent.py`)**: Produces citation-grounded answers (`[filename, passage N]`) via local extractive synthesis or optional OpenAI chat completion, alongside heuristic confidence indicators (`high`, `medium`, `low`, `none`).
8. **Query Analytics & Knowledge Gap Detection (`app/analytics_agent.py`)**: Logs query telemetry separately in SQLite (`./analytics.db`), computes confidence trends and breakdowns, and clusters repeated unanswered/low-confidence queries into prioritized knowledge gaps.

## Data Flow
- **Ingestion**: Upload -> extraction & location capture -> cleaning -> chunking -> embedding -> ChromaDB upsert.
- **Query Resolution**: Question -> Conversation Memory resolution -> Query Understanding -> Clarification check -> (Clarification card OR Semantic Retrieval + Hybrid Reranking) -> Grounded Response Generation -> Transparency & Citation Mapping -> Analytics SQLite logging -> UI + Optional TTS.

## Storage Separation
- **Permanent Knowledge Base**: `./chroma_db` (vector embeddings, chunk text, document metadata).
- **Ephemeral Conversation Memory**: In-memory `SessionMemory` keyed by `session_id` (bounded sliding window, isolated from permanent KB).
- **Query Analytics & Knowledge Gaps**: `./analytics.db` (SQLite telemetry and gap clustering, separate from ChromaDB).
