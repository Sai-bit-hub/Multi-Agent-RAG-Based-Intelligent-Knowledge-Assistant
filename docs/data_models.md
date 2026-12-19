# Data Models & Storage Structures

## 1. Vector Knowledge Base (`./chroma_db`)
### Document Metadata
- `document_id` (16-char SHA-256 content prefix), `filename`, `file_type`, `domain`, `content_hash`, `status`, `created_at`
### Chunk & Embedding Record
- `chunk_id` (`{document_id}_{chunk_index}`), `document_id`, `chunk_index`, `text`, `page_number` (PDF), `section` (DOCX heading), `embedding` (float vector in `knowledge_base_{EMBEDDING_BACKEND}` collection, cosine space)

## 2. Query & Response Contracts (`app/schemas.py`)
### `QueryRequest`
- `question`, `session_id` (optional), `clarification_response` (optional), `top_k` (1–20), `domain` (optional), `min_relevance_score` (0.0–1.0 optional)
### `SourceResult`
- `document_id`, `filename`, `domain`, `chunk_id`, `chunk_index`, `text`, `distance`, `relevance_score`, `rank`, `page_number`, `section`, `citation_tag`
### `QueryResponse`
- `request_id`, `session_id`, `status`, `resolved_query`, `query_analysis`, `clarification` (`ClarificationDetails`), `memory` (`MemoryContextDetails`), `retrieval`, `answer`, `answer_status`, `confidence`, `sources`, `transparency` (`used_documents`, `citation_map`, `low_confidence`, `insufficient_evidence`), `stages` (`StageTiming[]`), `errors`, `total_duration_ms`

## 3. Ephemeral Session Memory (`app/memory_agent.py`)
### `SessionMemory`
- `session_id`, `turns` (`deque` bounded by `max_turns=10`), `active_domain`, `active_topic`, `active_documents`, `active_entities`, `pending_clarification`, `created_at`, `updated_at`
### `ConversationTurn`
- `turn_id`, `user_query`, `resolved_query`, `query_type`, `domain`, `answer`, `answer_status`, `confidence`, `referenced_documents`, `referenced_chunks`, `entities`, `active_topic`, `timestamp`

## 4. Analytics & Knowledge Gaps (`./analytics.db`, `app/analytics_agent.py`)
### `query_events` Table (SQLite)
- `event_id` (PK), `created_at`, `iso_timestamp`, `date_str`, `session_id`, `user_query`, `resolved_query`, `query_type`, `domain`, `resolution_status`, `answer_status`, `confidence_label`, `confidence_score`, `needs_clarification`, `clarification_type`, `retrieved_documents` (JSON), `top_relevance_score`, `avg_relevance_score`, `sources_count`, `candidate_count`, `filtered_count`, `total_duration_ms`, `theme_tokens` (JSON)
### `KnowledgeGap` (Derived Cluster Object)
- `gap_id`, `theme`, `domain`, `occurrence_count`, `unanswered_count`, `low_confidence_count`, `avg_top_relevance`, `avg_confidence`, `severity` (`high`/`medium`/`low`), `sample_queries`, `last_seen`, `recommendation`
