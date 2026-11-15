# System Architecture — Milestone 1

## Logical components
1. Client/UI: upload documents and submit text/voice queries.
2. FastAPI backend: validates requests and exposes upload/query endpoints.
3. Ingestion: format-specific extraction, normalization and chunking.
4. Embedding service: converts chunks and queries into vectors.
5. ChromaDB: stores vectors, chunk text and metadata.
6. Retrieval: cosine-distance semantic search with optional domain filter.
7. Response generation: LLM answers using retrieved context and source labels.
8. Voice layer (planned): browser Web Speech API SpeechRecognition and speechSynthesis.
9. Agent orchestration (designed for next iteration): LangGraph state graph coordinating the five agents.

## Data flow
Upload -> extraction -> cleaning -> chunking -> embeddings -> ChromaDB.
Question -> query embedding -> vector search -> top-K chunks -> grounded LLM response -> sources -> UI.

## Agent responsibilities
- Query Understanding Agent: classify intent, identify entities/domain and detect ambiguity.
- Retrieval Agent: formulate retrieval parameters, search and return ranked chunks.
- Response Generation Agent: synthesize an answer grounded in retrieved evidence.
- Clarification Agent: ask a focused follow-up when the request is underspecified.
- Conversation Memory Agent: retain relevant conversational context with explicit privacy controls.
- Orchestrator: route shared state between agents and manage conditional transitions.

## Initial data models
- Document: document_id, filename, file_type, domain, content_hash, status, created_at.
- Chunk: chunk_id, document_id, chunk_index, text, metadata.
- Embedding: chunk_id, model_name, vector.
- Query: query_id, text, domain, created_at.
- RetrievalResult: query_id, chunk_id, rank, distance.
- Response: response_id, query_id, answer, source_chunk_ids, status.

## Decisions and limitations
- ChromaDB local persistence keeps the first prototype simple.
- PostgreSQL is a planned metadata store; current prototype uses Chroma metadata to reduce setup time.
- Character-based chunking is used for a fast first implementation; token-aware and structure-aware chunking can be added after evaluation.
- Scanned PDFs need OCR, which is not included.
- Browser speech support varies; voice is documented but not implemented in this backend sprint.
- Multi-agent roles and orchestration are designed; a full LangGraph implementation is a follow-up milestone task.
