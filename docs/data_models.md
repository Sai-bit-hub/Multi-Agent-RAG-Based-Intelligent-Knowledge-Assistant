# Data Models

## Document
`document_id`, `filename`, `file_type`, `domain`, `content_hash`, `status`, `created_at`

## Chunk
`chunk_id`, `document_id`, `chunk_index`, `text`, `metadata`

## Embedding
`chunk_id`, `model_name`, `vector`

## Query
`query_id`, `user_id`, `question`, `domain`, `created_at`

## RetrievalResult
`query_id`, `chunk_id`, `rank`, `distance`, `retrieved_at`

## Response
`response_id`, `query_id`, `answer`, `source_chunk_ids`, `status`, `created_at`

Current prototype stores chunk metadata and vectors in ChromaDB. PostgreSQL persistence for the broader relational schemas is a planned extension.
