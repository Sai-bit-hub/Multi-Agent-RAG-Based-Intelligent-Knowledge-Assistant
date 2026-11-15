# Research Findings and Technical Decisions

## RAG
Retrieval-Augmented Generation retrieves external knowledge at query time and supplies relevant passages to a language model. This improves grounding and enables answers to cite source documents, but retrieval quality and context quality remain critical.

## Embeddings and vector search
Embedding models map text to dense vectors. Semantic search compares query and chunk vectors; this prototype uses ChromaDB cosine distance. Lower distance indicates greater similarity for this collection configuration.

## Chunking
Chunking limits context size while preserving retrievable passages. Overlap reduces boundary loss. Initial character-based settings are 1200 characters with 200 overlap; evaluation should guide tuning. Structure-aware and token-aware chunking are future improvements.

## Multi-agent query resolution
A graph orchestrator can route shared state among specialized agents. The proposed roles are query understanding, retrieval, response generation, clarification and conversation memory. A controlled graph is preferred to unconstrained agent-to-agent loops because it is easier to test and observe.

## Web Speech API
The browser Web Speech API provides SpeechRecognition (speech-to-text where supported) and SpeechSynthesis (text-to-speech). Browser support and recognition availability vary; production applications should provide typed input and fallback options.

## Limitations
The initial prototype does not perform OCR for scanned PDFs, production-grade access control, reranking, multilingual evaluation or full multi-agent execution. These should be prioritized based on test results and later milestone requirements.
