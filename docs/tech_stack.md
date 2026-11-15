# Technology Stack

| Layer | Technology | Milestone 1 role |
|---|---|---|
| API | FastAPI | Upload, health and query endpoints |
| Language | Python 3.11+ | Backend implementation |
| Embeddings | OpenAI text-embedding-3-small | Semantic vectors |
| LLM | OpenAI chat model (configurable) | Grounded answer generation |
| Vector store | ChromaDB | Local persistent vector index |
| PDF | PyMuPDF | Text extraction |
| DOCX | python-docx | Text/table extraction |
| CSV | pandas | Tabular text conversion |
| TXT | Python UTF-8 decoder | Text extraction |
| Voice | Web Speech API | Planned browser speech input/output |
| Agent orchestration | LangGraph | Designed for agent workflow; full graph is a later implementation step |
| Metadata DB | PostgreSQL | Proposed for expanded metadata/user data; not required by current prototype |
| Version control | Git/GitHub | Source control |

## Key configuration
- Embedding model: text-embedding-3-small.
- Initial chunk size: 1200 characters.
- Initial overlap: 200 characters.
- Similarity: cosine distance in ChromaDB.
- Retrieval: top-5 by default.
