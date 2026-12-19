# Multi-Agent RAG Knowledge Assistant

An end-to-end, offline-first **Multi-Agent Retrieval-Augmented Generation (RAG)** knowledge assistant supporting **Education**, **Business**, and **Healthcare** domains. Users can ingest documents, ask questions via text or voice, receive grounded cited answers with full source transparency, and monitor system performance and knowledge gaps through an analytics dashboard.

---

## Tech Stack

| Layer | Technology / Library | Purpose |
|---|---|---|
| **Backend API** | FastAPI, Uvicorn | REST endpoints, request routing, and serving the web UI |
| **Language** | Python 3.11+ | Core backend & multi-agent orchestration |
| **Data Validation** | Pydantic v2 | Request/response schemas and validation |
| **Document Parsing** | PyMuPDF (`fitz`), `python-docx`, `pandas` | Text, table, PDF page number, and DOCX heading extraction |
| **Vector Store** | ChromaDB | Persistent local vector database (`./chroma_db`) with cosine similarity |
| **Embeddings** | Local Feature-Hash (default), Sentence Transformers (optional), OpenAI `text-embedding-3-small` (optional) | Text-to-vector conversion |
| **Answer Generation** | Extractive Sentence Synthesis (default), OpenAI `gpt-4o-mini` (optional) | Grounded, source-cited answers |
| **Analytics Storage** | SQLite (`./analytics.db`) | Query telemetry, confidence trends, and knowledge gap clustering |
| **Frontend UI** | HTML5, CSS3, Vanilla JavaScript | Upload, multi-turn Q&A, Clarification cards, Transparency Panel, Analytics Dashboard |
| **Voice Interaction** | Web Speech API (`SpeechRecognition` & `speechSynthesis`) | Browser Speech-to-Text input and chunked Text-to-Speech output |
| **Testing & Config** | `unittest`, `python-dotenv` | Automated unit/E2E tests and environment configuration |

---

## Core Capabilities

- **Knowledge Base Ingestion (`app/ingestion.py`, `app/vector_store.py`)**
  - Upload `.pdf`, `.docx`, `.txt`, and `.csv` files tagged by domain.
  - Preserves PDF `page_number` and DOCX heading `section` metadata.
  - Boundary-aware overlapping chunking (`CHUNK_SIZE=1200`, `CHUNK_OVERLAP=200`) and SHA-256 deduplication.
- **Multi-Agent Orchestration (`app/orchestrator.py`)**
  - **Conversation Memory Agent (`app/memory_agent.py`)**: Maintains ephemeral per-session history, resolves follow-up pronouns/ellipses, handles cross-domain switching, and prunes context to prevent prompt bloat.
  - **Query Understanding Agent (`app/query_understanding.py`)**: Classifies queries as `factual`, `procedural`, `comparative`, or `ambiguous`.
  - **Clarification Agent (`app/clarification_agent.py`)**: Detects vague, ambiguous, or multi-part queries, asks targeted follow-up questions with options, and refines queries after user reply.
  - **Retrieval Agent (`app/retrieval_agent.py`)**: Cosine search with 2x over-fetching, hybrid lexical-semantic reranking (`0.78 * vector + 0.22 * lexical`), and relevance threshold filtering.
  - **Response Generation Agent (`app/response_agent.py`)**: Produces grounded answers with inline `[filename, passage N]` citations and heuristic confidence indicators (`high`, `medium`, `low`, `none`).
- **Voice Input & Text-to-Speech (`web/index.html`)**
  - Speech-to-Text (`SpeechRecognition`) with Start, Stop, Restart, language selection, and error handling.
  - Chunked Text-to-Speech (`speechSynthesis`) with Play, Pause, Resume, Stop, voice, and speed controls.
- **Response Transparency Panel (`web/index.html`)**
  - Expandable evidence drawer showing source documents, retrieved chunks, relevance score bars, metadata, low-confidence notices, and clickable inline citations.
- **Query Analytics & Knowledge Gap Detection (`app/analytics_agent.py`)**
  - Separate SQLite telemetry (`./analytics.db`) with domain, query type, confidence, status, and date filtering.
  - Clusters repeated unanswered and low-confidence queries into prioritized Knowledge Gaps (`high`, `medium`, `low`).

---

## Project Structure

```text
├── app/
│   ├── main.py                  # FastAPI app & REST endpoints
│   ├── orchestrator.py          # Multi-agent sequential orchestrator
│   ├── ingestion.py             # PDF/DOCX/TXT/CSV parsing & chunking
│   ├── vector_store.py          # ChromaDB & embedding backends
│   ├── query_understanding.py   # Intent classification
│   ├── clarification_agent.py   # Ambiguity & multi-part detection
│   ├── memory_agent.py          # Ephemeral session memory
│   ├── retrieval_agent.py       # Hybrid reranked semantic retrieval
│   ├── response_agent.py        # Grounded answer synthesis
│   ├── analytics_agent.py       # SQLite telemetry & gap detection
│   ├── schemas.py               # Pydantic request/response models
│   └── config.py                # Environment configuration
├── web/
│   └── index.html               # 4-view web UI + Voice + Transparency + Analytics
├── sample_data/                 # Education, Business, and Healthcare sample docs
├── tests/                       # 48 unit & end-to-end integration tests
├── evaluation/                  # M2 & M4 benchmarks and query datasets
├── docs/                        # Technical docs, final report, demo guide, PPTX
├── architecture/                # Mermaid system architecture diagram
├── .env.example                 # Environment variable template
└── requirements.txt             # Python dependencies
```

---

## Setup & Run Locally (Windows PowerShell)

1. **Create virtual environment & install dependencies**
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   Copy-Item .env.example .env
   ```
   *(Default backends run offline with no API key required: `EMBEDDING_BACKEND=local_hash`, `QUERY_CLASSIFIER_BACKEND=rules`, `GENERATION_BACKEND=extractive`.)*

2. **Start the server**
   ```powershell
   .venv\Scripts\python.exe -m uvicorn app.main:app --reload
   ```

3. **Open in browser**
   - Web UI: **http://127.0.0.1:8000/** *(Chrome or Edge recommended for Web Speech API)*
   - Swagger API Docs: **http://127.0.0.1:8000/docs**

---

## Testing & Evaluation

```powershell
.venv\Scripts\python.exe -m compileall -q app tests evaluation
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m evaluation.evaluate_m4
```

- **Automated Tests**: `48/48` passing across ingestion, embeddings, M2/M3/M4 agents, API lifecycle, and 3-domain E2E flows.
- **3-Domain Benchmark**: `9/9 (100%)` cross-domain Top-1 retrieval, `16/16 (100%)` routing accuracy, `3/3` clarification accuracy, and `4/4` gap rejection.

**Live Demo**: https://multi-agent-rag-based-intelligent-5o9n.onrender.com
