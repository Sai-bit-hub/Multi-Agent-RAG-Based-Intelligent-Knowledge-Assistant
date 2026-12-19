# Multi-Agent RAG Knowledge Assistant (Milestones 1–4)

An end-to-end document ingestion, multi-agent RAG, voice-enabled, transparent, and analytics-driven knowledge assistant across **Education**, **Business**, and **Healthcare** domains.

## Core Capabilities
- **Knowledge Base Ingestion (`app/ingestion.py`, `app/vector_store.py`)**: Upload PDF, DOCX, TXT, and CSV files by domain; extracts page numbers and heading sections; chunks and indexes vectors into persistent local ChromaDB (`./chroma_db`).
- **Multi-Agent Orchestration (`app/orchestrator.py`)**:
  - **Query Understanding Agent (`app/query_understanding.py`)**: Classifies `factual`, `procedural`, `comparative`, and `ambiguous` intents.
  - **Clarification Agent (`app/clarification_agent.py`)**: Detects vague, ambiguous, or multi-part queries, asks targeted follow-up questions, and refines queries after user reply.
  - **Conversation Memory Agent (`app/memory_agent.py`)**: Maintains ephemeral per-session context, resolves follow-up pronouns/ellipses, handles domain switching, and prunes history to avoid prompt bloat.
  - **Retrieval Agent (`app/retrieval_agent.py`)**: Cosine search with over-fetching, hybrid lexical-semantic reranking, and configurable relevance threshold filtering.
  - **Response Generation Agent (`app/response_agent.py`)**: Grounded extractive (offline default) or OpenAI synthesis with inline `[filename, passage N]` citations and confidence scoring.
- **Voice Input & Text-to-Speech (`web/index.html`)**: Web Speech API `SpeechRecognition` (Start/Stop/Restart, language config, error handling) and chunked `speechSynthesis` playback (Start/Pause/Resume/Stop, voice/speed controls).
- **Response Transparency Panel (`web/index.html`)**: Expandable evidence drawer showing used documents, chunk scores, page/section/chunk metadata, low-confidence notices, and clickable inline citations.
- **Query Analytics & Knowledge Gap Detection (`app/analytics_agent.py`)**: Separate SQLite telemetry (`./analytics.db`) with domain/status/confidence/date filtering, trends, and thematic clustering of unanswered/low-confidence gaps.

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```
The default backends run locally with no API key required (`EMBEDDING_BACKEND=local_hash`, `QUERY_CLASSIFIER_BACKEND=rules`, `GENERATION_BACKEND=extractive`).

## Run the Application
```powershell
uvicorn app.main:app --reload
```
- Interactive Web UI: http://127.0.0.1:8000/
- Swagger API Docs: http://127.0.0.1:8000/docs

## Automated Tests & Evaluation
```powershell
.venv\Scripts\python.exe -m compileall -q app tests evaluation
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m evaluation.evaluate_m4
```

## Documentation
- [Technical Documentation](docs/technical_documentation.md)
- [Final Project Report](docs/final_project_report.md)
- [Final Demonstration Guide](docs/final_demo_guide.md)
- [System Architecture](docs/system_architecture.md) & [Diagram](architecture/system_architecture.mmd)
- [Data Models](docs/data_models.md)
