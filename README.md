# Multi-Agent RAG Knowledge Assistant — Milestone 1

A starter implementation for document ingestion and semantic RAG retrieval across two domains.

## Stack
- Python 3.11+
- FastAPI
- ChromaDB (persistent local vector store)
- OpenAI embeddings and chat completion
- PyMuPDF, python-docx, pandas
- React/voice/multi-agent expansion is documented as the next layer; the first milestone prototype keeps the backend modular.

## 1. Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and add your OpenAI API key. Never commit `.env`.

## 2. Run
```powershell
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs for the interactive API.

## 3. Ingest sample documents
Use `POST /documents/upload` in Swagger and upload files from `sample_data/education` and `sample_data/business`.
Supported: PDF, DOCX, TXT, CSV.

## 4. Ask a question
Use `POST /query`:
```json
{
  "question": "What is the minimum attendance requirement?",
  "top_k": 5
}
```
The endpoint returns retrieved sources and, when an OpenAI key is configured, a grounded answer.

## 5. Run retrieval evaluation
After ingesting the sample files:
```powershell
python -m evaluation.evaluate
```
The starter evaluation uses expected source-document labels and reports Hit@1, Hit@3 and Hit@5. These are retrieval hit rates, not a substitute for human relevance judgments.

## Architecture
See `docs/system_architecture.md` and `architecture/system_architecture.mmd`.

## Important
- Chunk size and overlap are initial character-based settings, not token counts.
- Embeddings and answer generation require an OpenAI API key and internet access.
- ChromaDB is stored locally in `./chroma_db`.
- For production: add authentication, file-size limits, malware scanning, robust PDF OCR, background ingestion jobs, tenant isolation, observability, and proper secret management.
