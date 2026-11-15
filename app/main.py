from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import QueryRequest
from app.ingestion import prepare_document
from app.vector_store import index_records, collection_count
from app.rag import answer_question

app = FastAPI(
    title="Multi-Agent RAG Knowledge Assistant",
    description="Milestone 1 document ingestion and RAG retrieval API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "RAG Knowledge Assistant API", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": collection_count()}

@app.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    domain: str = Form(..., description="Example: education or business"),
):
    content = await file.read()
    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 15 MB limit")
    try:
        document_id, records = prepare_document(file.filename or "upload", content, domain.strip().lower())
        indexed = index_records(records)
        return {
            "status": "indexed",
            "document_id": document_id,
            "filename": file.filename,
            "domain": domain.strip().lower(),
            "chunks_created": len(records),
            "chunks_indexed": indexed,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/query")
def query(request: QueryRequest):
    try:
        return answer_question(request.question, request.top_k, request.domain)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
