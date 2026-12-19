from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from openai import AuthenticationError
from pathlib import Path

from app.schemas import QueryRequest
from app.ingestion import prepare_document
from app.vector_store import index_records, collection_count, list_documents
from app.orchestrator import QueryOrchestrator
from app.analytics_agent import QueryAnalyticsModule
from app.config import EMBEDDING_BACKEND, GENERATION_BACKEND, QUERY_CLASSIFIER_BACKEND, MIN_RELEVANCE_SCORE

app = FastAPI(
    title="Multi-Agent RAG Knowledge Assistant",
    description="Multi-agent knowledge-base query resolution, conversation memory, clarification, transparency, and analytics API",
    version="0.4.0",
)
analytics_module = QueryAnalyticsModule()
orchestrator = QueryOrchestrator(analytics_agent=analytics_module)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return FileResponse(Path(__file__).resolve().parent.parent / "web" / "index.html")

@app.get("/health")
def health():
    return {
        "status": "ok",
        "indexed_chunks": collection_count(),
        "embedding_backend": EMBEDDING_BACKEND,
        "generation_backend": GENERATION_BACKEND,
        "query_classifier_backend": QUERY_CLASSIFIER_BACKEND,
        "min_relevance_score": MIN_RELEVANCE_SCORE,
        "active_sessions": len(orchestrator.memory_agent.sessions),
        "milestone": "4.0",
    }

@app.get("/documents")
def documents():
    return list_documents()

@app.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    domain: str = Form(..., description="Example: education, business, or healthcare"),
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
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=503,
            detail="The embedding provider rejected the configured API key. Update OPENAI_API_KEY in .env, restart the server, and retry.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Indexing failed. Check embedding provider settings and service connectivity, then retry.",
        ) from exc

@app.post("/query")
def query(request: QueryRequest):
    return orchestrator.resolve(
        question=request.question,
        top_k=request.top_k,
        domain=request.domain,
        min_relevance_score=request.min_relevance_score,
        session_id=request.session_id,
        clarification_response=request.clarification_response,
    )

@app.post("/sessions")
def create_session():
    session = orchestrator.memory_agent.get_or_create_session()
    return {
        "session_id": session.session_id,
        "created_at": session.created_at,
        "status": "created",
    }

@app.get("/sessions/{session_id}")
def get_session(session_id: str):
    if session_id not in orchestrator.memory_agent.sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    session = orchestrator.memory_agent.sessions[session_id]
    return {
        "session_id": session.session_id,
        "active_domain": session.active_domain,
        "active_topic": session.active_topic,
        "turns_count": len(session.turns),
        "turns": [turn.to_dict() for turn in session.turns],
        "pending_clarification": session.pending_clarification,
    }

@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    existed = orchestrator.memory_agent.clear_session(session_id)
    if not existed:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "status": "cleared"}

@app.get("/analytics")
def get_analytics(
    domain: str | None = None,
    query_type: str | None = None,
    confidence_level: str | None = None,
    status: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    group_by: str = Query(default="domain", pattern="^(domain|query_type|confidence_level|status|date)$"),
):
    return analytics_module.get_dashboard(
        domain=domain,
        query_type=query_type,
        confidence_level=confidence_level,
        status=status,
        start_date=start_date,
        end_date=end_date,
        group_by=group_by,
    )

@app.get("/analytics/gaps")
def get_analytics_gaps(
    domain: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    min_occurrences: int = Query(default=1, ge=1, le=100),
):
    gaps = analytics_module.detect_knowledge_gaps(
        domain=domain,
        start_date=start_date,
        end_date=end_date,
        min_occurrences=min_occurrences,
    )
    return {"count": len(gaps), "gaps": gaps}

@app.get("/analytics/events")
def get_analytics_events(
    domain: str | None = None,
    query_type: str | None = None,
    confidence_level: str | None = None,
    status: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = Query(default=100, ge=1, le=1000),
):
    events = analytics_module.query_events(
        domain=domain,
        query_type=query_type,
        confidence_level=confidence_level,
        status=status,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
    )
    return {"count": len(events), "events": events}

@app.delete("/analytics")
def reset_analytics():
    analytics_module.clear()
    return {"status": "cleared"}
