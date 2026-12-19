from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    session_id: str | None = None
    clarification_response: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    domain: str | None = None
    min_relevance_score: float | None = Field(default=None, ge=0, le=1)


class SourceResult(BaseModel):
    document_id: str
    filename: str
    domain: str
    chunk_id: str
    chunk_index: int
    text: str
    distance: float | None = None
    relevance_score: float | None = None
    rank: int | None = None
    page_number: int | None = None
    section: str | None = None
    citation_tag: str | None = None


class ClarificationDetails(BaseModel):
    is_required: bool = False
    clarification_type: str | None = None
    reason: str | None = None
    follow_up_question: str | None = None
    suggested_options: list[str] = Field(default_factory=list)
    multi_part: dict[str, Any] | None = None


class MemoryContextDetails(BaseModel):
    session_id: str
    is_follow_up: bool = False
    resolved_query: str
    context_used: bool = False
    active_domain: str | None = None
    active_topic: str | None = None
    turns_count: int = 0
    context_insufficient: bool = False


class StageTiming(BaseModel):
    agent: str
    status: str
    duration_ms: float


class QueryResponse(BaseModel):
    request_id: str
    session_id: str
    status: str
    resolved_query: str
    query_analysis: dict[str, Any]
    clarification: ClarificationDetails | None = None
    memory: MemoryContextDetails | None = None
    retrieval: dict[str, Any]
    answer: str
    answer_status: str
    confidence: dict[str, Any]
    sources: list[SourceResult]
    stages: list[StageTiming]
    errors: list[dict[str, Any]]
    total_duration_ms: float
