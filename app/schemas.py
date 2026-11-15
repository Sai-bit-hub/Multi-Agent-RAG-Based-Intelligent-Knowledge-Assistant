from pydantic import BaseModel, Field

class QueryRequest(BaseModel):
    question: str = Field(min_length=2)
    top_k: int = Field(default=5, ge=1, le=20)
    domain: str | None = None

class SourceResult(BaseModel):
    document_id: str
    filename: str
    domain: str
    chunk_id: str
    chunk_index: int
    text: str
    distance: float | None = None
