"""Backward-compatible entry point for the current multi-agent query pipeline."""
from app.orchestrator import QueryOrchestrator


def answer_question(question: str, top_k: int = 5, domain: str | None = None):
    return QueryOrchestrator().resolve(question=question, top_k=top_k, domain=domain)
