"""Semantic retrieval with hybrid lexical-semantic reranking, metadata preservation, and score filtering."""
from __future__ import annotations

import re
from app.config import MIN_RELEVANCE_SCORE
from app.vector_store import collection_count, search

_TERM_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "should",
    "the", "this", "that", "to", "was", "what", "when", "where", "which", "who",
    "why", "with",
}


def _lexical_overlap_score(query: str, text: str) -> float:
    """Computes normalized keyword overlap + phrase match bonus in [0, 1]."""
    q_terms = {w for w in _TERM_RE.findall(query.lower()) if w not in _STOP_WORDS and len(w) > 1}
    if not q_terms:
        return 0.0
    t_lower = text.lower()
    t_terms = set(_TERM_RE.findall(t_lower))
    overlap = len(q_terms & t_terms) / len(q_terms)
    # Bonus if multi-word query phrase or 2-gram appears verbatim
    q_words = [w for w in _TERM_RE.findall(query.lower()) if w not in _STOP_WORDS]
    bigram_hits = 0
    if len(q_words) >= 2:
        bigrams = [f"{q_words[i]} {q_words[i + 1]}" for i in range(len(q_words) - 1)]
        bigram_hits = sum(1 for bg in bigrams if bg in t_lower) / len(bigrams)
    return min(1.0, (0.75 * overlap) + (0.25 * bigram_hits))


class RetrievalAgent:
    def __init__(self, min_relevance_score: float | None = None, hybrid_rerank: bool = True):
        self.min_relevance_score = MIN_RELEVANCE_SCORE if min_relevance_score is None else min_relevance_score
        self.hybrid_rerank = hybrid_rerank
        if not 0 <= self.min_relevance_score <= 1:
            raise ValueError("min_relevance_score must be between 0 and 1")

    def retrieve(
        self,
        question: str,
        query_analysis: dict,
        top_k: int = 5,
        domain: str | None = None,
        threshold: float | None = None,
    ) -> dict:
        cutoff = self.min_relevance_score if threshold is None else threshold
        if not 0 <= cutoff <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if query_analysis.get("query_type") == "ambiguous":
            return {
                "status": "clarification_required",
                "candidates": [],
                "sources": [],
                "candidate_count": 0,
                "filtered_count": 0,
                "threshold": cutoff,
            }
        # Avoid embedding/API calls for an empty vector store.
        if collection_count() == 0:
            return {
                "status": "no_results",
                "candidates": [],
                "sources": [],
                "candidate_count": 0,
                "filtered_count": 0,
                "threshold": cutoff,
            }

        # Over-fetch candidates when hybrid reranking is enabled so filtering doesn't truncate relevant hits.
        fetch_k = max(top_k * 2, 10) if self.hybrid_rerank else top_k
        candidates = search(question, top_k=fetch_k, domain=domain)

        ranked = []
        for hit in candidates:
            distance = float(hit.get("distance", 1.0))
            vector_score = max(0.0, min(1.0, 1.0 - distance))
            metadata = hit.get("metadata") or {}
            text = hit.get("text", "")
            lex_score = _lexical_overlap_score(question, text) if self.hybrid_rerank else 0.0
            ranking_score = round((0.78 * vector_score) + (0.22 * lex_score), 4) if self.hybrid_rerank else vector_score

            ranked.append({
                "document_id": metadata.get("document_id", ""),
                "filename": metadata.get("filename", "unknown"),
                "domain": metadata.get("domain", ""),
                "file_type": metadata.get("file_type", ""),
                "chunk_id": hit.get("chunk_id", ""),
                "chunk_index": metadata.get("chunk_index", 0),
                "page_number": metadata.get("page_number"),
                "section": metadata.get("section"),
                "text": text,
                "distance": distance,
                "relevance_score": vector_score,
                "lexical_score": round(lex_score, 4),
                "ranking_score": ranking_score,
                "rank": 0,
            })

        sort_key = "ranking_score" if self.hybrid_rerank else "relevance_score"
        ranked.sort(key=lambda item: (item[sort_key], item["relevance_score"]), reverse=True)

        filtered = [hit for hit in ranked if hit["relevance_score"] >= cutoff][:top_k]
        for idx, hit in enumerate(filtered, start=1):
            hit["rank"] = idx

        return {
            "status": "retrieved" if filtered else "no_relevant_results",
            "candidates": ranked,
            "sources": filtered,
            "candidate_count": len(ranked),
            "filtered_count": len(ranked) - len(filtered),
            "threshold": cutoff,
            "hybrid_rerank": self.hybrid_rerank,
        }
