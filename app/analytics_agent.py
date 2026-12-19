"""Query Analytics and Knowledge Gap Detection Module (M4.1).

Stores query telemetry, retrieval scores, confidence trends, and detected knowledge gaps
in a dedicated SQLite store separate from the permanent ChromaDB knowledge base.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import ANALYTICS_DB_PATH

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does",
    "explain", "for", "from", "get", "give", "how", "i", "in", "is", "it", "me",
    "more", "my", "need", "of", "on", "or", "please", "policy", "rules", "should",
    "tell", "that", "the", "their", "them", "these", "they", "this", "those", "to",
    "was", "what", "when", "where", "which", "who", "why", "will", "with", "would",
}

UNANSWERED_STATUSES = {"no_results", "no_relevant_results", "insufficient_evidence"}


def extract_theme_tokens(text: str) -> list[str]:
    """Extracts normalized meaningful keywords for theme clustering."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    tokens = []
    for w in words:
        if w in STOP_WORDS or len(w) <= 2:
            continue
        # Simple suffix normalization so singular/plural cluster together
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        tokens.append(w)
    return list(dict.fromkeys(tokens))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class QueryAnalyticsModule:
    """Tracks query activity, confidence trends, and recurring knowledge gaps."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path if db_path is not None else ANALYTICS_DB_PATH
        self._lock = threading.Lock()
        # Keep one connection open when using :memory: so schema/data persists across calls
        self._mem_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._mem_conn.row_factory = sqlite3.Row
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self._mem_conn is not None:
            return self._mem_conn
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _close_if_needed(self, conn: sqlite3.Connection) -> None:
        if self._mem_conn is None:
            conn.close()

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS query_events (
                        event_id TEXT PRIMARY KEY,
                        created_at REAL NOT NULL,
                        iso_timestamp TEXT NOT NULL,
                        date_str TEXT NOT NULL,
                        session_id TEXT,
                        user_query TEXT NOT NULL,
                        resolved_query TEXT NOT NULL,
                        query_type TEXT NOT NULL,
                        domain TEXT NOT NULL,
                        resolution_status TEXT NOT NULL,
                        answer_status TEXT NOT NULL,
                        confidence_label TEXT NOT NULL,
                        confidence_score REAL NOT NULL,
                        needs_clarification INTEGER NOT NULL,
                        clarification_type TEXT,
                        retrieved_documents TEXT NOT NULL,
                        top_relevance_score REAL NOT NULL,
                        avg_relevance_score REAL NOT NULL,
                        sources_count INTEGER NOT NULL,
                        candidate_count INTEGER NOT NULL,
                        filtered_count INTEGER NOT NULL,
                        total_duration_ms REAL NOT NULL,
                        theme_tokens TEXT NOT NULL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_date ON query_events(date_str)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_domain ON query_events(domain)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_status ON query_events(resolution_status)")
                conn.commit()
            finally:
                self._close_if_needed(conn)

    def record_event(self, user_query: str, result: dict[str, Any], timestamp: float | None = None) -> dict[str, Any]:
        """Persists telemetry for one query resolution cycle."""
        now_ts = timestamp if timestamp is not None else time.time()
        dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        iso_ts = dt.isoformat()
        date_str = dt.strftime("%Y-%m-%d")

        analysis = result.get("query_analysis") or {}
        confidence = result.get("confidence") or {}
        clarification = result.get("clarification") or {}
        retrieval = result.get("retrieval") or {}
        memory = result.get("memory") or {}
        sources = result.get("sources") or []

        resolved_query = result.get("resolved_query") or user_query
        domain = (
            memory.get("active_domain")
            or (sources[0].get("domain") if sources else None)
            or "unspecified"
        )
        domain = str(domain).strip().lower() or "unspecified"

        scores = [float(s.get("relevance_score") or 0.0) for s in sources]
        top_rel = round(max(scores), 4) if scores else 0.0
        avg_rel = round(sum(scores) / len(scores), 4) if scores else 0.0

        doc_refs = []
        seen_docs = set()
        for src in sources:
            fname = src.get("filename", "unknown")
            doc_id = src.get("document_id", "")
            key = (doc_id, fname)
            if key not in seen_docs:
                seen_docs.add(key)
                doc_refs.append({
                    "document_id": doc_id,
                    "filename": fname,
                    "domain": src.get("domain", domain),
                    "relevance_score": round(float(src.get("relevance_score") or 0.0), 4),
                })

        needs_clarification = bool(
            clarification.get("is_required") or result.get("status") == "needs_clarification"
        )
        theme_tokens = extract_theme_tokens(resolved_query)

        event = {
            "event_id": result.get("request_id") or str(uuid.uuid4()),
            "created_at": now_ts,
            "iso_timestamp": iso_ts,
            "date_str": date_str,
            "session_id": result.get("session_id") or "",
            "user_query": user_query,
            "resolved_query": resolved_query,
            "query_type": analysis.get("query_type", "unknown"),
            "domain": domain,
            "resolution_status": result.get("status", "unknown"),
            "answer_status": result.get("answer_status", "unknown"),
            "confidence_label": str(confidence.get("label", "none")).lower(),
            "confidence_score": round(float(confidence.get("score") or 0.0), 4),
            "needs_clarification": 1 if needs_clarification else 0,
            "clarification_type": clarification.get("clarification_type"),
            "retrieved_documents": json.dumps(doc_refs),
            "top_relevance_score": top_rel,
            "avg_relevance_score": avg_rel,
            "sources_count": len(sources),
            "candidate_count": int(retrieval.get("candidate_count") or 0),
            "filtered_count": int(retrieval.get("filtered_count") or 0),
            "total_duration_ms": round(float(result.get("total_duration_ms") or 0.0), 2),
            "theme_tokens": json.dumps(theme_tokens),
        }

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO query_events (
                        event_id, created_at, iso_timestamp, date_str, session_id,
                        user_query, resolved_query, query_type, domain,
                        resolution_status, answer_status, confidence_label, confidence_score,
                        needs_clarification, clarification_type, retrieved_documents,
                        top_relevance_score, avg_relevance_score, sources_count,
                        candidate_count, filtered_count, total_duration_ms, theme_tokens
                    ) VALUES (
                        :event_id, :created_at, :iso_timestamp, :date_str, :session_id,
                        :user_query, :resolved_query, :query_type, :domain,
                        :resolution_status, :answer_status, :confidence_label, :confidence_score,
                        :needs_clarification, :clarification_type, :retrieved_documents,
                        :top_relevance_score, :avg_relevance_score, :sources_count,
                        :candidate_count, :filtered_count, :total_duration_ms, :theme_tokens
                    )
                    """,
                    event,
                )
                conn.commit()
            finally:
                self._close_if_needed(conn)
        return event

    def query_events(
        self,
        domain: str | None = None,
        query_type: str | None = None,
        confidence_level: str | None = None,
        status: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Fetches recorded query events matching optional filters."""
        clauses = []
        params: list[Any] = []

        if domain:
            clauses.append("LOWER(domain) = LOWER(?)")
            params.append(domain.strip())
        if query_type:
            clauses.append("LOWER(query_type) = LOWER(?)")
            params.append(query_type.strip())
        if confidence_level:
            clauses.append("LOWER(confidence_label) = LOWER(?)")
            params.append(confidence_level.strip())
        if status:
            norm_status = status.strip().lower()
            if norm_status == "unanswered":
                clauses.append("(resolution_status IN ('no_results', 'no_relevant_results', 'insufficient_evidence') OR answer_status = 'insufficient_evidence')")
            elif norm_status == "answered":
                clauses.append("resolution_status IN ('answered', 'answered_local')")
            elif norm_status == "low_confidence":
                clauses.append("(confidence_label IN ('low', 'none') AND needs_clarification = 0)")
            else:
                clauses.append("LOWER(resolution_status) = LOWER(?)")
                params.append(norm_status)
        if start_date:
            clauses.append("date_str >= ?")
            params.append(start_date.strip())
        if end_date:
            clauses.append("date_str <= ?")
            params.append(end_date.strip())

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM query_events {where_sql} ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(limit, 1000)))

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                self._close_if_needed(conn)

        events = []
        for r in rows:
            item = dict(r)
            item["needs_clarification"] = bool(item["needs_clarification"])
            item["retrieved_documents"] = json.loads(item["retrieved_documents"])
            item["theme_tokens"] = json.loads(item["theme_tokens"])
            events.append(item)
        return events

    def detect_knowledge_gaps(
        self,
        domain: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        min_occurrences: int = 1,
    ) -> list[dict[str, Any]]:
        """
        Clusters unanswered and low-confidence queries into thematic knowledge gaps.
        Repeated unanswered/low-confidence queries receive higher severity.
        """
        events = self.query_events(domain=domain, start_date=start_date, end_date=end_date, limit=1000)
        gap_candidates = []
        for ev in events:
            if ev["needs_clarification"]:
                continue
            is_unanswered = (
                ev["resolution_status"] in UNANSWERED_STATUSES
                or ev["answer_status"] == "insufficient_evidence"
                or ev["sources_count"] == 0
            )
            is_low_conf = ev["confidence_label"] in {"low", "none"}
            if is_unanswered or is_low_conf:
                gap_candidates.append((ev, is_unanswered, is_low_conf))

        clusters: list[dict[str, Any]] = []
        for ev, is_unanswered, is_low_conf in gap_candidates:
            tokens = set(ev["theme_tokens"]) or set(extract_theme_tokens(ev["user_query"]))
            ev_domain = ev["domain"] or "unspecified"

            matched = None
            best_sim = 0.0
            for cl in clusters:
                if cl["domain"] != ev_domain and ev_domain != "unspecified" and cl["domain"] != "unspecified":
                    continue
                sim = _jaccard(tokens, cl["tokens"])
                shared_count = len(tokens & cl["tokens"])
                if (sim >= 0.30 or shared_count >= 2) and sim > best_sim:
                    best_sim = sim
                    matched = cl

            if matched is None:
                clusters.append({
                    "domain": ev_domain,
                    "tokens": set(tokens),
                    "token_counts": Counter(tokens),
                    "events": [ev],
                    "unanswered_count": 1 if is_unanswered else 0,
                    "low_confidence_count": 1 if is_low_conf else 0,
                    "relevances": [ev["top_relevance_score"]],
                    "confidences": [ev["confidence_score"]],
                })
            else:
                matched["tokens"] |= tokens
                matched["token_counts"].update(tokens)
                matched["events"].append(ev)
                if is_unanswered:
                    matched["unanswered_count"] += 1
                if is_low_conf:
                    matched["low_confidence_count"] += 1
                matched["relevances"].append(ev["top_relevance_score"])
                matched["confidences"].append(ev["confidence_score"])

        gaps = []
        for idx, cl in enumerate(clusters, start=1):
            occ = len(cl["events"])
            if occ < min_occurrences:
                continue
            top_terms = [term for term, _ in cl["token_counts"].most_common(4)]
            theme_label = " ".join(top_terms) if top_terms else cl["events"][0]["resolved_query"][:60]
            avg_rel = round(sum(cl["relevances"]) / occ, 4)
            avg_conf = round(sum(cl["confidences"]) / occ, 4)

            if cl["unanswered_count"] >= 2 or (occ >= 3 and avg_rel < 0.15):
                severity = "high"
            elif cl["unanswered_count"] >= 1 or occ >= 2:
                severity = "medium"
            else:
                severity = "low"

            sample_queries = list(dict.fromkeys(e["user_query"] for e in cl["events"]))[:5]
            last_seen = max(e["iso_timestamp"] for e in cl["events"])
            target_domain = cl["domain"] if cl["domain"] != "unspecified" else "the relevant"

            gaps.append({
                "gap_id": f"gap-{idx}",
                "theme": theme_label,
                "domain": cl["domain"],
                "occurrence_count": occ,
                "unanswered_count": cl["unanswered_count"],
                "low_confidence_count": cl["low_confidence_count"],
                "avg_top_relevance": avg_rel,
                "avg_confidence": avg_conf,
                "severity": severity,
                "sample_queries": sample_queries,
                "last_seen": last_seen,
                "recommendation": f"Add or expand authoritative documentation covering '{theme_label}' in {target_domain} domain.",
            })

        severity_order = {"high": 0, "medium": 1, "low": 2}
        gaps.sort(key=lambda g: (severity_order.get(g["severity"], 3), -g["occurrence_count"], g["avg_top_relevance"]))
        return gaps

    def get_dashboard(
        self,
        domain: str | None = None,
        query_type: str | None = None,
        confidence_level: str | None = None,
        status: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        group_by: str = "domain",
    ) -> dict[str, Any]:
        """Returns comprehensive analytics metrics, breakdowns, trends, and knowledge gaps."""
        events = self.query_events(
            domain=domain,
            query_type=query_type,
            confidence_level=confidence_level,
            status=status,
            start_date=start_date,
            end_date=end_date,
            limit=1000,
        )
        total = len(events)
        answered = sum(1 for e in events if e["resolution_status"] in {"answered", "answered_local"})
        clarifications = sum(1 for e in events if e["needs_clarification"])
        unanswered = sum(
            1 for e in events
            if not e["needs_clarification"] and (
                e["resolution_status"] in UNANSWERED_STATUSES or e["answer_status"] == "insufficient_evidence"
            )
        )
        low_conf = sum(
            1 for e in events
            if not e["needs_clarification"] and e["confidence_label"] in {"low", "none"}
        )

        avg_conf = round(sum(e["confidence_score"] for e in events) / total, 4) if total else 0.0
        scored_events = [e for e in events if not e["needs_clarification"]]
        avg_rel = (
            round(sum(e["top_relevance_score"] for e in scored_events) / len(scored_events), 4)
            if scored_events else 0.0
        )
        avg_dur = round(sum(e["total_duration_ms"] for e in events) / total, 2) if total else 0.0

        # Grouping breakdown
        group_key_map = {
            "domain": lambda e: e["domain"],
            "query_type": lambda e: e["query_type"],
            "confidence_level": lambda e: e["confidence_label"],
            "status": lambda e: e["resolution_status"],
            "date": lambda e: e["date_str"],
        }
        extractor = group_key_map.get(group_by, group_key_map["domain"])
        groups_acc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ev in events:
            groups_acc[str(extractor(ev))].append(ev)

        grouped_breakdown = []
        for key, items in groups_acc.items():
            cnt = len(items)
            grouped_breakdown.append({
                "group": key,
                "count": cnt,
                "answered_count": sum(1 for i in items if i["resolution_status"] in {"answered", "answered_local"}),
                "unanswered_count": sum(1 for i in items if not i["needs_clarification"] and i["resolution_status"] in UNANSWERED_STATUSES),
                "low_confidence_count": sum(1 for i in items if not i["needs_clarification"] and i["confidence_label"] in {"low", "none"}),
                "clarification_count": sum(1 for i in items if i["needs_clarification"]),
                "avg_confidence": round(sum(i["confidence_score"] for i in items) / cnt, 4),
                "avg_relevance": round(sum(i["top_relevance_score"] for i in items) / cnt, 4),
            })
        grouped_breakdown.sort(key=lambda g: g["count"], reverse=True)

        # Confidence trends by date
        trends_acc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ev in events:
            trends_acc[ev["date_str"]].append(ev)
        confidence_trends = []
        for d in sorted(trends_acc.keys()):
            items = trends_acc[d]
            confidence_trends.append({
                "date": d,
                "queries": len(items),
                "avg_confidence": round(sum(i["confidence_score"] for i in items) / len(items), 4),
                "avg_relevance": round(sum(i["top_relevance_score"] for i in items) / len(items), 4),
                "unanswered_or_low": sum(
                    1 for i in items if not i["needs_clarification"] and (
                        i["resolution_status"] in UNANSWERED_STATUSES or i["confidence_label"] in {"low", "none"}
                    )
                ),
            })

        # Top recurring themes and referenced documents
        theme_counter: Counter[str] = Counter()
        doc_counter: Counter[str] = Counter()
        for ev in events:
            for tok in ev["theme_tokens"]:
                theme_counter[tok] += 1
            for doc in ev["retrieved_documents"]:
                doc_counter[doc.get("filename", "unknown")] += 1

        top_themes = [{"theme": t, "count": c} for t, c in theme_counter.most_common(10)]
        top_documents = [{"filename": f, "references": c} for f, c in doc_counter.most_common(10)]

        gaps = self.detect_knowledge_gaps(domain=domain, start_date=start_date, end_date=end_date)

        return {
            "summary": {
                "total_queries": total,
                "answered_count": answered,
                "clarification_count": clarifications,
                "clarification_rate": round(clarifications / total, 4) if total else 0.0,
                "unanswered_count": unanswered,
                "low_confidence_count": low_conf,
                "avg_confidence_score": avg_conf,
                "avg_top_relevance": avg_rel,
                "avg_duration_ms": avg_dur,
                "knowledge_gaps_count": len(gaps),
            },
            "filters": {
                "domain": domain,
                "query_type": query_type,
                "confidence_level": confidence_level,
                "status": status,
                "start_date": start_date,
                "end_date": end_date,
                "group_by": group_by,
            },
            "grouped_breakdown": grouped_breakdown,
            "confidence_trends": confidence_trends,
            "top_themes": top_themes,
            "top_documents": top_documents,
            "knowledge_gaps": gaps,
            "recent_events": events[:25],
        }

    def clear(self) -> None:
        """Clears all stored analytics events without affecting ChromaDB."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM query_events")
                conn.commit()
            finally:
                self._close_if_needed(conn)
