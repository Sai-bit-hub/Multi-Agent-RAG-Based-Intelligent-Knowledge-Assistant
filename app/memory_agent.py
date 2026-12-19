"""Conversation Memory Agent — manages multi-turn sessions, context resolution,
follow-up rewriting, entity/topic tracking, and relevance-weighted anti-bloat pruning."""
from __future__ import annotations

import logging
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Key topics and regexes across Education, Business, and Healthcare domains
KNOWN_ENTITIES = {
    "attendance": ("attendance requirement", "education"),
    "medical exceptions": ("medical exceptions for attendance", "education"),
    "extension": ("academic extension", "education"),
    "assessment": ("coursework assessment weighting", "education"),
    "annual leave": ("annual leave entitlement", "business"),
    "leave": ("annual leave", "business"),
    "purchase": ("purchase approval process", "business"),
    "remote work": ("remote work policy", "business"),
    "probation": ("probationary period", "business"),
    "appointment": ("clinic appointment scheduling", "healthcare"),
    "cancellation": ("appointment cancellation policy", "healthcare"),
    "prescription": ("prescription refill process", "healthcare"),
    "refill": ("prescription refill process", "healthcare"),
    "telehealth": ("telehealth consultation guidelines", "healthcare"),
    "emergency": ("emergency triage protocol", "healthcare"),
    "hipaa": ("patient privacy and HIPAA consent", "healthcare"),
    "patient": ("patient clinic guidelines", "healthcare"),
}

PRONOUN_PATTERN = re.compile(r"\b(it|this|that|they|them|these|those)\b", re.I)
FOLLOW_UP_TRIGGERS = re.compile(
    r"^(?:what about|how about|tell me more|what else|and what about|and how about)\b",
    re.I,
)


@dataclass
class ConversationTurn:
    turn_id: str
    user_query: str
    resolved_query: str
    query_type: str
    domain: str | None
    answer: str
    answer_status: str
    confidence: dict
    referenced_documents: list[str]
    referenced_chunks: list[str]
    entities: list[str]
    active_topic: str | None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "user_query": self.user_query,
            "resolved_query": self.resolved_query,
            "query_type": self.query_type,
            "domain": self.domain,
            "answer": self.answer,
            "answer_status": self.answer_status,
            "confidence": self.confidence,
            "referenced_documents": self.referenced_documents,
            "referenced_chunks": self.referenced_chunks,
            "entities": self.entities,
            "active_topic": self.active_topic,
            "timestamp": self.timestamp,
        }


class SessionMemory:
    """Stores ephemeral conversation history for a single session, completely separate from vector DB."""

    def __init__(self, session_id: str, max_turns: int = 10):
        self.session_id = session_id
        self.max_turns = max_turns
        self.turns: deque[ConversationTurn] = deque(maxlen=max_turns)
        self.active_domain: str | None = None
        self.active_topic: str | None = None
        self.active_documents: set[str] = set()
        self.active_entities: set[str] = set()
        self.pending_clarification: dict | None = None
        self.created_at = time.time()
        self.updated_at = time.time()

    def add_turn(self, turn: ConversationTurn):
        self.turns.append(turn)
        if turn.domain:
            self.active_domain = turn.domain
        if turn.active_topic:
            self.active_topic = turn.active_topic
        for doc in turn.referenced_documents:
            self.active_documents.add(doc)
        for ent in turn.entities:
            self.active_entities.add(ent)
        self.pending_clarification = None
        self.updated_at = time.time()

    def set_pending_clarification(self, query: str, clarification_analysis: dict):
        self.pending_clarification = {
            "original_query": query,
            "clarification_analysis": clarification_analysis,
            "timestamp": time.time(),
        }
        self.updated_at = time.time()

    def clear_pending_clarification(self):
        self.pending_clarification = None

    def get_recent_turns(self, k: int = 5) -> list[ConversationTurn]:
        """Returns the last k turns (sliding window)."""
        turns_list = list(self.turns)
        return turns_list[-k:] if len(turns_list) > k else turns_list


class ConversationMemoryAgent:
    """Maintains multi-turn context, resolves follow-up queries, and manages session history."""

    def __init__(self, max_turns_per_session: int = 10, max_context_chars: int = 1200):
        self.sessions: dict[str, SessionMemory] = {}
        self.max_turns_per_session = max_turns_per_session
        self.max_context_chars = max_context_chars

    def get_or_create_session(self, session_id: str | None = None) -> SessionMemory:
        if not session_id:
            session_id = str(uuid.uuid4())
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionMemory(session_id, max_turns=self.max_turns_per_session)
        return self.sessions[session_id]

    def clear_session(self, session_id: str) -> bool:
        if session_id in self.sessions:
            del self.sessions[session_id]
            return True
        return False

    def extract_entities_and_topic(self, text: str, domain: str | None = None) -> tuple[list[str], str | None, str | None]:
        """Extracts recognizable entities, topics, and domain from a text string."""
        lower = text.lower()
        found_entities = []
        detected_topic = None
        detected_domain = domain

        for term, (canonical, d) in KNOWN_ENTITIES.items():
            if re.search(rf"\b{re.escape(term)}\b", lower):
                found_entities.append(canonical)
                if not detected_topic:
                    detected_topic = canonical
                if not detected_domain:
                    detected_domain = d

        return list(dict.fromkeys(found_entities)), detected_topic, detected_domain

    def resolve_context(self, question: str, session_id: str | None = None, domain: str | None = None) -> dict[str, Any]:
        """
        Analyzes question against conversation history. Resolves pronouns, elliptical follow-ups,
        and domain context switching. Enforces anti-bloat relevance pruning.
        """
        if not session_id or session_id not in self.sessions:
            new_session = self.get_or_create_session(session_id)
            entities, topic, detected_domain = self.extract_entities_and_topic(question, domain)
            text = question.strip()
            has_pronoun = bool(PRONOUN_PATTERN.search(text))
            is_trigger_start = bool(FOLLOW_UP_TRIGGERS.search(text))

            if has_pronoun or is_trigger_start:
                has_substantive = any(
                    w.lower() not in {"what", "how", "why", "is", "about", "it", "this", "that", "they", "them", "who", "approves"}
                    for w in re.findall(r"[\w'-]+", text)
                )
                if not has_substantive:
                    return {
                        "session_id": new_session.session_id,
                        "is_follow_up": True,
                        "resolved_query": question,
                        "context_used": False,
                        "active_domain": detected_domain or domain,
                        "active_topic": topic,
                        "context_summary": "",
                        "context_insufficient": True,
                        "insufficient_reason": "Query appears to be a follow-up, but there is no previous conversation history in this session.",
                        "turns_count": 0,
                    }

            return {
                "session_id": new_session.session_id,
                "is_follow_up": False,
                "resolved_query": question,
                "context_used": False,
                "active_domain": detected_domain or domain,
                "active_topic": topic,
                "context_summary": "",
                "context_insufficient": False,
                "turns_count": 0,
            }

        session = self.sessions[session_id]
        recent_turns = session.get_recent_turns(k=5)
        text = question.strip()
        words = re.findall(r"[\w'-]+", text)

        # 1. Detect domain switch (explicit domain param or detected domain differing from active domain)
        entities, topic, explicit_domain = self.extract_entities_and_topic(text, domain)
        active_domain = domain or explicit_domain
        domain_switched = False
        if explicit_domain and session.active_domain and explicit_domain != session.active_domain:
            domain_switched = True
            active_domain = explicit_domain
            session.active_domain = explicit_domain
            # Reset active_topic on domain switch unless the new query introduces one
            if topic:
                session.active_topic = topic
            else:
                session.active_topic = None
        elif not active_domain:
            active_domain = session.active_domain

        # 2. Check if this is a follow-up query requiring prior context
        has_pronoun = bool(PRONOUN_PATTERN.search(text))
        is_trigger_start = bool(FOLLOW_UP_TRIGGERS.search(text))
        is_very_short = len(words) <= 4 and not (explicit_domain and topic)
        needs_context = has_pronoun or is_trigger_start or is_very_short

        if not recent_turns and (has_pronoun or is_trigger_start):
            has_substantive = any(
                w.lower() not in {"what", "how", "why", "is", "about", "it", "this", "that", "they", "them", "who", "approves"}
                for w in words
            )
            if not has_substantive:
                return {
                    "session_id": session.session_id,
                    "is_follow_up": True,
                    "resolved_query": text,
                    "context_used": False,
                    "active_domain": active_domain,
                    "active_topic": topic,
                    "context_summary": "",
                    "context_insufficient": True,
                    "insufficient_reason": "Query appears to be a follow-up, but there is no previous conversation history in this session.",
                    "turns_count": 0,
                }

        resolved_query = text
        context_used = False
        last_turn = recent_turns[-1] if recent_turns else None
        ref_topic = (last_turn.active_topic if last_turn else None) or session.active_topic

        if needs_context and not domain_switched and not ref_topic and not topic:
            has_substantive = any(
                w.lower() not in {"what", "how", "why", "is", "about", "it", "this", "that", "they", "them", "these", "those", "who", "approves", "tell", "me", "more", "else"}
                for w in words
            )
            if not has_substantive or has_pronoun:
                return {
                    "session_id": session.session_id,
                    "is_follow_up": True,
                    "resolved_query": text,
                    "context_used": False,
                    "active_domain": active_domain,
                    "active_topic": None,
                    "context_summary": "",
                    "context_insufficient": True,
                    "insufficient_reason": "Query depends on prior conversation context, which is unavailable or lacks a clear subject.",
                    "turns_count": len(session.turns),
                }

        if recent_turns and last_turn and not domain_switched and needs_context:
            if has_pronoun and ref_topic:
                resolved_query = PRONOUN_PATTERN.sub(ref_topic, text, count=1)
                context_used = True
            elif is_trigger_start and ref_topic:
                if "medical exceptions" in text.lower() and "attendance" in ref_topic.lower():
                    resolved_query = f"{text} for {ref_topic}?"
                elif "who approves" in text.lower() or "who records" in text.lower():
                    resolved_query = f"{text} for {ref_topic}?"
                elif "how many days" in text.lower() or "how long" in text.lower():
                    resolved_query = f"{text} for {ref_topic}?"
                elif text.lower().startswith(("what about", "how about", "tell me more")):
                    resolved_query = f"{text} regarding {ref_topic}?"
                else:
                    resolved_query = f"{text} ({ref_topic})"
                context_used = True
            elif is_very_short and ref_topic and not any(w in text.lower() for w in ref_topic.lower().split()):
                resolved_query = f"{text} in relation to {ref_topic}"
                context_used = True

        # 3. Construct concise pruned context summary for downstream agents (Anti-bloat)
        context_summary = self._build_pruned_context(recent_turns, active_domain, entities)

        return {
            "session_id": session.session_id,
            "is_follow_up": context_used or (bool(recent_turns) and not domain_switched),
            "resolved_query": resolved_query,
            "context_used": context_used,
            "active_domain": active_domain,
            "active_topic": topic or (last_turn.active_topic if last_turn and not domain_switched else session.active_topic),
            "context_summary": context_summary,
            "context_insufficient": False,
            "turns_count": len(session.turns),
            "recent_turns": [t.to_dict() for t in recent_turns],
        }

    def _build_pruned_context(
        self,
        recent_turns: list[ConversationTurn],
        current_domain: str | None,
        current_entities: list[str] | None = None,
    ) -> str:
        """Selects domain-relevant turns prioritized by entity overlap & recency within max_context_chars."""
        if not recent_turns:
            return ""

        entity_set = set(current_entities or [])
        scored_turns = []
        total_len = len(recent_turns)
        for idx, turn in enumerate(recent_turns):
            if current_domain and turn.domain and turn.domain.lower() != current_domain.lower():
                continue
            overlap = len(entity_set & set(turn.entities)) if entity_set else 0
            recency_weight = (idx + 1) / max(1, total_len)
            scored_turns.append((overlap + recency_weight, idx, turn))

        # Keep highest-scoring turns while fitting in budget, then preserve chronological order
        scored_turns.sort(key=lambda item: item[0], reverse=True)
        chosen = []
        char_count = 0
        for _, idx, turn in scored_turns:
            summary_item = f"User: {turn.user_query}\nAssistant: {turn.answer[:160]}"
            sep_len = 5 if chosen else 0
            if char_count + sep_len + len(summary_item) > self.max_context_chars:
                continue
            chosen.append((idx, summary_item))
            char_count += sep_len + len(summary_item)

        chosen.sort(key=lambda item: item[0])
        return "\n---\n".join(text for _, text in chosen)

    def record_turn(
        self,
        session_id: str,
        user_query: str,
        resolved_query: str,
        query_type: str,
        domain: str | None,
        answer: str,
        answer_status: str,
        confidence: dict,
        sources: list[dict],
    ) -> ConversationTurn:
        """Records a completed turn in session memory."""
        session = self.get_or_create_session(session_id)
        docs = [s.get("filename") for s in sources if s.get("filename")]
        chunks = [s.get("chunk_id") for s in sources if s.get("chunk_id")]
        entities, topic, _ = self.extract_entities_and_topic(resolved_query, domain)

        turn = ConversationTurn(
            turn_id=str(uuid.uuid4()),
            user_query=user_query,
            resolved_query=resolved_query,
            query_type=query_type,
            domain=domain or session.active_domain,
            answer=answer,
            answer_status=answer_status,
            confidence=confidence,
            referenced_documents=list(dict.fromkeys(docs)),
            referenced_chunks=chunks,
            entities=entities,
            active_topic=topic or session.active_topic,
        )
        session.add_turn(turn)
        return turn
