"""Clarification Agent — detects ambiguous, incomplete, or multi-part queries,
generates targeted follow-up questions, and refines queries with user responses."""
from __future__ import annotations

import logging
import re

from app.config import OPENAI_API_KEY, QUERY_CLASSIFIER_BACKEND

logger = logging.getLogger(__name__)

# Domain known topics for generating concise, targeted clarification options
DOMAIN_TOPICS = {
    "education": [
        "Student attendance requirements (75% rule, medical exceptions)",
        "Academic assignment extensions (submission process, deadlines)",
        "Coursework assessment weighting and components",
    ],
    "business": [
        "Annual leave entitlement and notice requirements",
        "Purchase request approval process and authorization thresholds",
        "Probationary period evaluation and remote work guidelines",
    ],
    "healthcare": [
        "Appointment scheduling and 24-hour cancellation rules",
        "Prescription refill requests and telehealth consultations",
        "Emergency triage procedures and patient privacy (HIPAA)",
    ],
}

UNDERSPECIFIED_PATTERNS = [
    (re.compile(r"^(?:what is the policy|tell me the policy|explain the rules?|what are the requirements?|what are the rules?)\??$", re.I),
     "missing_topic", "The request does not specify which policy or requirement you need."),
    (re.compile(r"^(?:what about (?:it|that|this)|tell me more|explain (?:it|that|this)|what should i do(?: about (?:it|that|this))?|can you help me|help me with (?:it|that|this)|why|what|how)\??$", re.I),
     "vague_request", "The query does not identify a searchable subject or action."),
    (re.compile(r"^(?:how (?:do|can) i apply\??|how to apply\??|how to submit\??|how do i request\??|how do i cancel\??)$", re.I),
     "missing_action_target", "The query asks how to apply, submit, or cancel without stating what is being requested."),
    (re.compile(r"^(?:is it allowed\??|can i do that\??|what happens next\??)$", re.I),
     "missing_context", "The query lacks the specific condition or procedure in question."),
]

AMBIGUOUS_TERMS = {
    "leave": ("annual leave (business)", "academic leave / absence (education)"),
    "extension": ("academic assignment extension (education)", "employment contract extension (business)"),
    "attendance": ("student course attendance (education)", "workplace hours / attendance (business)"),
    "approval": ("purchase or remote work approval (business)", "medical exception approval (education)"),
    "policy": ("education policy", "business handbook policy"),
    "deadline": ("assignment submission deadline (education)", "appointment cancellation notice window (healthcare)"),
    "privacy": ("information security policy (business)", "patient HIPAA privacy notice (healthcare)"),
}

COMPARATIVE_PREFIX = re.compile(r"^(?:compare|contrast|difference(?:s)? between)\b", re.I)
MULTI_PART_SPLIT = re.compile(
    r"\b(?:and also|and\s+(?:what|how|where|when|who|can|is|does)|;\s*|\s*,\s*and\s+(?:what|how|where|when|who|can|is|does))\b",
    re.I,
)


class ClarificationAgent:
    """Detects query ambiguity, manages multi-part requirements, and refines queries."""

    def __init__(self, use_llm: bool | None = None):
        self.use_llm = (QUERY_CLASSIFIER_BACKEND == "openai" and bool(OPENAI_API_KEY)) if use_llm is None else use_llm

    def analyze(self, question: str, domain: str | None = None, conversation_context: dict | None = None) -> dict:
        """Analyzes question for ambiguity, missing context, or multi-part structures."""
        text = question.strip()

        # Comparative queries explicitly comparing two concepts should not be flagged as multi-part ambiguity
        if COMPARATIVE_PREFIX.match(text):
            return self._check_single_query_ambiguity(text, domain, conversation_context)

        multi_part = self.detect_multi_part(text)

        # 1. Check multi-part query requirements
        if multi_part["is_multi_part"]:
            sub_analyses = [self._check_single_query_ambiguity(sq, domain, conversation_context) for sq in multi_part["sub_queries"]]
            any_vague = any(sa["needs_clarification"] for sa in sub_analyses)
            cross_domain = multi_part.get("cross_domain", False)

            if cross_domain or any_vague:
                follow_up = (
                    "Your question spans multiple topics. Would you like to focus on one topic first?"
                    if cross_domain
                    else "Part of your question needs more detail. Which item should we clarify first?"
                )
                return {
                    "needs_clarification": True,
                    "clarification_type": "multi_part_ambiguity",
                    "reason": "The query combines multiple distinct requirements across domains or contains vague components.",
                    "follow_up_question": follow_up,
                    "suggested_options": multi_part["sub_queries"],
                    "multi_part": multi_part,
                    "original_query": text,
                }
            return {
                "needs_clarification": False,
                "clarification_type": "none",
                "reason": "Multi-part query contains clear, resolvable sub-components.",
                "follow_up_question": None,
                "suggested_options": [],
                "multi_part": multi_part,
                "original_query": text,
            }

        # 2. Single query ambiguity check
        return self._check_single_query_ambiguity(text, domain, conversation_context)

    def _check_single_query_ambiguity(self, text: str, domain: str | None = None, conversation_context: dict | None = None) -> dict:
        norm = text.rstrip(" ?.!\t").strip()
        words = re.findall(r"[\w'-]+", norm)

        # Check pronoun-only or vague phrases
        for pattern, c_type, reason in UNDERSPECIFIED_PATTERNS:
            if pattern.match(norm):
                if conversation_context and conversation_context.get("active_topic"):
                    return {
                        "needs_clarification": False,
                        "clarification_type": "resolved_via_context",
                        "reason": f"Resolved via conversation context topic: {conversation_context['active_topic']}",
                        "follow_up_question": None,
                        "suggested_options": [],
                        "original_query": text,
                    }
                return self._generate_clarification(c_type, reason, text, domain)

        # Extremely short or empty
        if len(words) < 2 or re.fullmatch(r"(?:this|that|it|they|them|rules?|policy|help)", norm, re.I):
            if conversation_context and conversation_context.get("active_topic"):
                return {
                    "needs_clarification": False,
                    "clarification_type": "resolved_via_context",
                    "reason": f"Resolved via conversation context topic: {conversation_context['active_topic']}",
                    "follow_up_question": None,
                    "suggested_options": [],
                    "original_query": text,
                }
            return self._generate_clarification(
                "insufficient_information",
                "The query contains too few keywords to identify what information you are seeking.",
                text,
                domain,
            )

        # Pronoun without context
        if len(words) <= 4 and re.search(r"\b(it|this|that|they|them)\b", norm, re.I):
            has_substantive_noun = any(
                w.lower() not in {"what", "how", "why", "is", "are", "about", "it", "this", "that", "they", "them", "can", "do", "does", "the", "a", "an"}
                for w in words
            )
            if not has_substantive_noun and (not conversation_context or not conversation_context.get("active_topic")):
                return self._generate_clarification(
                    "unresolved_reference",
                    "The query uses pronouns (like 'it' or 'that') without a clear subject.",
                    text,
                    domain,
                )

        # Check ambiguous umbrella terms without a specified domain
        lower = norm.lower()
        if not domain:
            for term, interpretations in AMBIGUOUS_TERMS.items():
                pattern = rf"\b{re.escape(term)}\b"
                if re.search(pattern, lower):
                    has_domain_hint = any(
                        kw in lower
                        for kw in [
                            "student", "academic", "course", "employee", "work", "job",
                            "purchase", "company", "school", "university", "hr", "annual leave",
                            "patient", "clinic", "doctor", "prescription", "appointment", "hipaa", "telehealth",
                        ]
                    )
                    if not has_domain_hint and len(words) <= 6:
                        return {
                            "needs_clarification": True,
                            "clarification_type": "ambiguous_terminology",
                            "reason": f"'{term}' could refer to {interpretations[0]} or {interpretations[1]}.",
                            "follow_up_question": f"Did you mean {interpretations[0]} or {interpretations[1]}?",
                            "suggested_options": [
                                interpretations[0].capitalize(),
                                interpretations[1].capitalize(),
                            ],
                            "original_query": text,
                        }

        return {
            "needs_clarification": False,
            "clarification_type": "none",
            "reason": "Query is sufficiently specific for retrieval.",
            "follow_up_question": None,
            "suggested_options": [],
            "original_query": text,
        }

    def _generate_clarification(self, c_type: str, reason: str, text: str, domain: str | None = None) -> dict:
        """Constructs a concise, targeted follow-up question and actionable options."""
        if domain and domain.lower() in DOMAIN_TOPICS:
            topics = DOMAIN_TOPICS[domain.lower()]
            follow_up = f"Which {domain} topic would you like to know about?"
            options = topics[:3]
        else:
            follow_up = "Which topic or domain are you asking about?"
            options = [
                "Student attendance requirements (Education)",
                "Academic assignment extensions (Education)",
                "Employee annual leave policy (Business)",
                "Appointment scheduling and refills (Healthcare)",
            ]

        return {
            "needs_clarification": True,
            "clarification_type": c_type,
            "reason": reason,
            "follow_up_question": follow_up,
            "suggested_options": options,
            "original_query": text,
        }

    def detect_multi_part(self, text: str) -> dict:
        """Detects whether a query contains multiple sub-requirements and extracts them."""
        parts = [p.strip() for p in MULTI_PART_SPLIT.split(text) if p.strip()]
        if len(parts) < 2:
            q_parts = [p.strip() for p in re.split(r"\?+", text) if p.strip()]
            if len(q_parts) >= 2:
                parts = [p + "?" if not p.endswith("?") else p for p in q_parts]

        if len(parts) >= 2:
            domains_seen = set()
            for p in parts:
                if re.search(r"\b(attendance|academic|extension|student|course|exam|assessment)\b", p, re.I):
                    domains_seen.add("education")
                if re.search(r"\b(leave|employee|purchase|manager|annual|approval|remote)\b", p, re.I):
                    domains_seen.add("business")
                if re.search(r"\b(patient|clinic|appointment|prescription|refill|telehealth|emergency|hipaa|doctor)\b", p, re.I):
                    domains_seen.add("healthcare")
            cross_domain = len(domains_seen) >= 2

            return {
                "is_multi_part": True,
                "sub_queries": parts,
                "cross_domain": cross_domain,
                "count": len(parts),
            }

        return {
            "is_multi_part": False,
            "sub_queries": [text],
            "cross_domain": False,
            "count": 1,
        }

    def refine_query(self, original_query: str, clarification_response: str) -> str:
        """Combines original query and clarification response into a refined, high-intent query."""
        orig = original_query.strip().rstrip(" ?.!\t")
        resp = clarification_response.strip().rstrip(" ?.!\t")

        cleaned_resp = re.sub(r"\s*\([^)]*\)", "", resp).strip()

        if len(cleaned_resp.split()) >= 4 and any(
            cleaned_resp.lower().startswith(q) for q in ["what", "how", "why", "when", "where", "can", "is", "compare"]
        ):
            return cleaned_resp + "?"

        if re.search(r"^(?:what is the policy|what are the requirements|tell me the policy|rules?|policy)$", orig, re.I):
            return f"What is the policy for {cleaned_resp}?"

        if re.search(r"^how (?:do i|to) (?:apply|request|submit|cancel)$", orig, re.I):
            prep = "for " if not cleaned_resp.lower().startswith(("for", "to", "an", "a")) else ""
            return f"How do I request {prep}{cleaned_resp}?"

        if re.search(r"^(?:what about|tell me more(?: about)?|explain)\s+(?:it|that|this)$", orig, re.I):
            return f"Explain {cleaned_resp}?"

        return f"{orig} regarding {cleaned_resp}?"
