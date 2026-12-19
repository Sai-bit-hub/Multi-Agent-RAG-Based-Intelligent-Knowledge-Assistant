"""Query intent classification and routing metadata."""
from __future__ import annotations

import json
import logging
import re

from openai import OpenAI

from app.config import CHAT_MODEL, OPENAI_API_KEY, QUERY_CLASSIFIER_BACKEND

logger = logging.getLogger(__name__)

QUERY_TYPES = {"factual", "procedural", "comparative", "ambiguous"}

CLASSIFICATION_PROMPT = """You are the Query Understanding Agent for a multi-domain RAG assistant.
Classify one user query into exactly one category:
- comparative: asks to compare, contrast, evaluate differences/similarities, or choose between two or more policies, processes, or items.
- procedural: asks how to perform an action, requests step-by-step instructions, workflows, or submission/application processes.
- factual: asks a specific, answerable question about a rule, threshold, timeframe, definition, eligibility, or fact.
- ambiguous: too vague, underspecified, or missing its core subject (e.g., "What is the policy?" or "Help me with it") to retrieve useful evidence without clarification.

Do not classify a short but specific factual question (e.g., "Minimum attendance?") as ambiguous.
Return strict JSON only with keys: query_type, confidence (0.0 to 1.0), route ("semantic_retrieval" or "clarification"), needs_clarification (boolean), and reason (concise explanation under 120 chars)."""

COMPARATIVE = re.compile(
    r"\b(compare|comparison|contrast|versus|vs\.?|difference(?:s)? between|differ(?:s|ent)? from|similarit(?:y|ies)|which (?:is|one)|better than|pros and cons)\b",
    re.I,
)
PROCEDURAL = re.compile(
    r"\b(how (?:do|can|should|would|to)|steps? (?:to|for|required)|step[- ]by[- ]step|procedure|process (?:for|to)|instructions?|guide|apply for|request(?:ing)?|submit(?:ting)?|complete|cancel(?:ling)?|reschedul(?:e|ing)|refill(?:ing)?)\b",
    re.I,
)
VAGUE = re.compile(
    r"^(?:what about (?:it|that|this)|tell me more|explain (?:it|that|this)|what should i do(?: about (?:it|that|this))?|can you help me|help me with (?:it|that|this)|what is the policy|tell me the policy|what are the requirements|what are the rules|how (?:do|can) i apply|how to apply|how to submit|how do i request|why|what|how)$",
    re.I,
)


def classify_with_rules(question: str) -> dict:
    """Fast, deterministic classification optimized for factual, procedural, comparative, and ambiguous routing."""
    text = " ".join(question.strip().split())
    normalized = text.rstrip(" ?.!\t")
    words = re.findall(r"[\w'-]+", text)

    if len(words) < 2 or VAGUE.match(normalized) or re.fullmatch(r"(?:this|that|it|they|them)", normalized, re.I):
        return {
            "query_type": "ambiguous",
            "confidence": 0.92,
            "route": "clarification",
            "needs_clarification": True,
            "reason": "The question does not identify a searchable subject or request.",
        }

    if COMPARATIVE.search(text):
        return {
            "query_type": "comparative",
            "confidence": 0.92,
            "route": "semantic_retrieval",
            "needs_clarification": False,
            "reason": "The question asks to compare or distinguish items.",
        }

    if PROCEDURAL.search(text):
        return {
            "query_type": "procedural",
            "confidence": 0.89,
            "route": "semantic_retrieval",
            "needs_clarification": False,
            "reason": "The question asks for a process or action steps.",
        }

    # A short pronoun-only question without a specific noun is missing its subject.
    if len(words) <= 4 and re.search(r"\b(it|this|that|they|them)\b", text, re.I):
        substantive = [
            w for w in words
            if w.lower() not in {"what", "how", "why", "is", "are", "about", "it", "this", "that", "they", "them", "can", "do", "does", "the", "a", "an"}
        ]
        if not substantive:
            return {
                "query_type": "ambiguous",
                "confidence": 0.74,
                "route": "clarification",
                "needs_clarification": True,
                "reason": "The subject is unclear without more context.",
            }

    return {
        "query_type": "factual",
        "confidence": 0.72,
        "route": "semantic_retrieval",
        "needs_clarification": False,
        "reason": "The question requests information that can be checked against the documents.",
    }


class QueryUnderstandingAgent:
    def __init__(self, use_llm: bool | None = None):
        self.use_llm = (QUERY_CLASSIFIER_BACKEND == "openai" and bool(OPENAI_API_KEY)) if use_llm is None else use_llm

    def classify(self, question: str, conversation_context: str | None = None) -> dict:
        rule_result = classify_with_rules(question)
        if not self.use_llm:
            return {**rule_result, "method": "rules"}
        try:
            user_content = (
                question
                if not conversation_context
                else f"Recent conversation context (for continuity only):\n{conversation_context}\n\nCurrent question:\n{question}"
            )
            response = OpenAI(api_key=OPENAI_API_KEY).chat.completions.create(
                model=CHAT_MODEL,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": CLASSIFICATION_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            )
            parsed = json.loads(response.choices[0].message.content or "{}")
            query_type = parsed.get("query_type")
            confidence = float(parsed.get("confidence", 0))
            if query_type not in QUERY_TYPES or not 0 <= confidence <= 1:
                raise ValueError("Classifier returned an invalid category or confidence.")
            needs_clarification = query_type == "ambiguous" or bool(parsed.get("needs_clarification", False))
            return {
                "query_type": query_type,
                "confidence": confidence,
                "route": "clarification" if needs_clarification else "semantic_retrieval",
                "needs_clarification": needs_clarification,
                "reason": str(parsed.get("reason", "Classified by the query understanding model."))[:240],
                "method": "llm",
            }
        except Exception:
            logger.exception("LLM query classification failed; using deterministic rules")
            return {**rule_result, "method": "rules_fallback", "fallback_reason": "Classifier unavailable; deterministic rules were used."}
