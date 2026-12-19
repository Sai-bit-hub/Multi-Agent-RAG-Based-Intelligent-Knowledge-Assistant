"""Grounded answer generation and application-level confidence estimation."""
from __future__ import annotations

import re
from openai import OpenAI

from app.config import CHAT_MODEL, OPENAI_API_KEY, GENERATION_BACKEND, MIN_RELEVANCE_SCORE

QUERY_INSTRUCTIONS = {
    "factual": "Answer directly and concisely. State only facts supported by the passages.",
    "procedural": "Give the supported actions as a clear numbered sequence. Do not add steps absent from the passages.",
    "comparative": "Compare both sides clearly using only dimensions supported by the passages. Explicitly state if evidence for one side is missing.",
}

GROUNDED_SYSTEM_PROMPT = """You are a careful, evidence-grounded knowledge-base assistant.
Use only the supplied passages as evidence. Do not use outside knowledge or invent details.
If conversation context is provided, use it solely to understand continuity; never treat conversation history as knowledge-base evidence.
Cite every material claim inline using the exact format [filename, passage N].
If the retrieved passages do not contain enough information to answer, clearly state that the knowledge base lacks sufficient supporting evidence."""


def confidence_indicator(sources: list[dict]) -> dict:
    if not sources:
        return {"label": "none", "score": 0.0, "explanation": "No passages met the relevance threshold."}
    scores = [float(source.get("relevance_score", 0)) for source in sources]
    score = round((max(scores) * 0.65) + ((sum(scores) / len(scores)) * 0.35), 3)
    medium_cutoff = max(0.45 if MIN_RELEVANCE_SCORE >= 0.2 else 0.16, MIN_RELEVANCE_SCORE * 1.5)
    high_cutoff = max(0.72 if MIN_RELEVANCE_SCORE >= 0.2 else 0.32, MIN_RELEVANCE_SCORE * 2.4)
    if score >= high_cutoff:
        label = "high"
    elif score >= medium_cutoff:
        label = "medium"
    else:
        label = "low"
    return {
        "label": label,
        "score": score,
        "explanation": "Estimated from the relevance of the retrieved passages; this is not a calibrated probability.",
    }


class ResponseGenerationAgent:
    def __init__(self, use_llm: bool | None = None):
        self.use_llm = (GENERATION_BACKEND == "openai" and bool(OPENAI_API_KEY)) if use_llm is None else use_llm

    @staticmethod
    def _extractive_answer(question: str, query_type: str, sources: list[dict]) -> str:
        stop = {"the", "and", "for", "with", "what", "when", "where", "which", "who", "how", "does", "do", "are", "is", "to", "of", "in", "a", "an", "i", "it"}
        query_terms = {word for word in re.findall(r"[a-z0-9]+", question.lower()) if word not in stop}
        selected = []
        seen = set()
        max_total = 5 if query_type in {"procedural", "comparative"} else 4
        per_source_cap = 2 if len(sources) > 1 and query_type == "comparative" else max_total

        for source in sources:
            sentences = re.split(r"(?<=[.!?])\s+|\n+", source["text"].strip())
            scored = []
            for sentence in sentences:
                sentence = sentence.strip(" \t•-")
                if not sentence or len(sentence) < 8:
                    continue
                terms = set(re.findall(r"[a-z0-9]+", sentence.lower()))
                overlap = len(query_terms & terms)
                scored.append((overlap, sentence))
            scored.sort(key=lambda item: item[0], reverse=True)
            added_from_source = 0
            for overlap, sentence in scored:
                key = sentence.casefold()
                if key in seen:
                    continue
                if overlap == 0 and selected:
                    continue
                seen.add(key)
                citation = f"[{source['filename']}, passage {int(source['chunk_index']) + 1}]"
                selected.append((overlap, source.get("relevance_score", 0), sentence, citation, source["filename"]))
                added_from_source += 1
                if added_from_source >= per_source_cap or len(selected) >= max_total:
                    break
            if len(selected) >= max_total:
                break

        if not selected:
            source = sources[0]
            excerpt = re.split(r"(?<=[.!?])\s+|\n+", source["text"].strip())[0]
            selected.append((0, source.get("relevance_score", 0), excerpt, f"[{source['filename']}, passage {int(source['chunk_index']) + 1}]", source["filename"]))

        selected.sort(key=lambda item: (item[0], item[1]), reverse=True)
        if query_type == "procedural":
            return "\n".join(f"{i}. {sentence} {citation}" for i, (_, _, sentence, citation, _) in enumerate(selected, start=1))
        if query_type == "comparative":
            return "\n".join(f"{filename}: {sentence} {citation}" for _, _, sentence, citation, filename in selected)
        return " ".join(f"{sentence} {citation}" for _, _, sentence, citation, _ in selected[:3])

    def generate(self, question: str, query_type: str, sources: list[dict], conversation_context: str | None = None) -> dict:
        confidence = confidence_indicator(sources)
        if not sources:
            return {
                "answer": "I could not find sufficiently relevant information in the indexed knowledge base.",
                "status": "insufficient_evidence",
                "confidence": confidence,
            }
        if not self.use_llm:
            answer = self._extractive_answer(question, query_type, sources)
            return {
                "answer": answer,
                "status": "answered_local",
                "confidence": confidence,
                "generation_backend": "extractive",
            }
        context = []
        for source in sources:
            label = f"{source['filename']}, passage {int(source['chunk_index']) + 1}"
            context.append(f"[{label}]\n{source['text']}")
        instruction = QUERY_INSTRUCTIONS.get(query_type, QUERY_INSTRUCTIONS["factual"])
        memory_block = ""
        if conversation_context:
            memory_block = f"\n\nConversation context (use ONLY for continuity, never as factual evidence):\n{conversation_context}"
        prompt = f"Query type: {query_type}. {instruction}{memory_block}\n\nQuestion: {question}\n\nRetrieved passages:\n" + "\n\n---\n\n".join(context)
        response = OpenAI(api_key=OPENAI_API_KEY).chat.completions.create(
            model=CHAT_MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            raise RuntimeError("The response model returned an empty answer.")
        return {"answer": answer, "status": "answered", "confidence": confidence}
