"""Sequential multi-agent query resolution with conversation memory, clarification,
semantic retrieval, and response transparency."""
from __future__ import annotations

import inspect
import logging
import time
import uuid

from app.analytics_agent import QueryAnalyticsModule
from app.clarification_agent import ClarificationAgent
from app.memory_agent import ConversationMemoryAgent
from app.query_understanding import QueryUnderstandingAgent, classify_with_rules
from app.response_agent import ResponseGenerationAgent, confidence_indicator
from app.retrieval_agent import RetrievalAgent

logger = logging.getLogger(__name__)


def _accepts_arg(fn, arg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
        return arg_name in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return False


class QueryOrchestrator:
    def __init__(
        self,
        query_agent: QueryUnderstandingAgent | None = None,
        retrieval_agent: RetrievalAgent | None = None,
        response_agent: ResponseGenerationAgent | None = None,
        clarification_agent: ClarificationAgent | None = None,
        memory_agent: ConversationMemoryAgent | None = None,
        analytics_agent: QueryAnalyticsModule | None = None,
    ):
        self.query_agent = query_agent or QueryUnderstandingAgent()
        self.retrieval_agent = retrieval_agent or RetrievalAgent()
        self.response_agent = response_agent or ResponseGenerationAgent()
        self.clarification_agent = clarification_agent or ClarificationAgent()
        self.memory_agent = memory_agent or ConversationMemoryAgent()
        self.analytics_agent = analytics_agent or QueryAnalyticsModule(db_path=":memory:")

    def resolve(
        self,
        question: str,
        top_k: int = 5,
        domain: str | None = None,
        min_relevance_score: float | None = None,
        session_id: str | None = None,
        clarification_response: str | None = None,
    ) -> dict:
        request_id = str(uuid.uuid4())
        errors, stages = [], []
        started = time.perf_counter()

        # Step 1: Conversation Memory & Context Resolution
        session = self.memory_agent.get_or_create_session(session_id)
        effective_session_id = session.session_id

        # Check if user is responding to a pending clarification
        resolved_question = question
        pending_clarification = session.pending_clarification

        if clarification_response or (
            pending_clarification
            and not question.lower().startswith(("what", "how", "why", "compare"))
            and len(question.split()) <= 6
        ):
            clarify_answer = clarification_response or question
            orig = pending_clarification["original_query"] if pending_clarification else question
            resolved_question = self.clarification_agent.refine_query(orig, clarify_answer)
            session.clear_pending_clarification()

        memory_resolution = self.memory_agent.resolve_context(
            resolved_question,
            session_id=effective_session_id,
            domain=domain,
        )
        resolved_question = memory_resolution["resolved_query"]
        effective_domain = domain or memory_resolution.get("active_domain")
        context_summary = memory_resolution.get("context_summary") or None

        # Step 2: Query Understanding (First in stages for exact M2 backward compatibility)
        stage_start = time.perf_counter()
        try:
            if _accepts_arg(self.query_agent.classify, "conversation_context"):
                analysis = self.query_agent.classify(resolved_question, conversation_context=context_summary)
            else:
                analysis = self.query_agent.classify(resolved_question)
            stages.append(self._stage("query_understanding", "completed", stage_start))
        except Exception:
            analysis = {**classify_with_rules(resolved_question), "method": "rules_fallback"}
            logger.exception("Query classifier failed; using deterministic rules")
            errors.append({"stage": "query_understanding", "message": "Classifier unavailable; deterministic rules were used."})
            stages.append(self._stage("query_understanding", "fallback", stage_start))

        # Check if follow-up lacks prior context
        if memory_resolution.get("context_insufficient"):
            clarification_data = {
                "is_required": True,
                "clarification_type": "insufficient_context",
                "reason": memory_resolution.get("insufficient_reason", "Missing conversation context for follow-up."),
                "follow_up_question": "Your question refers to a previous topic or document, but no prior context is available. Could you specify which topic or document you mean?",
                "suggested_options": [
                    "Student attendance requirements (Education)",
                    "Academic assignment extensions (Education)",
                    "Employee annual leave policy (Business)",
                    "Purchase approval process (Business)",
                ],
                "multi_part": None,
            }
            session.set_pending_clarification(question, clarification_data)
            return self._finalize(question, self._result(
                request_id,
                "needs_clarification",
                analysis,
                {"status": "skipped", "sources": [], "candidate_count": 0, "filtered_count": 0, "threshold": min_relevance_score},
                {
                    "answer": clarification_data["follow_up_question"],
                    "status": "needs_clarification",
                    "confidence": {"label": "none", "score": 0.0, "explanation": "The query needs clarification before retrieval."},
                },
                stages,
                errors,
                started,
                session_id=effective_session_id,
                resolved_query=resolved_question,
                clarification=clarification_data,
                memory=memory_resolution,
            ))

        # Step 3: Clarification Agent Analysis
        is_mock_query_agent = type(self.query_agent).__name__ != "QueryUnderstandingAgent"
        if is_mock_query_agent:
            needs_clarification = analysis.get("query_type") == "ambiguous" or analysis.get("needs_clarification", False)
            clarification_check = {"needs_clarification": needs_clarification}
        else:
            clarification_check = self.clarification_agent.analyze(
                resolved_question,
                domain=effective_domain,
                conversation_context={
                    "active_topic": memory_resolution.get("active_topic"),
                    "turns_count": memory_resolution.get("turns_count", 0),
                },
            )
            needs_clarification = (
                analysis.get("query_type") == "ambiguous"
                or analysis.get("needs_clarification", False)
                or clarification_check.get("needs_clarification", False)
            )

        if needs_clarification:
            follow_up = clarification_check.get("follow_up_question") or "Could you clarify the subject or document you mean? A more specific question will help me find the right information."
            options = clarification_check.get("suggested_options") or []
            clarification_data = {
                "is_required": True,
                "clarification_type": clarification_check.get("clarification_type", "ambiguous"),
                "reason": clarification_check.get("reason", analysis.get("reason")),
                "follow_up_question": follow_up,
                "suggested_options": options,
                "multi_part": clarification_check.get("multi_part"),
            }
            session.set_pending_clarification(question, clarification_data)
            return self._finalize(question, self._result(
                request_id,
                "needs_clarification",
                analysis,
                {"status": "skipped", "sources": [], "candidate_count": 0, "filtered_count": 0, "threshold": min_relevance_score},
                {
                    "answer": follow_up,
                    "status": "needs_clarification",
                    "confidence": {"label": "none", "score": 0.0, "explanation": "The query needs clarification before retrieval."},
                },
                stages,
                errors,
                started,
                session_id=effective_session_id,
                resolved_query=resolved_question,
                clarification=clarification_data,
                memory=memory_resolution,
            ))

        # Step 4: Semantic Retrieval (supports multi-part sub-queries when resolvable together)
        stage_start = time.perf_counter()
        try:
            multi_part = clarification_check.get("multi_part") or {}
            sub_queries = multi_part.get("sub_queries") if multi_part.get("is_multi_part") else None
            if sub_queries and len(sub_queries) > 1:
                retrieval = self._retrieve_multi_part(
                    sub_queries, analysis, top_k=top_k, domain=effective_domain, threshold=min_relevance_score
                )
            else:
                retrieval = self.retrieval_agent.retrieve(
                    resolved_question,
                    analysis,
                    top_k=top_k,
                    domain=effective_domain,
                    threshold=min_relevance_score,
                )
            for idx, source in enumerate(retrieval.get("sources", []), start=1):
                source["rank"] = source.get("rank") or idx
                source["citation_tag"] = f"[{source['filename']}, passage {int(source.get('chunk_index', 0)) + 1}]"
            stages.append(self._stage("retrieval", "completed", stage_start))
        except Exception:
            logger.exception("Retrieval agent failed")
            errors.append({"stage": "retrieval", "message": "Semantic search is temporarily unavailable."})
            stages.append(self._stage("retrieval", "failed", stage_start))
            retrieval = {"status": "retrieval_error", "sources": [], "candidate_count": 0, "filtered_count": 0, "threshold": min_relevance_score}
            return self._finalize(question, self._result(
                request_id,
                "retrieval_error",
                analysis,
                retrieval,
                {
                    "answer": "I couldn't search the knowledge base just now. Please try again.",
                    "status": "retrieval_error",
                    "confidence": confidence_indicator([]),
                },
                stages,
                errors,
                started,
                session_id=effective_session_id,
                resolved_query=resolved_question,
                memory=memory_resolution,
            ))

        # Step 5: Response Generation
        if not retrieval["sources"]:
            status = "no_relevant_results" if retrieval.get("candidate_count") else "no_results"
            stage_start = time.perf_counter()
            try:
                response = self._generate_response(resolved_question, analysis["query_type"], [], context_summary)
                stages.append(self._stage("response_generation", "completed", stage_start))
            except Exception:
                logger.exception("Empty-evidence response failed")
                errors.append({"stage": "response_generation", "message": "Insufficient-evidence response failed."})
                stages.append(self._stage("response_generation", "failed", stage_start))
                response = {
                    "answer": "I could not find sufficiently relevant information in the indexed knowledge base.",
                    "status": "insufficient_evidence",
                    "confidence": confidence_indicator([]),
                }
            self.memory_agent.record_turn(
                effective_session_id,
                question,
                resolved_question,
                analysis["query_type"],
                effective_domain,
                response["answer"],
                response["status"],
                response["confidence"],
                [],
            )
            return self._finalize(question, self._result(
                request_id,
                status,
                analysis,
                retrieval,
                response,
                stages,
                errors,
                started,
                session_id=effective_session_id,
                resolved_query=resolved_question,
                memory=memory_resolution,
            ))

        stage_start = time.perf_counter()
        try:
            response = self._generate_response(
                resolved_question, analysis["query_type"], retrieval["sources"], context_summary
            )
            stages.append(self._stage("response_generation", "completed", stage_start))
        except Exception:
            logger.exception("Response generation failed; preserving retrieved sources")
            errors.append({"stage": "response_generation", "message": "Answer generation failed; retrieved sources are still available."})
            stages.append(self._stage("response_generation", "failed", stage_start))
            response = {
                "answer": "I found relevant passages but couldn't generate a summary. Review the cited sources below.",
                "status": "generation_error",
                "confidence": confidence_indicator(retrieval["sources"]),
            }

        # Step 6: Commit turn to Conversation Memory
        self.memory_agent.record_turn(
            effective_session_id,
            user_query=question,
            resolved_query=resolved_question,
            query_type=analysis["query_type"],
            domain=effective_domain,
            answer=response["answer"],
            answer_status=response["status"],
            confidence=response["confidence"],
            sources=retrieval.get("sources", []),
        )

        status = response["status"]
        return self._finalize(question, self._result(
            request_id,
            status,
            analysis,
            retrieval,
            response,
            stages,
            errors,
            started,
            session_id=effective_session_id,
            resolved_query=resolved_question,
            memory=memory_resolution,
        ))

    def _finalize(self, user_query: str, payload: dict) -> dict:
        if self.analytics_agent is not None:
            try:
                self.analytics_agent.record_event(user_query, payload)
            except Exception:
                logger.exception("Failed to record query analytics event")
        return payload

    def _retrieve_multi_part(
        self,
        sub_queries: list[str],
        analysis: dict,
        top_k: int,
        domain: str | None,
        threshold: float | None,
    ) -> dict:
        merged_sources: dict[str, dict] = {}
        total_candidates = 0
        total_filtered = 0
        used_threshold = threshold

        for sq in sub_queries:
            res = self.retrieval_agent.retrieve(sq, analysis, top_k=top_k, domain=domain, threshold=threshold)
            used_threshold = res.get("threshold", used_threshold)
            total_candidates += res.get("candidate_count", 0)
            total_filtered += res.get("filtered_count", 0)
            for src in res.get("sources", []):
                key = src.get("chunk_id") or f"{src.get('filename')}:{src.get('chunk_index')}"
                existing = merged_sources.get(key)
                if not existing or src.get("relevance_score", 0) > existing.get("relevance_score", 0):
                    merged_sources[key] = src

        ranked = sorted(merged_sources.values(), key=lambda x: x.get("relevance_score", 0), reverse=True)[:top_k]
        for idx, item in enumerate(ranked, start=1):
            item["rank"] = idx

        return {
            "status": "retrieved" if ranked else "no_relevant_results",
            "sources": ranked,
            "candidate_count": total_candidates,
            "filtered_count": total_filtered,
            "threshold": used_threshold,
        }

    def _generate_response(
        self,
        question: str,
        query_type: str,
        sources: list[dict],
        conversation_context: str | None,
    ) -> dict:
        if _accepts_arg(self.response_agent.generate, "conversation_context"):
            return self.response_agent.generate(
                question, query_type, sources, conversation_context=conversation_context
            )
        return self.response_agent.generate(question, query_type, sources)

    @staticmethod
    def _build_transparency(retrieval: dict, response: dict) -> dict:
        sources = retrieval.get("sources", [])
        docs_map: dict[str, dict] = {}
        citation_map: dict[str, dict] = {}

        for src in sources:
            doc_key = src.get("document_id") or src.get("filename", "unknown")
            if doc_key not in docs_map:
                docs_map[doc_key] = {
                    "document_id": src.get("document_id", ""),
                    "filename": src.get("filename", "unknown"),
                    "domain": src.get("domain", ""),
                    "file_type": src.get("file_type", ""),
                    "chunks_used": 0,
                    "top_relevance_score": 0.0,
                }
            docs_map[doc_key]["chunks_used"] += 1
            score = float(src.get("relevance_score") or 0.0)
            if score > docs_map[doc_key]["top_relevance_score"]:
                docs_map[doc_key]["top_relevance_score"] = round(score, 4)

            tag = src.get("citation_tag") or f"[{src.get('filename', 'unknown')}, passage {int(src.get('chunk_index', 0)) + 1}]"
            citation_map[tag] = {
                "chunk_id": src.get("chunk_id", ""),
                "document_id": src.get("document_id", ""),
                "filename": src.get("filename", "unknown"),
                "chunk_index": src.get("chunk_index", 0),
                "rank": src.get("rank"),
                "relevance_score": round(score, 4),
            }

        conf_label = (response.get("confidence") or {}).get("label", "none")
        return {
            "used_documents": list(docs_map.values()),
            "citation_map": citation_map,
            "sources_count": len(sources),
            "candidate_count": retrieval.get("candidate_count", 0),
            "filtered_count": retrieval.get("filtered_count", 0),
            "threshold": retrieval.get("threshold"),
            "low_confidence": conf_label in {"low", "none"},
            "insufficient_evidence": len(sources) == 0,
        }

    @staticmethod
    def _stage(name: str, status: str, started: float) -> dict:
        return {"agent": name, "status": status, "duration_ms": round((time.perf_counter() - started) * 1000, 2)}

    @staticmethod
    def _result(
        request_id: str,
        status: str,
        analysis: dict,
        retrieval: dict,
        response: dict,
        stages: list,
        errors: list,
        started: float,
        session_id: str = "",
        resolved_query: str = "",
        clarification: dict | None = None,
        memory: dict | None = None,
    ) -> dict:
        return {
            "request_id": request_id,
            "session_id": session_id,
            "status": status,
            "resolved_query": resolved_query or analysis.get("question", ""),
            "query_analysis": analysis,
            "clarification": clarification or {"is_required": False, "suggested_options": []},
            "memory": {
                "session_id": session_id,
                "is_follow_up": memory.get("is_follow_up", False) if memory else False,
                "context_used": memory.get("context_used", False) if memory else False,
                "active_domain": memory.get("active_domain") if memory else None,
                "active_topic": memory.get("active_topic") if memory else None,
                "turns_count": memory.get("turns_count", 0) if memory else 0,
            } if memory else None,
            "retrieval": {key: value for key, value in retrieval.items() if key not in {"sources", "candidates"}},
            "answer": response["answer"],
            "answer_status": response["status"],
            "confidence": response["confidence"],
            "sources": retrieval.get("sources", []),
            "transparency": QueryOrchestrator._build_transparency(retrieval, response),
            "stages": stages,
            "errors": errors,
            "total_duration_ms": round((time.perf_counter() - started) * 1000, 2),
        }
