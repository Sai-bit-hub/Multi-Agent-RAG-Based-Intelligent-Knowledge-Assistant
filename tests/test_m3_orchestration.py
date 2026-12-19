"""Integration and End-to-End Orchestration tests for Milestone 3."""
import unittest
from fastapi import HTTPException

from app.main import app, create_session, delete_session, get_session, health, query, root
from app.orchestrator import QueryOrchestrator
from app.schemas import QueryRequest


class Milestone3OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.orchestrator = QueryOrchestrator()

    def test_clarification_cycle_and_query_refinement(self):
        # 1. Ambiguous query without domain
        result1 = self.orchestrator.resolve("What is the policy?")
        self.assertEqual(result1["status"], "needs_clarification")
        self.assertTrue(result1["clarification"]["is_required"])
        self.assertIsNotNone(result1["clarification"]["follow_up_question"])
        self.assertGreater(len(result1["clarification"]["suggested_options"]), 0)

        session_id = result1["session_id"]

        # 2. User responds with selected option in the same session
        result2 = self.orchestrator.resolve(
            question="Student attendance requirements (Education)",
            session_id=session_id,
            clarification_response="Student attendance requirements (Education)",
        )
        self.assertEqual(result2["resolved_query"], "What is the policy for Student attendance requirements?")
        self.assertIn(result2["status"], ["answered", "answered_local", "no_relevant_results", "insufficient_evidence", "no_results"])

    def test_multi_part_query_same_domain_resolves_together(self):
        class FakeRetrieval:
            def __init__(self):
                self.queries = []

            def retrieve(self, q, analysis, top_k=5, domain=None, threshold=0.08):
                self.queries.append(q)
                if "attendance" in q.lower():
                    return {
                        "status": "retrieved",
                        "sources": [{
                            "document_id": "d1",
                            "filename": "education_policy.txt",
                            "domain": "education",
                            "chunk_id": "c1",
                            "chunk_index": 0,
                            "text": "Students must maintain 75% attendance.",
                            "relevance_score": 0.9,
                        }],
                        "candidate_count": 1,
                        "filtered_count": 0,
                        "threshold": 0.08,
                    }
                return {
                    "status": "retrieved",
                    "sources": [{
                        "document_id": "d1",
                        "filename": "education_policy.txt",
                        "domain": "education",
                        "chunk_id": "c2",
                        "chunk_index": 1,
                        "text": "Medical exceptions require approval from the academic office.",
                        "relevance_score": 0.85,
                    }],
                    "candidate_count": 1,
                    "filtered_count": 0,
                    "threshold": 0.08,
                }

        fake_ret = FakeRetrieval()
        orch = QueryOrchestrator(retrieval_agent=fake_ret)
        res = orch.resolve("What is the attendance requirement and what are the medical exceptions?", domain="education")
        self.assertEqual(len(fake_ret.queries), 2)
        self.assertEqual(len(res["sources"]), 2)
        self.assertEqual(res["transparency"]["sources_count"], 2)
        self.assertIn("[education_policy.txt, passage 1]", res["transparency"]["citation_map"])

    def test_multi_turn_follow_up_with_conversation_memory(self):
        session_id = "test-multi-turn-sess"

        # Turn 1: Ask about attendance requirement
        res1 = self.orchestrator.resolve(
            question="What is the minimum attendance requirement?",
            domain="education",
            session_id=session_id,
        )
        self.assertIn("attendance", res1["resolved_query"].lower())

        # Turn 2: Follow-up referencing medical exceptions without repeating attendance
        res2 = self.orchestrator.resolve(
            question="What about medical exceptions?",
            session_id=session_id,
        )
        self.assertTrue(res2["memory"]["is_follow_up"])
        self.assertTrue(res2["memory"]["context_used"])
        self.assertIn("attendance", res2["resolved_query"].lower())

    def test_response_transparency_structure(self):
        res = self.orchestrator.resolve(
            question="What is the minimum attendance requirement?",
            domain="education",
        )
        self.assertIn("confidence", res)
        self.assertIn("label", res["confidence"])
        self.assertIn("score", res["confidence"])
        self.assertIn("stages", res)
        self.assertIn("retrieval", res)
        self.assertIn("transparency", res)
        self.assertIn("used_documents", res["transparency"])
        self.assertIn("citation_map", res["transparency"])

        for source in res.get("sources", []):
            self.assertIn("citation_tag", source)
            self.assertIn("relevance_score", source)
            self.assertIn("chunk_id", source)
            self.assertIn("document_id", source)


class Milestone3APITests(unittest.TestCase):
    def test_session_lifecycle_and_frontend_contract(self):
        # Health & frontend check
        h = health()
        self.assertEqual(h["status"], "ok")
        self.assertIn(h["milestone"], {"3.0", "4.0"})

        ui_response = root()
        html = ui_response.path.read_text(encoding="utf-8")
        self.assertIn("SpeechRecognition", html)
        self.assertIn("speechSynthesis", html)
        self.assertIn("Response Transparency", html)
        self.assertIn("New conversation", html)

        # Create session
        created = create_session()
        self.assertIn("session_id", created)
        session_id = created["session_id"]

        # Get session
        session_data = get_session(session_id)
        self.assertEqual(session_data["turns_count"], 0)

        # Query using session
        q_data = query(QueryRequest(
            question="What is the minimum attendance requirement?",
            session_id=session_id,
            domain="education",
        ))
        self.assertEqual(q_data["session_id"], session_id)
        self.assertIn("transparency", q_data)

        # Check session turns updated
        updated = get_session(session_id)
        self.assertEqual(updated["turns_count"], 1)

        # Delete session
        deleted = delete_session(session_id)
        self.assertEqual(deleted["status"], "cleared")

        # Verify 404 after deletion
        with self.assertRaises(HTTPException) as ctx:
            get_session(session_id)
        self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
