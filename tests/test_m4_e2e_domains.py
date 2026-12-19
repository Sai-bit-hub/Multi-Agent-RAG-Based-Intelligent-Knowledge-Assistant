"""End-to-End 3-Domain Integration Tests for Milestone 4 (M4.1, M4.2, M4.3)."""
import tempfile
import unittest
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

import app.vector_store as vs
from app.analytics_agent import QueryAnalyticsModule
from app.clarification_agent import ClarificationAgent
from app.ingestion import prepare_document
from app.main import get_analytics, get_analytics_events, get_analytics_gaps, health, reset_analytics, root
from app.memory_agent import ConversationMemoryAgent
from app.orchestrator import QueryOrchestrator
from app.query_understanding import QueryUnderstandingAgent
from app.response_agent import ResponseGenerationAgent
from app.retrieval_agent import RetrievalAgent

SAMPLE_ROOT = Path(__file__).resolve().parents[1] / "sample_data"


class Milestone4ThreeDomainE2ETests(unittest.TestCase):
    def setUp(self):
        self._orig_client = vs._client
        self._orig_collection = vs._collection

        client = chromadb.EphemeralClient(
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        vs._client = client
        col_name = f"test_m4_{self._testMethodName}"
        try:
            client.delete_collection(col_name)
        except Exception:
            pass
        vs._collection = client.get_or_create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine", "embedding_backend": "local_hash"},
        )

        # Ingest all three domains: education, business, healthcare
        for domain in ("education", "business", "healthcare"):
            for path in sorted((SAMPLE_ROOT / domain).glob("*.txt")):
                _, records = prepare_document(path.name, path.read_bytes(), domain)
                vs.index_records(records)

        self.analytics = QueryAnalyticsModule(db_path=":memory:")
        self.orchestrator = QueryOrchestrator(
            query_agent=QueryUnderstandingAgent(use_llm=False),
            retrieval_agent=RetrievalAgent(hybrid_rerank=True),
            response_agent=ResponseGenerationAgent(use_llm=False),
            clarification_agent=ClarificationAgent(use_llm=False),
            memory_agent=ConversationMemoryAgent(),
            analytics_agent=self.analytics,
        )

    def tearDown(self):
        vs._client = self._orig_client
        vs._collection = self._orig_collection

    def test_three_domain_factual_procedural_and_comparative_resolution(self):
        cases = [
            ("What is the minimum attendance requirement?", "education", "factual", "education_policy.txt", "75"),
            ("How do I request an academic extension?", "education", "procedural", "education_policy.txt", "instructor"),
            ("Compare the attendance requirement with the academic extension process.", "education", "comparative", "education_policy.txt", "attendance"),
            ("How many days of annual leave do employees receive?", "business", "factual", "employee_handbook.txt", "18"),
            ("What steps should I follow to request annual leave?", "business", "procedural", "employee_handbook.txt", "hr portal"),
            ("Compare annual leave with the purchase request approval process.", "business", "comparative", "employee_handbook.txt", "purchase"),
            ("How far in advance must clinic appointments be canceled?", "healthcare", "factual", "clinic_patient_guide.txt", "24 hours"),
            ("How do patients submit a prescription refill request?", "healthcare", "procedural", "clinic_patient_guide.txt", "patient portal"),
            ("Compare telehealth consultations with emergency triage rules.", "healthcare", "comparative", "clinic_patient_guide.txt", "911"),
        ]

        for question, domain, expected_type, expected_file, expected_kw in cases:
            res = self.orchestrator.resolve(question, domain=domain)
            self.assertEqual(res["query_analysis"]["query_type"], expected_type, msg=question)
            self.assertEqual(res["status"], "answered_local", msg=question)
            self.assertIn(expected_kw, res["answer"].lower(), msg=question)
            self.assertIn(expected_file, res["answer"], msg=question)
            self.assertGreater(len(res["sources"]), 0, msg=question)
            self.assertEqual(res["sources"][0]["filename"], expected_file)
            # Transparency consistency check
            self.assertIn(res["sources"][0]["citation_tag"], res["transparency"]["citation_map"])
            self.assertEqual(res["transparency"]["used_documents"][0]["filename"], expected_file)

    def test_multi_turn_memory_and_three_domain_context_switching(self):
        sid = "m4-switching-sess"

        # 1. Education + follow-up
        r1 = self.orchestrator.resolve("What is the minimum attendance requirement?", domain="education", session_id=sid)
        self.assertEqual(r1["memory"]["active_domain"], "education")
        r2 = self.orchestrator.resolve("What about medical exceptions?", session_id=sid)
        self.assertTrue(r2["memory"]["context_used"])
        self.assertIn("attendance", r2["resolved_query"].lower())
        self.assertIn("medical exceptions", r2["answer"].lower())

        # 2. Switch to Business
        r3 = self.orchestrator.resolve("How many days of annual leave do employees receive?", session_id=sid)
        self.assertEqual(r3["memory"]["active_domain"], "business")
        self.assertNotIn("attendance", r3["resolved_query"].lower())
        self.assertIn("18", r3["answer"])

        # 3. Switch to Healthcare + follow-up
        r4 = self.orchestrator.resolve("How do patients submit a prescription refill request?", session_id=sid)
        self.assertEqual(r4["memory"]["active_domain"], "healthcare")
        self.assertIn("patient portal", r4["answer"].lower())

        r5 = self.orchestrator.resolve("How long does it take?", session_id=sid)
        self.assertTrue(r5["memory"]["context_used"])
        self.assertIn("prescription refill", r5["resolved_query"].lower())
        self.assertIn("48", r5["answer"])

    def test_clarification_and_analytics_gap_detection_end_to_end(self):
        # Ambiguous query triggers clarification
        clar = self.orchestrator.resolve("What is the policy?", session_id="gap-sess")
        self.assertEqual(clar["status"], "needs_clarification")
        self.assertTrue(clar["clarification"]["is_required"])

        # Repeated out-of-scope healthcare queries trigger knowledge gap detection
        g1 = self.orchestrator.resolve("What is the dental insurance coverage limit for orthodontics?", domain="healthcare", session_id="gap-sess")
        g2 = self.orchestrator.resolve("What is the dental coverage limit for braces?", domain="healthcare", session_id="gap-sess")
        self.assertFalse(g1["sources"])
        self.assertFalse(g2["sources"])

        dash = self.analytics.get_dashboard()
        self.assertEqual(dash["summary"]["total_queries"], 3)
        self.assertEqual(dash["summary"]["clarification_count"], 1)
        self.assertEqual(dash["summary"]["unanswered_count"], 2)
        self.assertGreaterEqual(len(dash["knowledge_gaps"]), 1)
        self.assertEqual(dash["knowledge_gaps"][0]["domain"], "healthcare")
        self.assertEqual(dash["knowledge_gaps"][0]["occurrence_count"], 2)

    def test_analytics_api_endpoints_and_ui_contract(self):
        reset_analytics()
        dash = get_analytics(group_by="domain")
        self.assertEqual(dash["summary"]["total_queries"], 0)
        self.assertEqual(get_analytics_gaps(min_occurrences=1)["count"], 0)
        self.assertEqual(get_analytics_events(limit=100)["count"], 0)

        h = health()
        self.assertEqual(h["milestone"], "4.0")

        html = root().path.read_text(encoding="utf-8")
        self.assertIn("Query Analytics & Knowledge Gap Detection", html)
        self.assertIn("splitSpeechChunks", html)
        self.assertIn("Response Transparency", html)


if __name__ == "__main__":
    unittest.main()
