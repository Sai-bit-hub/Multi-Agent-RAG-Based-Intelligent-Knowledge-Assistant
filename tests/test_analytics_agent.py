"""Unit tests for Query Analytics and Knowledge Gap Detection Module (M4.1)."""
import unittest

from app.analytics_agent import QueryAnalyticsModule, extract_theme_tokens


class QueryAnalyticsModuleTests(unittest.TestCase):
    def setUp(self):
        self.analytics = QueryAnalyticsModule(db_path=":memory:")

    def _make_result(
        self,
        req_id: str,
        status: str,
        query_type: str,
        domain: str,
        conf_label: str,
        conf_score: float,
        sources: list[dict] | None = None,
        needs_clarification: bool = False,
        resolved_query: str = "",
    ) -> dict:
        return {
            "request_id": req_id,
            "session_id": "sess-analytics",
            "status": status,
            "resolved_query": resolved_query,
            "query_analysis": {"query_type": query_type},
            "clarification": {"is_required": needs_clarification, "clarification_type": "ambiguous" if needs_clarification else None},
            "memory": {"active_domain": domain},
            "retrieval": {"candidate_count": 2, "filtered_count": 0 if sources else 2},
            "answer": "Sample answer",
            "answer_status": "insufficient_evidence" if not sources and not needs_clarification else status,
            "confidence": {"label": conf_label, "score": conf_score},
            "sources": sources or [],
            "total_duration_ms": 12.5,
        }

    def test_records_events_and_computes_summary_and_groups(self):
        self.analytics.record_event(
            "What is the minimum attendance?",
            self._make_result(
                "r1", "answered_local", "factual", "education", "high", 0.86,
                sources=[{"document_id": "d1", "filename": "education_policy.txt", "domain": "education", "relevance_score": 0.88}],
                resolved_query="What is the minimum attendance?",
            ),
            timestamp=1700000000.0,
        )
        self.analytics.record_event(
            "What is the policy?",
            self._make_result(
                "r2", "needs_clarification", "ambiguous", "unspecified", "none", 0.0,
                sources=[], needs_clarification=True, resolved_query="What is the policy?",
            ),
            timestamp=1700000100.0,
        )
        self.analytics.record_event(
            "What is the dental insurance coverage limit?",
            self._make_result(
                "r3", "no_relevant_results", "factual", "healthcare", "none", 0.0,
                sources=[], resolved_query="What is the dental insurance coverage limit?",
            ),
            timestamp=1700090000.0,
        )

        dash = self.analytics.get_dashboard(group_by="domain")
        summary = dash["summary"]
        self.assertEqual(summary["total_queries"], 3)
        self.assertEqual(summary["answered_count"], 1)
        self.assertEqual(summary["clarification_count"], 1)
        self.assertEqual(summary["unanswered_count"], 1)
        self.assertAlmostEqual(summary["clarification_rate"], round(1 / 3, 4))
        self.assertEqual(len(dash["grouped_breakdown"]), 3)
        self.assertEqual(len(dash["confidence_trends"]), 2)
        self.assertEqual(dash["top_documents"][0]["filename"], "education_policy.txt")

    def test_detects_and_clusters_recurring_knowledge_gaps(self):
        # Two semantically similar unanswered queries in healthcare
        self.analytics.record_event(
            "What is the dental coverage limit for orthodontics?",
            self._make_result(
                "g1", "no_relevant_results", "factual", "healthcare", "none", 0.0,
                resolved_query="What is the dental coverage limit for orthodontics?",
            ),
        )
        self.analytics.record_event(
            "What is the dental insurance limit for braces?",
            self._make_result(
                "g2", "no_results", "factual", "healthcare", "none", 0.0,
                resolved_query="What is the dental insurance limit for braces?",
            ),
        )
        # Single low-confidence query in business
        self.analytics.record_event(
            "What is the travel meal allowance?",
            self._make_result(
                "g3", "answered_local", "factual", "business", "low", 0.11,
                sources=[{"document_id": "d2", "filename": "employee_handbook.txt", "domain": "business", "relevance_score": 0.11}],
                resolved_query="What is the travel meal allowance?",
            ),
        )

        gaps = self.analytics.detect_knowledge_gaps()
        self.assertEqual(len(gaps), 2)
        top_gap = gaps[0]
        self.assertEqual(top_gap["domain"], "healthcare")
        self.assertEqual(top_gap["occurrence_count"], 2)
        self.assertEqual(top_gap["unanswered_count"], 2)
        self.assertEqual(top_gap["severity"], "high")
        self.assertIn("dental", top_gap["theme"])

    def test_filtering_by_domain_status_confidence_and_date(self):
        self.analytics.record_event(
            "Attendance requirement?",
            self._make_result("f1", "answered_local", "factual", "education", "high", 0.9,
                              sources=[{"filename": "education_policy.txt", "relevance_score": 0.9}],
                              resolved_query="Attendance requirement?"),
            timestamp=1700000000.0,  # 2023-11-14
        )
        self.analytics.record_event(
            "Dental limit?",
            self._make_result("f2", "no_results", "factual", "healthcare", "none", 0.0,
                              resolved_query="Dental limit?"),
            timestamp=1700500000.0,  # 2023-11-20
        )

        edu_only = self.analytics.query_events(domain="education", status="answered")
        self.assertEqual(len(edu_only), 1)
        self.assertEqual(edu_only[0]["event_id"], "f1")

        unanswered = self.analytics.query_events(status="unanswered", start_date="2023-11-18")
        self.assertEqual(len(unanswered), 1)
        self.assertEqual(unanswered[0]["event_id"], "f2")

    def test_clear_removes_events(self):
        self.analytics.record_event(
            "How to apply?",
            self._make_result("c1", "needs_clarification", "ambiguous", "unspecified", "none", 0.0,
                              needs_clarification=True, resolved_query="How to apply?"),
        )
        self.assertEqual(len(self.analytics.query_events()), 1)
        self.analytics.clear()
        self.assertEqual(len(self.analytics.query_events()), 0)

    def test_theme_token_normalization(self):
        tokens = extract_theme_tokens("What are the prescription refills rules?")
        self.assertIn("prescription", tokens)
        self.assertIn("refill", tokens)


if __name__ == "__main__":
    unittest.main()
