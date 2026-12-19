"""Unit tests for Clarification Agent (M3.1)."""
import unittest
from unittest.mock import patch

from app.clarification_agent import ClarificationAgent


class ClarificationAgentTests(unittest.TestCase):
    def setUp(self):
        self.agent = ClarificationAgent(use_llm=False)

    def test_detects_ambiguous_and_vague_queries(self):
        vague_queries = [
            "What should I do about it?",
            "Tell me more",
            "Can you help me?",
            "What is the policy?",
            "How do I apply?",
            "Is it allowed?",
            "Rules?",
        ]
        for q in vague_queries:
            analysis = self.agent.analyze(q)
            self.assertTrue(
                analysis["needs_clarification"],
                f"Query '{q}' should have required clarification",
            )
            self.assertIsNotNone(analysis["follow_up_question"])
            self.assertGreater(len(analysis["suggested_options"]), 0)

    def test_clear_queries_do_not_require_clarification(self):
        clear_queries = [
            ("What is the minimum attendance requirement?", "education"),
            ("How many days of annual leave do employees receive?", "business"),
            ("How do I request an academic extension?", "education"),
            ("What steps should I follow to request annual leave?", "business"),
            ("Compare the attendance requirement with the extension process.", "education"),
        ]
        for q, domain in clear_queries:
            analysis = self.agent.analyze(q, domain=domain)
            self.assertFalse(
                analysis["needs_clarification"],
                f"Query '{q}' in domain '{domain}' should not need clarification",
            )
            self.assertIsNone(analysis["follow_up_question"])

    def test_generates_targeted_domain_options(self):
        # Without domain, shows cross-domain options
        general = self.agent.analyze("What is the policy?")
        self.assertTrue(any("Education" in opt for opt in general["suggested_options"]))
        self.assertTrue(any("Business" in opt for opt in general["suggested_options"]))

        # With domain=education, gives targeted education options
        edu = self.agent.analyze("What is the policy?", domain="education")
        self.assertTrue(all("attendance" in opt.lower() or "extension" in opt.lower() or "assessment" in opt.lower() for opt in edu["suggested_options"]))

        # With domain=business, gives targeted business options
        biz = self.agent.analyze("What is the policy?", domain="business")
        self.assertTrue(all("leave" in opt.lower() or "purchase" in opt.lower() or "probation" in opt.lower() for opt in biz["suggested_options"]))

    def test_detects_multi_part_queries(self):
        # Clear multi-part query in same domain
        res1 = self.agent.detect_multi_part("What is the attendance requirement and what are the medical exceptions?")
        self.assertTrue(res1["is_multi_part"])
        self.assertEqual(res1["count"], 2)

        # Cross-domain multi-part query
        res2 = self.agent.detect_multi_part("What is the attendance policy and how do I apply for annual leave?")
        self.assertTrue(res2["is_multi_part"])
        self.assertTrue(res2["cross_domain"])

        analysis = self.agent.analyze("What is the attendance policy and how do I apply for annual leave?")
        self.assertTrue(analysis["needs_clarification"])
        self.assertEqual(analysis["clarification_type"], "multi_part_ambiguity")

    def test_refines_query_with_user_response(self):
        # Generic policy inquiry refined with option selection
        refined1 = self.agent.refine_query("What is the policy?", "Student attendance requirements (Education)")
        self.assertEqual(refined1, "What is the policy for Student attendance requirements?")

        # Incomplete request refined with target
        refined2 = self.agent.refine_query("How do I apply?", "an academic extension")
        self.assertEqual(refined2, "How do I request an academic extension?")

        # Pronoun inquiry refined
        refined3 = self.agent.refine_query("Tell me more about it", "annual leave entitlement")
        self.assertEqual(refined3, "Explain annual leave entitlement?")

        # Full replacement
        refined4 = self.agent.refine_query("Help", "How do I request annual leave?")
        self.assertEqual(refined4, "How do I request annual leave?")

    def test_resolves_via_conversation_context(self):
        # Query normally ambiguous, but conversation context has active_topic
        analysis = self.agent.analyze(
            "What about it?",
            conversation_context={"active_topic": "attendance requirement", "turns_count": 1},
        )
        self.assertFalse(analysis["needs_clarification"])
        self.assertEqual(analysis["clarification_type"], "resolved_via_context")


if __name__ == "__main__":
    unittest.main()
