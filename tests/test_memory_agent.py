"""Unit tests for Conversation Memory Agent (M3.2)."""
import unittest

from app.memory_agent import ConversationMemoryAgent, ConversationTurn


class ConversationMemoryAgentTests(unittest.TestCase):
    def setUp(self):
        self.memory = ConversationMemoryAgent(max_turns_per_session=5, max_context_chars=800)

    def test_creates_and_retrieves_session(self):
        session = self.memory.get_or_create_session("sess-1")
        self.assertEqual(session.session_id, "sess-1")
        self.assertEqual(len(session.turns), 0)

        # Retrieve existing
        session2 = self.memory.get_or_create_session("sess-1")
        self.assertIs(session, session2)

    def test_records_turn_and_tracks_entities_and_topics(self):
        turn = self.memory.record_turn(
            session_id="sess-1",
            user_query="What is the attendance requirement?",
            resolved_query="What is the attendance requirement?",
            query_type="factual",
            domain="education",
            answer="Students must maintain at least 75 percent attendance.",
            answer_status="answered",
            confidence={"label": "high", "score": 0.85},
            sources=[{"filename": "education_policy.txt", "chunk_id": "c1"}],
        )
        self.assertEqual(turn.user_query, "What is the attendance requirement?")
        self.assertIn("attendance requirement", turn.entities)

        session = self.memory.get_or_create_session("sess-1")
        self.assertEqual(len(session.turns), 1)
        self.assertEqual(session.active_domain, "education")
        self.assertEqual(session.active_topic, "attendance requirement")
        self.assertIn("education_policy.txt", session.active_documents)

    def test_resolves_pronoun_follow_up(self):
        # Turn 1
        self.memory.record_turn(
            session_id="sess-1",
            user_query="What is the minimum attendance requirement?",
            resolved_query="What is the minimum attendance requirement?",
            query_type="factual",
            domain="education",
            answer="Students must maintain at least 75 percent attendance.",
            answer_status="answered",
            confidence={"label": "high", "score": 0.85},
            sources=[{"filename": "education_policy.txt", "chunk_id": "c1"}],
        )

        # Turn 2: Follow-up using pronoun "it"
        resolution = self.memory.resolve_context(
            question="Who approves medical exceptions for it?",
            session_id="sess-1",
        )
        self.assertTrue(resolution["is_follow_up"])
        self.assertTrue(resolution["context_used"])
        self.assertIn("attendance requirement", resolution["resolved_query"])

    def test_resolves_elliptical_follow_up(self):
        # Turn 1
        self.memory.record_turn(
            session_id="sess-1",
            user_query="What is the attendance requirement?",
            resolved_query="What is the attendance requirement?",
            query_type="factual",
            domain="education",
            answer="Students must maintain 75% attendance.",
            answer_status="answered",
            confidence={"label": "high", "score": 0.85},
            sources=[{"filename": "education_policy.txt", "chunk_id": "c1"}],
        )

        # Turn 2: Ellipsis "What about medical exceptions?"
        resolution = self.memory.resolve_context(
            question="What about medical exceptions?",
            session_id="sess-1",
        )
        self.assertTrue(resolution["is_follow_up"])
        self.assertTrue(resolution["context_used"])
        self.assertIn("attendance requirement", resolution["resolved_query"])

    def test_handles_domain_switching(self):
        # Turn 1: Education domain
        self.memory.record_turn(
            session_id="sess-1",
            user_query="What is the attendance requirement?",
            resolved_query="What is the attendance requirement?",
            query_type="factual",
            domain="education",
            answer="75% attendance required.",
            answer_status="answered",
            confidence={"label": "high", "score": 0.85},
            sources=[{"filename": "education_policy.txt", "chunk_id": "c1"}],
        )

        # Turn 2: User switches domain to Business (annual leave)
        resolution = self.memory.resolve_context(
            question="How many days of annual leave do employees receive?",
            session_id="sess-1",
            domain="business",
        )
        # Should detect business domain cleanly and not corrupt query with attendance
        self.assertEqual(resolution["active_domain"], "business")
        self.assertNotIn("attendance", resolution["resolved_query"].lower())

    def test_insufficient_context_when_no_history(self):
        # User immediately asks an orphan follow-up in an empty session
        resolution = self.memory.resolve_context(
            question="What about it?",
            session_id="fresh-sess",
        )
        self.assertTrue(resolution["context_insufficient"])
        self.assertIn("no previous conversation history", resolution["insufficient_reason"])

    def test_anti_bloat_sliding_window_and_character_limit(self):
        session_id = "long-sess"
        for i in range(10):
            self.memory.record_turn(
                session_id=session_id,
                user_query=f"Question {i} about leave?",
                resolved_query=f"Question {i} about leave?",
                query_type="factual",
                domain="business",
                answer=f"This is answer number {i} containing detailed policy information.",
                answer_status="answered",
                confidence={"label": "high", "score": 0.9},
                sources=[{"filename": "employee_handbook.txt", "chunk_id": f"c{i}"}],
            )

        session = self.memory.sessions[session_id]
        # Max turns constraint (configured as 5 in setUp)
        self.assertEqual(len(session.turns), 5)

        # Pruned context summary should be bounded by max_context_chars
        resolution = self.memory.resolve_context("How many days?", session_id=session_id)
        self.assertLessEqual(len(resolution["context_summary"]), 800)

    def test_clear_session(self):
        self.memory.get_or_create_session("sess-to-clear")
        self.assertIn("sess-to-clear", self.memory.sessions)
        cleared = self.memory.clear_session("sess-to-clear")
        self.assertTrue(cleared)
        self.assertNotIn("sess-to-clear", self.memory.sessions)


if __name__ == "__main__":
    unittest.main()
