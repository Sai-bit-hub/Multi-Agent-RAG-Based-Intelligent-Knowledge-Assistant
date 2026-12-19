import json
import unittest
from pathlib import Path
from unittest.mock import patch

from app.orchestrator import QueryOrchestrator
from app.query_understanding import QueryUnderstandingAgent, classify_with_rules
from app.response_agent import ResponseGenerationAgent, confidence_indicator
from app.retrieval_agent import RetrievalAgent


class QueryUnderstandingTests(unittest.TestCase):
    def test_representative_two_domain_classification_accuracy(self):
        cases = json.loads(Path("evaluation/m2_queries.json").read_text(encoding="utf-8"))
        actual = [classify_with_rules(item["question"])["query_type"] for item in cases]
        expected = [item["expected_type"] for item in cases]
        self.assertEqual(actual, expected)
        self.assertEqual(classify_with_rules(cases[0]["question"])["route"], "semantic_retrieval")

    def test_classifier_reports_structured_output(self):
        result = QueryUnderstandingAgent(use_llm=False).classify("How do I request annual leave?")
        self.assertEqual(result["query_type"], "procedural")
        self.assertEqual(result["route"], "semantic_retrieval")
        self.assertGreaterEqual(result["confidence"], 0)
        self.assertFalse(result["needs_clarification"])

    @patch("app.query_understanding.OpenAI")
    def test_llm_classifier_parses_structured_json(self, mock_openai):
        mock_openai.return_value.chat.completions.create.return_value.choices = [
            type("Choice", (), {"message": type("Message", (), {"content": '{"query_type":"comparative","confidence":0.94,"route":"semantic_retrieval","needs_clarification":false,"reason":"Compares two policies."}'})()})()
        ]
        result = QueryUnderstandingAgent(use_llm=True).classify("Compare two policies")
        self.assertEqual(result["query_type"], "comparative")
        self.assertEqual(result["method"], "llm")
        self.assertEqual(result["confidence"], 0.94)


class RetrievalAgentTests(unittest.TestCase):
    @patch("app.retrieval_agent.search")
    @patch("app.retrieval_agent.collection_count", return_value=4)
    def test_ranks_and_filters_low_relevance_hits(self, _count, mock_search):
        mock_search.return_value = [
            {"chunk_id": "weak", "text": "weak", "metadata": {"filename": "weak.txt", "document_id": "w", "chunk_index": 0, "domain": "business"}, "distance": 0.72},
            {"chunk_id": "strong", "text": "supported text", "metadata": {"filename": "strong.txt", "document_id": "s", "chunk_index": 2, "domain": "education", "page_number": 4}, "distance": 0.1},
        ]
        result = RetrievalAgent(min_relevance_score=0.3).retrieve("question", {"query_type": "factual"}, top_k=5)
        self.assertEqual([source["chunk_id"] for source in result["sources"]], ["strong"])
        self.assertEqual(result["filtered_count"], 1)
        self.assertEqual(result["sources"][0]["page_number"], 4)
        self.assertAlmostEqual(result["sources"][0]["relevance_score"], 0.9)

    @patch("app.retrieval_agent.collection_count", return_value=0)
    def test_empty_index_does_not_embed_query(self, _count):
        with patch("app.retrieval_agent.search") as mock_search:
            result = RetrievalAgent().retrieve("question", {"query_type": "factual"})
        mock_search.assert_not_called()
        self.assertEqual(result["status"], "no_results")


class ResponseAgentTests(unittest.TestCase):
    def test_confidence_indicator_uses_relevance_scores(self):
        high = confidence_indicator([{"relevance_score": 0.9}, {"relevance_score": 0.8}])
        none = confidence_indicator([])
        self.assertEqual(high["label"], "high")
        self.assertEqual(none["label"], "none")

    def test_no_evidence_returns_insufficient_information(self):
        result = ResponseGenerationAgent(use_llm=False).generate("question", "factual", [])
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["confidence"]["label"], "none")

    def test_local_extractive_answer_is_cited_and_type_aware(self):
        source = {"filename": "handbook.txt", "chunk_index": 1, "text": "Employees request annual leave through the HR portal at least five working days in advance.", "relevance_score": 0.7}
        result = ResponseGenerationAgent(use_llm=False).generate("How do employees request annual leave?", "procedural", [source])
        self.assertEqual(result["status"], "answered_local")
        self.assertIn("1.", result["answer"])
        self.assertIn("[handbook.txt, passage 2]", result["answer"])

    @patch("app.response_agent.OpenAI")
    def test_generation_uses_grounding_context_and_query_type(self, mock_openai):
        mock_openai.return_value.chat.completions.create.return_value.choices = [
            type("Choice", (), {"message": type("Message", (), {"content": "Submit the request before the deadline [policy.txt, passage 1]."})()})()
        ]
        source = {"filename": "policy.txt", "chunk_index": 0, "text": "Submit before the deadline.", "relevance_score": 0.86}
        result = ResponseGenerationAgent(use_llm=True).generate("How do I apply?", "procedural", [source])
        call = mock_openai.return_value.chat.completions.create.call_args.kwargs
        self.assertIn("numbered sequence", call["messages"][1]["content"])
        self.assertIn("[policy.txt, passage 1]", call["messages"][1]["content"])
        self.assertIn("only the supplied passages", call["messages"][0]["content"])
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["confidence"]["label"], "high")


class OrchestrationTests(unittest.TestCase):
    def test_agents_run_sequentially_and_return_standard_contract(self):
        order = []

        class QueryAgent:
            def classify(self, question):
                order.append("understanding")
                return {"query_type": "comparative", "confidence": 0.9, "route": "semantic_retrieval", "needs_clarification": False}

        class Retrieval:
            def retrieve(self, question, analysis, top_k, domain, threshold):
                order.append("retrieval")
                self.analysis = analysis
                return {"status": "retrieved", "sources": [{"filename": "policy.txt", "chunk_index": 0, "text": "evidence", "relevance_score": 0.8, "distance": 0.2}], "candidate_count": 1, "filtered_count": 0, "threshold": 0.3}

        class Response:
            def generate(self, question, query_type, sources):
                order.append("generation")
                self.assertion = (query_type, sources[0]["filename"])
                return {"answer": "Grounded answer [policy.txt, passage 1].", "status": "answered", "confidence": confidence_indicator(sources)}

        retrieval, response = Retrieval(), Response()
        result = QueryOrchestrator(QueryAgent(), retrieval, response).resolve("Compare the policies")
        self.assertEqual(order, ["understanding", "retrieval", "generation"])
        self.assertEqual(retrieval.analysis["query_type"], "comparative")
        self.assertEqual(response.assertion, ("comparative", "policy.txt"))
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["sources"][0]["filename"], "policy.txt")
        self.assertEqual([stage["agent"] for stage in result["stages"]], ["query_understanding", "retrieval", "response_generation"])

    def test_ambiguous_query_routes_to_clarification(self):
        class Retrieval:
            def retrieve(self, *args, **kwargs):
                raise AssertionError("retrieval must not run for an ambiguous query")

        result = QueryOrchestrator(QueryUnderstandingAgent(use_llm=False), Retrieval()).resolve("What should I do about it?")
        self.assertEqual(result["status"], "needs_clarification")
        self.assertEqual(result["query_analysis"]["route"], "clarification")

    def test_end_to_end_routes_factual_procedural_comparative_queries_across_domains(self):
        cases = [
            ("What is the minimum attendance requirement?", "education", "factual"),
            ("How many days of annual leave do employees receive?", "business", "factual"),
            ("How do I request an academic extension?", "education", "procedural"),
            ("What steps should I follow to request annual leave?", "business", "procedural"),
            ("Compare the attendance requirement with the extension process.", "education", "comparative"),
            ("Compare annual leave and purchase approvals.", "business", "comparative"),
        ]
        for question, domain, expected_type in cases:
            observed = []
            class QueryAgent:
                def classify(self, current_question):
                    observed.append("understanding")
                    return classify_with_rules(current_question)
            class Retrieval:
                def retrieve(self, current_question, analysis, top_k, domain, threshold):
                    observed.append(("retrieval", analysis["query_type"], domain))
                    return {"status": "retrieved", "sources": [{"filename": f"{domain}.txt", "domain": domain, "chunk_index": 0, "text": "sample evidence", "relevance_score": 0.8}], "candidate_count": 1, "filtered_count": 0, "threshold": 0.3}
            class Response:
                def generate(self, current_question, query_type, sources):
                    observed.append(("generation", query_type))
                    return {"answer": "Supported sample answer.", "status": "answered", "confidence": confidence_indicator(sources)}
            result = QueryOrchestrator(QueryAgent(), Retrieval(), Response()).resolve(question, domain=domain)
            self.assertEqual(result["query_analysis"]["query_type"], expected_type)
            self.assertEqual(observed[0], "understanding")
            self.assertEqual(observed[1], ("retrieval", expected_type, domain))
            self.assertEqual(observed[2], ("generation", expected_type))
            self.assertEqual(result["status"], "answered")

    def test_unavailable_information_returns_no_evidence(self):
        class QueryAgent:
            def classify(self, question):
                return classify_with_rules(question)
        class Retrieval:
            def retrieve(self, *args, **kwargs):
                return {"status": "no_relevant_results", "sources": [], "candidate_count": 2, "filtered_count": 2, "threshold": 0.3}
        result = QueryOrchestrator(QueryAgent(), Retrieval(), ResponseGenerationAgent(use_llm=False)).resolve("What is the company office address and CEO name?")
        self.assertEqual(result["status"], "no_relevant_results")
        self.assertEqual(result["confidence"]["label"], "none")
        self.assertEqual(result["sources"], [])

    def test_generation_failure_keeps_sources_and_returns_safe_fallback(self):
        class QueryAgent:
            def classify(self, question):
                return {"query_type": "factual", "confidence": 0.8, "route": "semantic_retrieval", "needs_clarification": False}

        class Retrieval:
            def retrieve(self, *args, **kwargs):
                return {"status": "retrieved", "sources": [{"filename": "policy.txt", "chunk_index": 1, "text": "source", "relevance_score": 0.8}], "candidate_count": 1, "filtered_count": 0, "threshold": 0.3}

        class Response:
            def generate(self, *args, **kwargs):
                raise RuntimeError("model unavailable")

        result = QueryOrchestrator(QueryAgent(), Retrieval(), Response()).resolve("What is the policy?")
        self.assertEqual(result["status"], "generation_error")
        self.assertEqual(len(result["sources"]), 1)
        self.assertIn("couldn't generate", result["answer"])
        self.assertEqual(result["errors"][0]["stage"], "response_generation")

    def test_classification_failure_uses_rules_and_continues(self):
        class QueryAgent:
            def classify(self, question):
                raise RuntimeError("classifier offline")
        class Retrieval:
            def retrieve(self, question, analysis, top_k, domain, threshold):
                self.query_type = analysis["query_type"]
                return {"status": "no_results", "sources": [], "candidate_count": 0, "filtered_count": 0, "threshold": 0.3}
        retrieval = Retrieval()
        result = QueryOrchestrator(QueryAgent(), retrieval, ResponseGenerationAgent(use_llm=False)).resolve("What is annual leave?")
        self.assertEqual(retrieval.query_type, "factual")
        self.assertEqual(result["stages"][0]["status"], "fallback")
        self.assertEqual(result["errors"][0]["stage"], "query_understanding")

    def test_retrieval_failure_returns_safe_status(self):
        class QueryAgent:
            def classify(self, question):
                return classify_with_rules(question)
        class Retrieval:
            def retrieve(self, *args, **kwargs):
                raise RuntimeError("vector store unavailable")
        result = QueryOrchestrator(QueryAgent(), Retrieval()).resolve("What is annual leave?")
        self.assertEqual(result["status"], "retrieval_error")
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["errors"][0]["stage"], "retrieval")


if __name__ == "__main__":
    unittest.main()
