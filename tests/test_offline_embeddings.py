import math
import unittest

from app.vector_store import local_hash_embedding


class OfflineEmbeddingTests(unittest.TestCase):
    def test_embedding_is_normalized_and_deterministic(self):
        first = local_hash_embedding("Annual leave requests need manager approval.")
        second = local_hash_embedding("Annual leave requests need manager approval.")
        self.assertEqual(first, second)
        self.assertAlmostEqual(math.sqrt(sum(value * value for value in first)), 1.0, places=6)

    def test_related_phrasing_scores_above_unrelated_text(self):
        query = local_hash_embedding("How many days of annual leave do employees receive?")
        relevant = local_hash_embedding("Full-time employees receive 18 working days of annual leave per calendar year.")
        unrelated = local_hash_embedding("Academic coursework includes laboratory presentations and exams.")
        relevant_score = sum(a * b for a, b in zip(query, relevant))
        unrelated_score = sum(a * b for a, b in zip(query, unrelated))
        self.assertGreater(relevant_score, unrelated_score)
        self.assertGreater(relevant_score, 0.08)


if __name__ == "__main__":
    unittest.main()
