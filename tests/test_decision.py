import unittest

from decision import BufferPolicy


class DecisionTests(unittest.TestCase):
    def test_cost_ratio_changes_recommendation(self):
        errors = range(1, 11)
        self.assertEqual(BufferPolicy(1, 1).recommend(errors), 5)
        self.assertEqual(BufferPolicy(4, 1).recommend(errors), 8)
        self.assertEqual(BufferPolicy(9, 1).recommend(errors), 9)

    def test_recommendation_matches_exhaustive_search(self):
        for errors in ([0], [-8, -4], [-2, 0, 3, 3, 80], list(range(1, 101))):
            for policy in (BufferPolicy(1, 1), BufferPolicy(4, 1), BufferPolicy(9, 1)):
                with self.subTest(errors=errors, policy=policy):
                    candidates = {0, *(error for error in errors if error >= 0)}
                    def cost(buffer):
                        return sum(policy.loss(error, buffer) for error in errors)

                    best = policy.recommend(errors)
                    self.assertEqual(cost(best), min(map(cost, candidates)))

    def test_loss_penalizes_shortages_and_surpluses(self):
        policy = BufferPolicy(9, 1)
        self.assertEqual(policy.loss(12, 10), 18)
        self.assertEqual(policy.loss(8, 10), 2)
        self.assertEqual(policy.loss(10, 10), 0)

    def test_rejects_missing_or_invalid_data(self):
        for invalid in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                BufferPolicy(invalid, 1)
        policy = BufferPolicy(1, 1)
        for errors in ([], [0, float("nan")]):
            with self.assertRaises(ValueError):
                policy.recommend(errors)
        with self.assertRaises(ValueError):
            policy.loss(1, -1)
