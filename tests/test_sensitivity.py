import unittest
from unittest.mock import patch

import numpy as np

from relimarkov.sensitivity import summarize, verified


class SensitivityTests(unittest.TestCase):
    def test_equal_viewers_with_unequal_query_counts(self):
        means = {k: np.zeros(4) for k in "BFS"}
        means["G"] = np.array([1.0, 0.0, 0.25, 0.25])
        r = summarize(np.arange(4), np.array([100, 1, 5, 5]), means, [0, 1])
        self.assertEqual(r["member"]["pairs"], 101)
        self.assertEqual(
            r["member"]["comparisons"]["G-B"], {"estimate": 0.5, "ci95": [0.0, 1.0]}
        )
        self.assertEqual(r["nonmember"]["comparisons"]["G-S"]["ci95"], [0.25, 0.25])

    def test_stop_before_membership_on_score_mismatch(self):
        users = np.arange(1393)
        n = np.ones(1393, dtype=int)
        n[0] += 518700 - len(n)
        with (
            patch("relimarkov.sensitivity.membership", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "Score mismatch"),
        ):
            verified(
                users,
                n,
                {
                    k: np.zeros(len(users))
                    for k in ["A", "B", "T", "C2", "F", "G", "H", "R", "N", "X", "S"]
                },
                None,
            )
