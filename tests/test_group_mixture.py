"""Protocol 3 tests. All groups are synthetic."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from relimarkov import group_mixture as mix
from relimarkov.group_study import CUT, START, STOP
from relimarkov.group_tags import Shuffle, Study, make_groups, transitions

META = pd.DataFrame({"video_id": range(1, 6), "tag": ["1", "2", "1,2", "0", "9"]})


def sample(target=2, gap=1, like=0):
    def block(rows, start, end):
        data = pd.DataFrame(rows, columns=["user_id", "time_ms", "video_id"])
        data = data.assign(tab=1, is_like=like, play_time_ms=1000 * like)
        return make_groups(data, META, start, end)

    fit = block(
        [(u, START + i, v) for u in (1, 2) for i, v in enumerate([1, 2, 2, 2, 1, 3])],
        START,
        CUT,
    )
    score = block(
        [
            (1, CUT, 1),
            (1, CUT + gap, target),
            (1, CUT + 100, 3),
            (2, CUT, 4),
            (2, CUT + 10, 1),
            (2, CUT + 20, 5),
            (2, CUT + 40, 2),
        ],
        CUT,
        STOP,
    )
    return Study(fit, score)


class MixtureTests(unittest.TestCase):
    def test_normalized_rows_and_partial_support(self):
        matrix = np.array([[9, 3, 0], [0, 1, 1], [0, 0, 0]])
        # Equal support for 1 and 2 despite different outgoing counts.
        source = np.array([[0.5, 0.5, 0], [0.25, 0.5, 0.25], [0, 0.1, 0]])
        t, valid = mix.pooled(source, matrix)
        np.testing.assert_array_equal(valid, [True] * 3)
        np.testing.assert_allclose(
            t, [[0.375, 0.375, 0.25], [0.25, 5 / 12, 1 / 3], [0, 0.5, 0.5]]
        )
        b = np.tile([0.2, 0.3, 0.5], (3, 1))
        actual = mix.blend(b, (t, valid), 0.2)
        np.testing.assert_allclose(actual[0], [0.235, 0.315, 0.45])
        np.testing.assert_allclose(actual.sum(axis=1), 1)

    def test_exact_fallback_and_grid_guard(self):
        b = np.array([[0.87, 0.13], [0.33, 0.67]])
        no_rows = mix.pooled(np.array([[0, 0], [0, 1]]), np.array([[0, 1], [0, 0]]))
        for w in mix.GRID:
            np.testing.assert_array_equal(mix.blend(b, no_rows, w), b)
        with self.assertRaises(ValueError):
            mix.blend(b, no_rows, 0.3)

    def test_grid_and_first_maximum(self):
        s = sample()
        with (
            patch.object(
                s, "objective", side_effect=[0.1, 0.5, 0.5, 0.2, 0.1, 0.1, 0.1]
            ),
            patch.object(mix.Shuffle, "draw", side_effect=AssertionError),
        ):
            weight, rows = mix.select(s)
        self.assertEqual(
            [r["lambda"] for r in rows], [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
        )
        self.assertEqual(weight, 0.01)
        with patch.object(s, "objective", return_value=0.3):
            self.assertEqual(mix.select(s)[0], 0)

    def test_zero_reproduces_history_and_exact_null(self):
        out = mix.evaluate_fixed(sample(), 0)
        means = out["equal_viewer_ndcg5"]
        self.assertEqual(means["C2"], means["B"])
        self.assertEqual(means["D2"], means["B"])
        for value in out["primary"].values():
            self.assertEqual(value, {"estimate": 0, "ci95": [0, 0]})
        self.assertNotIn("success", out)

    def test_shared_shuffles_and_same_lambda(self):
        s = sample()
        seeds = [31000, 31001, 31002]
        with (
            patch.object(mix, "transitions", wraps=transitions) as tables,
            patch.object(mix, "blend", wraps=mix.blend) as mixtures,
        ):
            out = mix.evaluate_fixed(s, 0.05, seeds)
        self.assertEqual(tables.call_count, len(seeds))
        self.assertEqual(
            [c.args[2] for c in mixtures.call_args_list], [0.05] * (1 + len(seeds))
        )
        b = mix.baseline(s)
        self.assertEqual(out["C2_unavailable"], 2)
        for seed, call, row in zip(
            seeds, tables.call_args_list, out["shuffle"]["by_seed"]
        ):
            order = Shuffle(s.fit).draw(seed)[0]
            np.testing.assert_array_equal(call.args[1], order)
            m = transitions(s.fit, order)
            t, supported = mix.pooled(s.queries, m)
            manual = np.where(supported[:, None], 0.95 * b + 0.05 * t, b)
            self.assertAlmostEqual(row["D2"], s.objective(manual))
        means = out["equal_viewer_ndcg5"]
        self.assertEqual(set(means), {"A", "B", "C", "D", "C2", "D2"})
        for key in ["B", "D2"]:
            self.assertAlmostEqual(
                out["primary"]["C2-" + key]["estimate"], means["C2"] - means[key]
            )

    def test_future_mutation_and_feedback_cannot_change_forecast(self):
        def predictions(s):
            base = mix.baseline(s)
            order = Shuffle(s.fit).draw(31000)[0]
            return [
                mix.blend(base, mix.pooled(s.queries, m), 0.4)[0]
                for m in (s.matrix, transitions(s.fit, order))
            ]

        a = predictions(sample())
        for target in [4, 5, 3]:
            np.testing.assert_array_equal(
                a, predictions(sample(target=target, gap=80, like=1))
            )

    def test_only_new_contrasts_determine_decision(self):
        passed = {"estimate": 0.01, "ci95": [0.00001, 0.05]}
        failed = {"estimate": 0.02, "ci95": [0.0, 0.05]}
        contrasts = {"C2-B": passed, "C2-D2": passed, "C-B": failed, "C-D": failed}
        self.assertTrue(mix.final_success(contrasts, 1))
        self.assertFalse(mix.final_success(contrasts, 0))
        for key in ("C2-B", "C2-D2"):
            for case in (failed, {**passed, "estimate": 0.009999}):
                self.assertFalse(mix.final_success({**contrasts, key: case}, 1))

    def test_original_reproduction_guard(self):
        out = mix.evaluate_fixed(sample(), 0.1, [31000])
        reference = {
            "equal_viewer_ndcg5": dict(out["equal_viewer_ndcg5"]),
            "shuffle": {"seed_ndcg5": [out["shuffle"]["by_seed"][0]["D"]]},
        }
        mix.verify_scores(out, reference)
        reference["equal_viewer_ndcg5"]["C"] += 0.01
        with self.assertRaises(ValueError):
            mix.verify_scores(out, reference)


if __name__ == "__main__":
    unittest.main()
