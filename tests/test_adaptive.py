"""Small deterministic tests for the 3.0 gate and the two-stage reader."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from relimarkov import adaptive as a
from relimarkov import adaptive_study as run
from relimarkov.group_study import sha256
from relimarkov.group_tags import Study, make_groups


def sample(future):
    meta = pd.DataFrame({"video_id": [1, 2, 3, 4], "tag": ["1", "2", "3", ""]})

    def block(start, seq):
        events = pd.DataFrame(
            {
                "user_id": 5,
                "tab": 1,
                "time_ms": np.arange(len(seq)) + start,
                "video_id": seq,
            }
        )
        return make_groups(events, meta, start, start + 100)

    return Study(block(1, [1, 2, 1, 2, 2, 1]), block(200, [1, 2, 1, 2, future, 4, 3]))


class AdaptiveTests(unittest.TestCase):
    def test_exclusive_rolling_and_reset(self):
        users = np.repeat([2, 4], [24, 3])
        delta = np.arange(len(users))
        expected = [
            sum(delta[j] for j in range(max(0, i - 20), i) if users[j] == u)
            for i, u in enumerate(users)
        ]
        np.testing.assert_array_equal(a.past_advantage(users, delta), expected)
        with self.assertRaises(ValueError):
            a.past_advantage(users[::-1], delta)

    def test_gate_boundaries(self):
        table = {"weights": np.arange(16) / 16}
        self.assertEqual(a.choose(table, 0, 0.24, 19, 999), 0)
        self.assertEqual(a.choose(table, 0, 0.25, 20, 1000), 14 / 16)
        self.assertEqual(a.choose(table, 0.01, 0.25, 20, 1000), 15 / 16)
        self.assertEqual(a.context(-1, 0.99, 0, 0), 2)
        np.testing.assert_allclose(
            a.mix(np.array([[0.5, 0.5]]), np.array([[1.0, 0.0]]), 0.2), [[0.6, 0.4]]
        )
        with self.assertRaises(ValueError):
            a.mix(np.ones((1, 1)), np.ones((1, 1)), 1.01)

    def test_hand_calculated_shrinkage(self):
        scores = np.zeros((3, len(a.GRID)))
        scores[:, 0] = [1, 1, 0]
        scores[:, 1] = [0, 0, 1]
        table = a.policy(np.array([0, 0, 1]), scores, [2, 2, 1])
        self.assertEqual(table["fixed"], 0)
        self.assertEqual(table["mass"][:3], [1, 1, 0])
        self.assertEqual(table["weights"][:3], [0, 0.01, 0])
        self.assertAlmostEqual(table["curves"][0][0], 6 / 11)
        self.assertEqual(
            a.policy(np.array([0, 0, 1]), scores, [2, 2, 1], True)["mass"][0], 2
        )

    def test_unseen_target_and_current_label_never_change_gate(self):
        def first(future):
            s = sample(future)
            f = a.Forecast(s)
            t, c, ok = f.features(s.matrix)
            pred = f.predict(t, c, ok, {"weights": np.linspace(0, 1, 16)})
            np.testing.assert_allclose(pred[~ok], f.b[~ok])
            np.testing.assert_allclose(f.gains(pred)[s.keep], s.ndcg(pred))
            return s.matrix, f.b[:4], c[:4], pred[:4]

        ref = first(1)
        for changed in (2, 3, 4):
            for x, y in zip(ref, first(changed)):
                np.testing.assert_array_equal(x, y)

    def test_error_uses_only_already_resolved_predictions(self):
        f = a.Forecast(sample(1))
        t, c, _ = f.features(f.s.matrix)
        d = f.gains(t) - f.b_scores
        for i in range(len(c)):
            self.assertEqual(c[i] % 2, int(d[:i].sum() > 0))

    def test_decision_and_paired_bootstrap(self):
        means = {k: np.array([0.1, 0.3]) for k in a.COMPARATORS}
        means["G"] = np.array([0.4, 0.1])
        pairs = a.intervals(means)
        for x in pairs.values():
            np.testing.assert_allclose(x["ci95"], [-0.2, 0.3])
            self.assertAlmostEqual(x["estimate"], 0.05)
        good = {k: {"estimate": 0.010, "ci95": [0.001, 0.05]} for k in a.PRIMARY}
        self.assertTrue(a.success(good, 1))
        self.assertFalse(a.success(good, 0))
        for k in good:
            self.assertFalse(
                a.success({**good, k: {"estimate": 0.0099, "ci95": [0.001, 0.04]}}, 1)
            )
            self.assertFalse(
                a.success({**good, k: {"estimate": 0.010, "ci95": [0, 0.04]}}, 1)
            )

    def test_common_cohort_and_control(self):
        s = sample(2)
        tables = a.Forecast(s).fit_policy()
        out = a.evaluate(s, {"kuairec": tables, "kuairand": tables})
        self.assertEqual(out["ndcg5"]["X"], out["ndcg5"]["G"])
        self.assertAlmostEqual(
            out["ndcg5"]["S"], np.mean(out["shuffle"]["seed_scores"])
        )
        self.assertEqual(sum(x["pairs"] for x in out["contexts"]), s.keep.sum())
        self.assertEqual(len(out["ndcg5"]), 11)

    def test_parquet_time_and_id_boundaries(self):
        self.assertEqual(run.categories("[0, 2, -1, 0]"), "1,3")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = [
                run.START - 1,
                run.START,
                run.CUT - 1,
                run.CUT,
                run.CUT + 1,
                run.TEST - 1,
                run.TEST,
                run.TEST + 1,
                run.TEST + 2,
                run.STOP,
            ]
            frame = pd.DataFrame(
                {
                    "event_at": pd.to_datetime(t, unit="ms"),
                    "timestamp": [str(x / 1000) for x in t],
                    "user_id": ["5"] * 7 + ["6", "5", "5"],
                    "video_id": ["1"] * 6 + ["2"] * 4,
                    "synthetic": False,
                    "watch_ratio": 999,
                }
            )
            frame.to_parquet(root / "big.parquet")
            pd.DataFrame({"video_id": ["1", "2"], "feat": ["[0]", "[1]"]}).to_parquet(
                root / "categories.parquet"
            )
            with patch.object(run, "PINS", {k: sha256(root / k) for k in run.PINS}):
                dev, _ = run.load(root)
                final, _ = run.load(root, True)
            self.assertEqual(dev.score.time.max(), run.TEST - 1)
            self.assertEqual(dev.fit.tags, (1,))
            self.assertEqual(final.fit.time.max(), run.TEST - 1)
            self.assertEqual(final.fit.tags, (1,))
            self.assertEqual(final.score.time.tolist(), [run.TEST, run.TEST + 2])
            self.assertEqual(final.counts["eligible_pairs"], 1)
            self.assertEqual(final.counts["wholly_unseen_targets"], 1)

    def test_lock_and_output_protection(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "lock.json"
            path.write_text(json.dumps(run.fingerprint()))
            with self.assertRaises(ValueError):
                run.verify_lock(path, "0" * 64)
            run.verify_lock(path, sha256(path))
            with (
                patch.object(sys, "argv", ["run", "test", "--data", tmp, "--out", tmp]),
                self.assertRaises(FileExistsError),
            ):
                run.main()
