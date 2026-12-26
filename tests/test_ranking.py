"""Artificial logs only. No benchmark files are required."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from relimarkov.events import (
    DAY,
    END,
    GAP,
    LOGS,
    START,
    TRAIN_END,
    VALID_START,
    prepare,
    transition_rows,
)
from relimarkov.model import ReliMarkov
from relimarkov.study import check_lock, creator_check, hit_change, inner_run
from relimarkov.study_data import (
    INNER_END,
    INNER_VALID,
    load_stage,
    read_window,
    window,
)
from relimarkov.tag_ranking import (
    Queries,
    TagFit,
    metrics,
    ordered,
    paired,
    report,
    score_all,
    select,
)

BUNDLES = [(1,), (2,), (1, 2), (), (8,), (2, 9)]
PARAMS = {"a": 1, "h": 3, "b": 10, "c": 1}


def logs(times):
    return pd.DataFrame(
        {
            "user_id": 1,
            "video_id": np.arange(len(times)) + 1,
            "time_ms": times,
            "author_id": np.arange(len(times)) + 1,
            "play_time_ms": 500,
            "duration_ms": 1500,
            "is_like": 0,
            "is_forward": 0,
            "is_hate": 0,
            "tab": 1,
            "bundle": 0,
        }
    )


def fixture(root):
    path = root / "item_features_mapped.csv"
    data = logs(
        [
            START,
            START + 1,
            START + 2,
            INNER_VALID - 1,
            INNER_VALID,
            INNER_VALID + 1,
            TRAIN_END - 1,
            TRAIN_END,
            VALID_START - 1,
            VALID_START,
            VALID_START + 2,
            END,
            END + DAY,
        ]
    )
    data.iloc[:3].to_csv(root / LOGS[0], index=False)
    data.iloc[3:].to_csv(root / LOGS[1], index=False)
    meta = data[["video_id", "author_id"]].copy()
    meta["tag"] = ["1", "2", "1,2", "2", "1", "1", "0", "8", "1", "2", "4", "6", "7"]
    meta.to_csv(path, index=False)
    return path


class TimeTests(unittest.TestCase):
    def test_gate_and_buffer(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            path = fixture(root)
            for cutoff in [TRAIN_END, END]:
                raw = pd.concat(read_window(root, cutoff))
                self.assertTrue((raw.time_ms < cutoff).all())
            with self.assertRaises(ValueError):
                list(read_window(root, END + 1))
            for inner, cutoff, start in (
                (True, INNER_END, INNER_VALID),
                (False, TRAIN_END, VALID_START),
            ):
                train, score, _, _ = load_stage(root, path, inner=inner)
                self.assertTrue((train.time_ms < cutoff).all())
                self.assertEqual(score.loc[score.pair, "time_ms"].min(), start)
                self.assertEqual(int(score.pair.sum()), 2)
                with self.assertRaises(ValueError):
                    TagFit(score, BUNDLES, cutoff)

    def test_future_change_cannot_change_selection_fit_or_earlier_predictions(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            path = fixture(root)
            a = inner_run(root, path)
            check_lock(a)

            def predict_first():
                train, score, bundles, _ = load_stage(root, path, inner=False)
                m = TagFit(train, bundles, TRAIN_END)
                q = Queries.from_events(score)
                pred = list(
                    m.predict(q.users[:1], q.source[:1], a["parameters"], seeds=[31000])
                )
                return m.vocab, m.g, m.transitions(), np.stack([p for _, p in pred])

            before = predict_first()
            meta = pd.read_csv(path)
            meta.loc[meta.video_id.isin([10, 11, 12, 13]), "tag"] = "300,500"
            meta.to_csv(path, index=False)
            post = pd.read_csv(root / LOGS[1])
            post.loc[post.time_ms >= VALID_START, "play_time_ms"] = 99999
            post.loc[post.time_ms >= END, "video_id"] = 1000000
            post.to_csv(root / LOGS[1], index=False)
            self.assertEqual(a, inner_run(root, path))
            for old, new in zip(before, predict_first()):
                np.testing.assert_array_equal(old, new)
            broken = json.loads(json.dumps(a))
            broken["parameters"]["c"] = 123
            with self.assertRaises(ValueError):
                check_lock(broken)

    def test_filter_counts(self):
        raw = logs([START + i for i in (0, 1, 2, 3, 3, 4, 4 + GAP, 5 + 2 * GAP)])
        raw.loc[1, "tab"] = 2
        actual, flow = window(raw, raw[raw.tab == 1], START, START, TRAIN_END)
        self.assertEqual(
            flow["tab_1"],
            {"before": 7, "removed": 2, "added": 1, "remaining": 6, "net_removed": 1},
        )
        self.assertEqual(flow["timestamp_ties"]["removed"], 3)
        self.assertEqual(flow["gap"]["removed"], 1)
        self.assertEqual(actual.video_id[actual.pair].tolist(), [3, 7])


class TagTests(unittest.TestCase):
    def setUp(self):
        frame = logs([START + i for i in range(8)])
        frame.loc[4:, "user_id"] = 2
        self.fit = prepare(frame)
        self.fit["bundle"] = [0, 2, 1, 3, 1, 1, 0, 1]
        self.m = TagFit(self.fit, BUNDLES, TRAIN_END)
        self.q = Queries(
            np.array([1, 1, 2, 3]), np.array([0, 2, 3, 4]), np.array([1, 2, 3, 4])
        )

    def test_shuffled_whole_events(self):
        m = self.m
        shuffled = m.permute(31001)
        np.testing.assert_array_equal(shuffled, m.permute(31001))
        self.assertEqual(shuffled[3], 3)
        self.assertEqual(m.right[0], m.left[1])
        for start in (0, 4):
            self.assertCountEqual(
                shuffled[start : start + 4], m.slot_codes[start : start + 4]
            )
        self.assertEqual(m.transitions().sum(), 5)
        self.assertEqual(m.transitions(31001).sum(), 5)
        np.testing.assert_allclose(m.transitions()[:2, :2], [[0.5, 2], [1, 1.5]])

    def test_probability_mass_and_backoff(self):
        m, q = self.m, self.q
        self.assertEqual(m.vocab, [1, 2])
        self.assertEqual(m.g.sum(), 7)
        pred = [p for _, p in m.predict(q.users, q.source, PARAMS, seeds=[1])]
        for p in pred:
            np.testing.assert_allclose(p.sum(axis=1), 1)
            self.assertTrue((p > 0).all())
        np.testing.assert_allclose(pred[1][-1], pred[0][-1])
        for arr in pred[2:]:
            np.testing.assert_allclose(arr[2:], pred[1][2:])
        one = ordered(m.x[[1]], pred[1][:1], m.transitions(), 1)
        partial = ordered(m.x[[5]], pred[1][:1], m.transitions(), 1)
        np.testing.assert_allclose(partial, (one + pred[1][:1]) / 2)

    def test_metrics(self):
        p = np.tile([0.2, 0.2, 0.1, 0.09, 0.08, 0.03, 0.3], (5, 1))
        truth = np.asarray(
            [
                [0, 0.5, 0, 0, 0, 0.5, 0],
                [0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 1],
                [0, 0, 0, 0, 0, 0, 0],
                [0.5, 0, 0, 0, 0, 0, 0.5],
            ]
        )
        v = metrics(p, truth)
        np.testing.assert_allclose(v[0], [0.5, 0, 1, -np.log(0.2 * 0.03) / 2])
        np.testing.assert_allclose(v[1, :3], [1 / 6, 0, 0])
        np.testing.assert_allclose(v[2], [0, 0, 0, -np.log(0.3)])
        self.assertTrue(np.isnan(v[3]).all())
        np.testing.assert_allclose(v[4], [1, 1, 1, -np.log(0.2 * 0.3) / 2])

    def test_mask_and_seed_averaging(self):
        scores, controls = score_all(self.m, self.q, PARAMS, seeds=[1, 2])
        np.testing.assert_allclose(scores["D"], controls.mean(axis=0))
        out = report(self.m, self.q, scores, controls, np.ones(4, dtype=bool))
        self.assertEqual(
            (out["scored"], out["scored_viewers"], out["all_unseen"]), (3, 2, 1)
        )
        self.assertEqual(out["no_scorable_viewers"], 1)
        self.assertEqual(len(select(self.m, self.q)["inner_scores"]), 24)

    def test_paired_bootstrap(self):
        users = np.array([5, 5, 8])
        diff = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [-1, -1, -1, -1]])
        r = paired(users, diff)
        self.assertAlmostEqual(r["pooled"]["mrr"]["delta"], 1 / 3)
        self.assertEqual(r["equal_viewer"]["mrr"]["delta"], 0)
        self.assertEqual(r["pooled"]["mrr"]["ci95"], [-1, 1])
        self.assertEqual(paired(users, diff * 0)["pooled"]["mrr"]["ci95"], [0, 0])

    def test_creator_ablation_preserves_original(self):
        m = ReliMarkov().fit(self.fit)
        pairs = transition_rows(self.fit, START, TRAIN_END)
        before = m.rank_both(1, 1, 1, "partial", 20)
        out = creator_check(m, pairs, {"all": np.ones(len(pairs), dtype=bool)})
        self.assertEqual(m.rank_both(1, 1, 1, "partial", 20), before)
        self.assertEqual(out["all"]["remove_both_rows"]["both"], len(pairs))
        change = hit_change(
            np.array([True, True, False, False, True]),
            np.array([True, False, True, False, False]),
        )
        self.assertEqual(
            (change["gained"], change["lost"], change["neither"]), (2, 1, 1)
        )


if __name__ == "__main__":
    unittest.main()
