"""Synthetic, hand-counted checks for group protocol 2. No real data access."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from relimarkov import group_study as run
from relimarkov.events import DAY, GAP, LOGS, START
from relimarkov.group_study import CUT, STOP, final_success
from relimarkov.group_tags import (
    Shuffle,
    Study,
    histories,
    make_groups,
    top5,
    transitions,
    viewer,
    with_previous,
)

META = pd.DataFrame(
    {"video_id": range(1, 9), "tag": ["1", "2", "2,1,1", "0", "9", "1,9", "8,9", "3"]}
)


def events(rows):
    return pd.DataFrame(rows, columns=["user_id", "time_ms", "video_id"]).assign(tab=1)


def training(rows=None):
    if rows is None:
        rows = [(1, CUT - 2, 1), (1, CUT - 1, 2), (2, CUT - 2, 2), (2, CUT - 1, 1)]
    return make_groups(events(rows), META, START, CUT)


def scoring(rows):
    return make_groups(events(rows), META, CUT, STOP)


class GroupTests(unittest.TestCase):
    def test_order_repeat_mass_and_ignored_feedback(self):
        rows = [(1, START, 3), (1, START, 2), (1, START, 4), (1, START + 1, 1)]
        g = training(rows)
        data = events(rows[::-1] + [rows[0], rows[1]]).assign(
            play_time_ms=1e8, is_like=1
        )
        other = make_groups(data, META, START, CUT)
        self.assertEqual(g.tags, (1, 2))
        self.assertEqual(g.size.tolist(), [3, 1])
        self.assertEqual(g.tagged.tolist(), [2, 1])
        np.testing.assert_allclose(g.x, [[0.25, 0.75], [1, 0]])
        np.testing.assert_array_equal(g.x, other.x)
        np.testing.assert_allclose(transitions(g), [[0.25, 0], [0.75, 0]])
        np.testing.assert_array_equal(transitions(g), transitions(other))

    def test_gap_untagged_and_viewer_boundaries(self):
        g = training(
            [
                (1, START, 1),
                (1, START + GAP, 4),
                (1, START + GAP + 1, 2),
                (1, START + 2 * GAP + 2, 1),
                (2, START + 2 * GAP + 3, 2),
            ]
        )
        np.testing.assert_array_equal(g.links(), [0, 1])
        self.assertEqual(transitions(g).sum(), 0)
        self.assertEqual(g.x[1].sum(), 0)
        s = Study(g, scoring([(1, CUT, 1), (1, CUT + 1, 4), (1, CUT + 2, 2)]))
        self.assertEqual(s.counts["missing_targets"], 1)
        base = viewer(s.history(1), s.prior, 1)
        pred = with_previous(s.queries, base, np.eye(2), 1)
        np.testing.assert_array_equal(pred[1], base[1])

    def test_vocab_restriction_and_ideal_include_unknowns_separately(self):
        s = Study(training(), scoring([(1, CUT, 1), (1, CUT + 1, 6), (1, CUT + 2, 7)]))
        self.assertEqual(s.fit.tags, (1, 2))
        self.assertEqual(s.counts["distinct_unseen_target_tags"], 2)
        self.assertEqual(s.counts["wholly_unseen_targets"], 1)
        expected = 1 / (1 + 1 / np.log2(3))
        np.testing.assert_allclose(
            s.ndcg(np.array([[0.5, 0.5], [0.9, 0.1]])), [expected, 0]
        )
        np.testing.assert_array_equal(top5(np.ones((1, 6)) / 6), [[0, 1, 2, 3, 4]])
        self.assertAlmostEqual(s.known[1].sum(), 0.5)
        b = np.array([[0.5, 0.5]])
        np.testing.assert_allclose(
            with_previous(s.known[1:2], b, np.eye(2), 1), [[0.625, 0.375]]
        )
        np.testing.assert_array_equal(with_previous(s.known[2:], b, np.eye(2), 1), b)

    def test_bad_mapping_or_time(self):
        e = events([(1, START, 1)])
        for bad in [META.iloc[1:], pd.concat([META, META.iloc[:1].assign(tag="2")])]:
            with self.assertRaises(ValueError):
                make_groups(e, bad, START, CUT)
        with self.assertRaises(ValueError):
            training([(1, CUT, 1)])

    def test_shuffle_strata_and_shared_endpoints(self):
        rows = [
            (u, START + i, v)
            for u in [2, 1]
            for i, v in enumerate([1, 1, 2, 3, 2, 4, 1, 2])
        ]
        rows.extend([(1, START + 1, 4), (1, START + 7, 3), (2, START + 7, 1)])
        g = training(rows)
        s = Shuffle(g)
        order, moved, changed = s.draw(31000)
        self.assertGreaterEqual(moved, changed)
        self.assertGreater(changed, 0)
        np.testing.assert_array_equal(order, s.draw(31000)[0])
        np.testing.assert_array_equal(np.sort(order), np.arange(len(order)))
        for key in [g.user, g.size, g.tagged]:
            np.testing.assert_array_equal(key[order], key)
        self.assertEqual(order[1], 1)
        self.assertEqual(order[5], 5)
        expect = sum(np.outer(g.x[order[i]], g.x[order[i + 1]]) for i in g.links())
        np.testing.assert_allclose(transitions(g, order), expect)
        self.assertAlmostEqual(transitions(g, order).sum(), transitions(g).sum())

    def test_joint_decision_and_paired_intervals(self):
        v = {
            "C": np.array([1.0, 0.0]),
            "B": np.array([0.0, 0.5]),
            "D": np.array([0.0, 0.5]),
        }
        d = run.paired(v)
        self.assertEqual(d["C-B"], d["C-D"])
        self.assertAlmostEqual(d["C-B"]["estimate"], 0.25)
        self.assertEqual(d["C-D"]["ci95"], [-0.5, 1])
        good = {k: {"estimate": 0.010, "ci95": [0.00001, 0.03]} for k in d}
        self.assertTrue(final_success(good, 1))
        self.assertFalse(final_success(good, 0))
        for estimate, lower in [(0.009999, 0.001), (0.02, 0), (0.02, -0.0001)]:
            for key in d:
                bad = {**good, key: {"estimate": estimate, "ci95": [lower, 0.03]}}
                self.assertFalse(final_success(bad, 1))

    def test_equal_viewer_and_frozen_grid(self):
        s = Study(
            training(),
            scoring(
                [
                    (1, CUT, 1),
                    (1, CUT + 1, 1),
                    (1, CUT + 2, 1),
                    (3, CUT, 1),
                    (3, CUT + 1, 2),
                ]
            ),
        )
        self.assertAlmostEqual(s.per_viewer(np.array([1.0, 1.0, 0.0])).mean(), 0.5)
        weights, grid = run.select(s)
        self.assertEqual((len(grid["B"]), len(grid["C"])), (16, 5))
        d = run.evaluate_fixed(s, weights, seeds=[31000, 31001])
        self.assertEqual(set(d["equal_viewer_ndcg5"]), set("ABCD"))
        self.assertEqual(
            d["equal_viewer_ndcg5"]["B"], max(x["ndcg5"] for x in grid["B"])
        )
        self.assertEqual(
            d["equal_viewer_ndcg5"]["C"], max(x["ndcg5"] for x in grid["C"])
        )
        self.assertAlmostEqual(
            d["equal_viewer_ndcg5"]["D"], np.mean(d["shuffle"]["seed_ndcg5"])
        )
        self.assertNotIn("success", d)


class LeakageTests(unittest.TestCase):
    def test_strict_history_including_skipped_links_and_cold_viewers(self):
        fit = training([(1, CUT - DAY, 1), (2, CUT - 5, 2)])
        score = scoring(
            [
                (1, CUT, 2),
                (1, CUT + DAY, 1),
                (1, CUT + DAY + 1, 2),
                (3, CUT, 1),
                (3, CUT + 1, 2),
            ]
        )
        s = Study(fit, score)
        h = histories(fit, score, s.known, 1)
        np.testing.assert_allclose(h[:2], [[0.5, 0], [0.25, 0.5]])
        np.testing.assert_allclose(s.history(1), [[0.25, 0.5], [0, 0]])
        np.testing.assert_allclose(viewer(s.history(1), s.prior, 10)[1], s.prior)
        with self.assertRaises(ValueError):
            Study(fit, fit)

    def test_future_labels_source_and_clock(self):
        def first(source, target, gap):
            s = Study(
                training(),
                scoring([(1, CUT, source), (1, CUT + gap, target), (1, CUT + 100, 7)]),
            )
            b = viewer(s.history(3), s.prior, 1)
            return (
                s.matrix,
                s.prior,
                b[0],
                with_previous(s.queries, b, s.matrix, 1)[0],
                with_previous(
                    s.queries, b, transitions(s.fit, Shuffle(s.fit).draw(31000)[0]), 1
                )[0],
            )

        reference = first(1, 2, 1)
        for a, b in zip(reference, first(1, 5, 90)):
            np.testing.assert_array_equal(a, b)
        altered = first(2, 2, 1)
        np.testing.assert_array_equal(reference[2], altered[2])
        self.assertFalse(np.allclose(reference[3], altered[3]))

    def test_synthetic_final_window_boundaries(self):
        # These are synthetic integers only. No test log is opened.
        test = START + 26 * DAY
        end = test + 5 * DAY
        fit = make_groups(events([(1, test - 1, 1)]), META, START, test)
        block = make_groups(
            events([(1, test, 2), (1, test + 1, 1), (1, end - 1, 1)]), META, test, end
        )
        self.assertEqual(Study(fit, block).counts["eligible_pairs"], 1)
        for ts in [test - 1, end]:
            with self.assertRaises(ValueError):
                make_groups(events([(1, ts, 1)]), META, test, end)

    def test_development_only_requests_whitelisted_input_columns(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / LOGS[0]
            sample = events(
                [
                    (1, START - 1, 8),
                    (1, START, 1),
                    (1, CUT - 1, 2),
                    (1, CUT, 1),
                    (1, CUT + 1, 2),
                ]
            )
            sample.assign(is_like=1, play_time_ms=100).to_csv(path, index=False)
            META.to_csv(root / run.META, index=False)

            def pins():
                return {f: run.sha256(root / f) for f in (LOGS[0], run.META)}

            with (
                patch.object(run, "PINS", pins()),
                patch.object(pd, "read_csv", wraps=pd.read_csv) as read,
            ):
                s = run.development(root)
            self.assertEqual(s.fit.tags, (1, 2))
            self.assertEqual(s.counts["eligible_pairs"], 1)
            self.assertEqual(
                [x.args[0] for x in read.call_args_list], [path, root / run.META]
            )
            self.assertEqual(
                set(read.call_args_list[0].kwargs["usecols"]),
                {"tab", "user_id", "time_ms", "video_id"},
            )
            self.assertEqual(
                set(read.call_args_list[1].kwargs["usecols"]), {"video_id", "tag"}
            )
            self.assertEqual(set(run.PINS), {LOGS[0], run.META})
            sample.loc[4, "time_ms"] = STOP
            sample.to_csv(path, index=False)
            with patch.object(run, "PINS", pins()), self.assertRaises(ValueError):
                run.development(root)


if __name__ == "__main__":
    unittest.main()
