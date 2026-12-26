"""Regression tests for the model, the event protocol and the offline evaluator."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from relimarkov import ReliMarkov, watch_state
from relimarkov.demo import example
from relimarkov.evaluate import evaluate, return_contrast, user_interval
from relimarkov.events import (
    END,
    GAP,
    LOGS,
    META,
    START,
    TRAIN_END,
    VALID_START,
    prepare,
    read_kuairand,
    transition_rows,
)
from relimarkov.model import repeat_labels, return_weights


def events(times, videos=None, authors=None):
    n = len(times)
    return pd.DataFrame(
        {
            "user_id": 5,
            "video_id": videos if videos is not None else range(n),
            "author_id": authors if authors is not None else [7] * n,
            "time_ms": times,
            "play_time_ms": 3000,
            "duration_ms": 5000,
            "is_like": 0,
            "is_forward": 0,
            "is_hate": 0,
        }
    )


class EventTests(unittest.TestCase):
    def test_tied_plays_require_later_time_for_return(self):
        raw = events(
            [START, START, START + 5, START + 5, START + 6], authors=[8, 8, 8, 8, 9]
        )
        self.assertEqual(
            repeat_labels(raw, TRAIN_END).tolist(), [True, True, False, False, False]
        )
        self.assertEqual(return_weights(prepare(raw))["eligible"], 5)

    def test_tied_history_contributes_without_edges(self):
        raw = events([START, START, START + 15, START + 30], authors=[8, 8, 9, 10])
        model = ReliMarkov().fit(raw)
        self.assertEqual(model.pairs, 1)
        self.assertIn(8, model.users[5])
        self.assertNotIn((8, "partial"), model.authors)

    def test_state_boundaries(self):
        self.assertEqual(
            [watch_state(x, 100) for x in [-1, 0, 19, 20, 99, 100, 120]],
            ["unknown", "short", "short", "partial", "partial", "complete", "complete"],
        )
        self.assertEqual(watch_state(5, 0), "unknown")
        self.assertEqual(watch_state(np.nan, 5), "unknown")
        self.assertEqual(watch_state(0, None), "unknown")

    def test_ambiguous_groups_are_boundaries(self):
        df = prepare(events([START + i for i in (0, 1, 1, 2, 3)]))
        self.assertEqual(df.pair.tolist(), [False, False, False, False, True])

    def test_gap_and_user_boundaries(self):
        df = events([START, START + GAP, START + 2 * GAP + 1, START + 2 * GAP + 2])
        df.loc[3, "user_id"] = 6
        self.assertEqual(prepare(df).pair.tolist(), [False, True, False, False])

    def test_buffer_is_source_only(self):
        frame = prepare(events([VALID_START - 50, VALID_START, VALID_START + 100]))
        pairs = transition_rows(frame, VALID_START, END)
        self.assertEqual(pairs.source.tolist(), [0, 1])

    def test_training_cutoff(self):
        with self.assertRaises(ValueError):
            ReliMarkov().fit(events([START, START + 1, TRAIN_END]))
        with self.assertRaises(ValueError):
            prepare(events([END]))

    def test_conflicting_creators(self):
        with self.assertRaises(ValueError):
            prepare(events([START, START + 1], [55, 55], [9, 10]))

    def test_real_loader_with_zero_click_and_cutoff_sentinels(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            df = events(
                [START, START + 100, START + 200, VALID_START, VALID_START + 100, END]
            )
            df["tab"] = [1, 1, 2, 1, 1, 1]
            df["is_click"] = [0, 1, 1, 1, 1, 1]
            df.loc[0, "play_time_ms"] = 10
            df[["video_id", "author_id"]].to_csv(root / META, index=False)
            for part, filename in zip([df.iloc[:3], df.iloc[3:]], LOGS):
                part.drop(columns="author_id").to_csv(root / filename, index=False)
            raw = read_kuairand(root)
            self.assertEqual(raw.video_id.tolist(), [0, 1, 3, 4])
            self.assertEqual(prepare(raw).state.iloc[0], "short")
            result, _ = evaluate(raw, lambda s: None)
            self.assertEqual(result["validation"]["catalogue_targets"], 0)
            self.assertEqual(result["validation"]["queries"], 1)
            self.assertEqual(result["validation"]["hit_count20"], 0)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = example()
        cls.train = cls.raw[cls.raw.time_ms < TRAIN_END]
        cls.model = ReliMarkov().fit(cls.train)

    def test_return_excludes_right_censoring(self):
        df = events(
            [START, START + 100, START + 200, TRAIN_END - 1], authors=[7, 8, 7, 7]
        )
        c = return_weights(prepare(df))
        self.assertEqual(c["eligible"], 3)
        self.assertEqual(c["cells"]["partial_1_0"]["returns"], 1)
        self.assertTrue(0.25 <= c["cells"]["partial_1_0"]["weight"] <= 4)

    def test_adaptation_and_fallback(self):
        tiny = ReliMarkov().fit(
            events([START + i for i in range(6)], [1, 2, 1, 3, 1, 2])
        )
        _, frequent = tiny.rank(5, 1, 7, "partial")
        _, rare = tiny.rank(5, 3, 7, "partial")
        self.assertGreater(frequent["item"], rare["item"])
        _, unseen = tiny.rank(5, 99, 7, "partial")
        self.assertEqual(unseen["item"], 0)
        self.assertGreater(unseen["author"], 0)
        top, mix = tiny.rank(999, 99, None, "unknown")
        self.assertEqual(list(mix.values()), [0, 0, 0])
        self.assertEqual([v for v, _ in top], [1, 2, 3])

    def test_exact_top_k_and_probability_mass(self):
        for u, v, a in [(0, 1, 0), (0, 999, 0), (999, 999, None), (25, 108, 10)]:
            for state in ("short", "partial", "complete", "unknown"):
                prob, _, _ = self.model._distribution(u, v, a, state, 20)
                self.assertAlmostEqual(math.fsum(prob(i) for i in self.model.pop), 1)
                self.assertEqual(prob(1000000), 0)
                expected = sorted(
                    self.model.pop, key=lambda i: (-prob(i), -self.model.pop[i], i)
                )
                top, _ = self.model.rank(u, v, a, state, 20)
                self.assertEqual([item for item, _ in top], expected[:20])

    def test_watch_changes_ranking(self):
        m = self.model
        short = m.recommend(1, 25, 2, 100, 20000, 10)
        complete = m.recommend(1, 25, 2, 20000, 20000, 10)
        self.assertNotEqual(
            [r["video_id"] for r in short["recommendations"]],
            [r["video_id"] for r in complete["recommendations"]],
        )

    def test_reordered_training_and_ties(self):
        data = events([START] * 4, [42, 23, 10, 11])
        m = ReliMarkov().fit(data.sample(frac=1, random_state=4))
        self.assertEqual(
            [v for v, _ in m.rank(100, 100, None, "unknown")[0]], [10, 11, 23, 42]
        )

    def test_target_changes_do_not_change_prediction(self):
        x = events([VALID_START, VALID_START + 100], [0, 9999], [0, 999])
        _, old = evaluate(pd.concat([self.train, x]), lambda _: None)
        x.loc[1, ["video_id", "author_id", "play_time_ms"]] = [50, 5, 0]
        _, new = evaluate(pd.concat([self.train, x]), lambda _: None)
        self.assertEqual(old, new)

    def test_bootstrap_preserves_user_pairing(self):
        data = pd.DataFrame(
            {"user_id": [1, 1, 2, 2], "state": ["short", "complete"] * 2}
        )
        result = return_contrast(data, [0, 1, 0, 1], rounds=50)
        self.assertEqual(result["paired_user_bootstrap_95"], [1.0, 1.0])
        self.assertEqual(result["mean_within_user_difference"], 1.0)
        self.assertEqual(result["users_with_both"], 2)

    def test_user_bootstrap(self):
        hits = pd.Series([1, 1, 0])
        self.assertEqual(user_interval([2, 2, 3], hits), [0.0, 1.0])
        self.assertIsNone(user_interval([2, 2, 2], hits))

    def test_seven_day_half_life(self):
        day = 86_400_000
        df = events([START, START + 7 * day], authors=[1, 2])
        model = ReliMarkov().fit(df)
        self.assertAlmostEqual(model.video_mass[1] / model.video_mass[0], 2)
        self.assertEqual(model.pairs, 0)
        with self.assertRaises(ValueError):
            ReliMarkov(half_life_days=0)

    def test_probability_factorization_and_retrieval(self):
        m = self.model
        for user, video, author in [(1, 25, 2), (6, 8000, 2), (9000, 3000, None)]:
            for k in (1, 5, 20, 100, 500):
                cp, _, vp, _, _ = m._context(user, video, author, "complete", k)
                self.assertAlmostEqual(math.fsum(map(cp, m.mass)), 1)
                for b, videos in m.videos.items():
                    self.assertAlmostEqual(sum(vp(v) for v in videos), cp(b))
                ranks, items, _ = m.rank_both(user, video, author, "complete", k)
                expected = sorted(m.mass, key=lambda b: (-cp(b), -m.creator_pop[b], b))[
                    :k
                ]
                self.assertEqual([b for b, _ in ranks], expected)
                expected = sorted(m.pop, key=lambda v: (-vp(v), -m.pop[v], v))[:k]
                self.assertEqual([v for v, _ in items], expected)

    def test_no_creator_shortlist_truncation(self):
        data = events([START] * 5, [10, 20, 30, 40, 40], [1, 1, 1, 2, 2])
        model = ReliMarkov().fit(data)
        creators, videos, _ = model.rank_both(100, 200, None, "unknown", 1)
        self.assertEqual(creators[0][0], 1)
        self.assertEqual(videos[0][0], 40)

    def test_new_target_video_known_creator(self):
        data = events(
            [START, START + 1, VALID_START, VALID_START + 1],
            [10, 11, 10, 900],
            [1, 2, 1, 2],
        )
        result, _ = evaluate(data, lambda _: None)
        self.assertEqual(result["validation"]["hit_count20"], 0)
        self.assertEqual(result["creator_validation"]["hits_with_unavailable_video"], 1)
        self.assertEqual(result["creator_validation"]["hit_count20"], 1)

    def test_personalized_weights(self):
        a = events([START + i for i in range(4)], authors=[1, 1, 2, 3])
        b = a.copy()
        b["user_id"] = 42
        b["author_id"] = [4, 5, 6, 6]
        b["video_id"] += 100
        for part in [a, b]:
            part.loc[:1, "play_time_ms"] = 5000
        model = ReliMarkov(calibration_strength=1.0)
        weights = model._evidence(prepare(pd.concat([a, b])))
        self.assertGreater(weights[0], weights[4])
        self.assertLess(weights[3], weights[7])

    def test_bad_parameters(self):
        with self.assertRaises(ValueError):
            ReliMarkov(item_strength=0)
        with self.assertRaises(ValueError):
            self.model.rank(0, 0, 0, "complete", 0)
        with self.assertRaises(RuntimeError):
            ReliMarkov().rank(0, 0, 0, "complete")


if __name__ == "__main__":
    unittest.main()
