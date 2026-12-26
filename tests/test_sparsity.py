"""Small hand-counted cases for the transition audit."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from relimarkov.sparsity import audit, history_group, load_tags, parse_tags


def pairs(*rows):
    return pd.DataFrame(
        rows, columns=["user", "source", "author", "state", "target", "target_author"]
    )


class SparsityTests(unittest.TestCase):
    def setUp(self):
        self.tags = {1: {10, 11}, 2: {20, 21}, 3: {10}, 4: {0}, 5: {22}}
        self.train = pairs((1, 1, 15, "short", 2, 25))

    def report(self, valid, train=None):
        return audit(
            self.train if train is None else train, valid, self.tags, exclude_zero=True
        )

    def test_multiple_tags_count_once_and_missing_target_keeps_source(self):
        report = self.report(
            pairs((1, 1, 15, "short", 2, 25), (2, 3, 35, "short", 4, 45))
        )
        tag = report["same_watch_state"]["tag_to_tag"]
        self.assertEqual((tag["training_edges"], tag["any"], tag["correct"]), (4, 2, 1))
        self.assertEqual(tag["correct_rate"], 0.5)
        self.assertEqual(report["validation_missing_tags"]["target"], 1)
        self.assertEqual(tag["correct_supported_by_another_viewer"], 0)

    def test_cross_viewer_and_state(self):
        valid = pairs((1, 1, 15, "complete", 2, 25), (1, 1, 15, "short", 2, 25))
        train = pd.concat([self.train, self.train.assign(user=2), self.train])
        report = self.report(valid, train)
        for mode, n in [("same_watch_state", 1), ("ignore_watch_state", 2)]:
            for row in report[mode].values():
                self.assertEqual(
                    (
                        row["any"],
                        row["correct"],
                        row["correct_supported_by_another_viewer"],
                    ),
                    (n, n, n),
                )
                self.assertEqual(row["users_with_correct"], 1)

    def test_permutation_expectation_and_history_groups(self):
        # The first viewer has two matched cases. Swapping the targets loses both.
        # The second viewer has one query, which cannot change within that viewer.
        train = pairs((1, 1, 15, "short", 2, 25), (1, 3, 35, "short", 5, 55))
        valid = pairs(
            (1, 1, 15, "short", 2, 25),
            (1, 3, 35, "short", 5, 55),
            (9, 1, 15, "short", 2, 25),
        )
        r = self.report(valid, train)["same_watch_state"]["video_to_video"]
        self.assertEqual(r["correct"], 3)
        self.assertAlmostEqual(r["expected_correct_global_shuffle"], 5 / 3)
        self.assertEqual(r["expected_correct_within_viewer_shuffle"], 2)
        self.assertAlmostEqual(r["excess_rate_over_within_viewer_shuffle"], 1 / 3)
        self.assertEqual(r["by_viewer_training_pairs"]["0"]["correct"], 1)
        self.assertEqual(r["correct_supported_by_another_viewer"], 1)
        self.assertEqual(
            [history_group(i) for i in (0, 1, 9, 10, 99, 100)],
            ["0", "1-9", "1-9", "10-99", "10-99", "100+"],
        )

    def test_validation_never_creates_edges(self):
        report = self.report(
            pairs((3, 3, 35, "short", 2, 25), (3, 3, 35, "short", 2, 25))
        )
        rows = report["same_watch_state"]
        self.assertEqual(rows["video_to_video"]["any"], 0)
        self.assertEqual(rows["creator_to_creator"]["correct"], 0)
        self.assertEqual(rows["tag_to_creator"]["correct"], 2)

    def test_zero_is_configurable(self):
        train = pairs((3, 4, 45, "short", 2, 25))
        report = self.report(train, train)
        self.assertEqual(report["same_watch_state"]["tag_to_tag"]["any"], 0)
        self.assertEqual(report["zero_as_tag_sensitivity"]["tag_to_tag"]["correct"], 1)

    def test_tag_metadata(self):
        self.assertEqual(parse_tags("1, 2,2, -1, ,None,0"), {0, 1, 2})
        with self.assertRaises(ValueError):
            parse_tags("bad")
        with TemporaryDirectory() as d:
            path = Path(d) / "meta.csv"
            path.write_text('video_id,tag\n1,"5,6"\n2,\n3,4\n3,9\n')
            self.assertEqual(load_tags(path, {1, 2}), {1: {5, 6}, 2: set()})
            for needed in ({3}, {4}):
                with self.assertRaises(ValueError):
                    load_tags(path, needed)


if __name__ == "__main__":
    unittest.main()
