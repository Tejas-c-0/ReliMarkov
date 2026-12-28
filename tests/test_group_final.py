"""Final reader tests using tiny synthetic logs and no release data."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from relimarkov import group_final as final
from relimarkov import group_mixture as frozen
from relimarkov import group_study as original
from relimarkov.events import END, LOGS, START


class FinalReaderTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.sample(3)
        pd.DataFrame({"video_id": [1, 2, 3], "tag": ["1", "2", "9"]}).to_csv(
            self.root / original.META, index=False
        )

    def sample(self, target):
        def write(name, rows):
            data = pd.DataFrame(rows, columns=["time_ms", "video_id", "tab"])
            data.assign(user_id=7, is_like=1, play_time_ms=1000).to_csv(
                self.root / name, index=False
            )

        write(LOGS[0], [(START - 1, 100, 1), (START, 1, 1), (START + 1, 2, 1)])
        write(
            LOGS[1],
            [
                (END - 2, 2, 1),
                (END - 1, 1, 1),
                (END, 2, 1),
                (END + 1, 100, 2),
                (END + 2, target, 1),
                (final.STOP - 1, 1, 1),
                (final.STOP, 100, 1),
            ],
        )

    def pins(self):
        return {k: original.sha256(self.root / k) for k in final.PINS}

    def test_boundaries_and_carryover(self):
        for timestamp, day in [
            (START, "2022-04-08"),
            (END, "2022-05-04"),
            (final.STOP, "2022-05-09"),
        ]:
            self.assertEqual(
                timestamp, pd.Timestamp(day + "T00:00:00+08:00").value // 1_000_000
            )
        with patch.object(pd, "read_csv", wraps=pd.read_csv) as reads:
            s, n = final.prepare(self.root)
        for call in reads.call_args_list:
            self.assertTrue(
                set(call.kwargs["usecols"])
                <= {"video_id", "user_id", "time_ms", "tab", "tag"}
            )
        self.assertEqual(n[LOGS[0]]["before_start"], 1)
        self.assertEqual(n[LOGS[1]]["after_end"], 1)
        self.assertEqual((n["fit_events"], n["test_events"]), (4, 3))
        self.assertEqual((s.counts["fit_links"], s.counts["eligible_pairs"]), (2, 1))
        self.assertEqual(s.fit.tags, (1, 2))
        self.assertEqual(s.counts["wholly_unseen_targets"], 1)
        np.testing.assert_array_equal(s.score.time, [END, END + 2, final.STOP - 1])
        expected = np.exp2((s.fit.time - END) / (3 * final.DAY)) @ s.fit.x
        np.testing.assert_allclose(s.history(3)[0], expected)

    def test_target_mutation(self):
        def forecast():
            s, _ = final.prepare(self.root)
            b = frozen.baseline(s)
            return (
                s.matrix,
                s.prior,
                b,
                frozen.blend(b, frozen.pooled(s.queries, s.matrix), 0.2),
            )

        old = forecast()
        self.sample(1)
        for x, y in zip(old, forecast()):
            np.testing.assert_array_equal(x, y)

    def test_wrong_input_rejected_before_parse(self):
        with (
            patch.object(final, "PINS", self.pins()),
            patch.object(pd, "read_csv", side_effect=AssertionError),
        ):
            self.sample(2)
            with self.assertRaisesRegex(ValueError, "Unrecognized input"):
                final.run(self.root, self.root / "out")

    def test_frozen_runner_cannot_tune_or_overwrite(self):
        out = self.root / "out"
        with (
            patch.object(final, "PINS", self.pins()),
            patch.object(original, "select", side_effect=AssertionError),
            patch.object(frozen, "select", side_effect=AssertionError),
            patch.object(
                frozen, "evaluate_fixed", wraps=frozen.evaluate_fixed
            ) as score,
        ):
            final.run(self.root, out)
            with self.assertRaises(FileExistsError):
                final.run(self.root, out)
            score.assert_called_once()
            self.assertEqual(score.call_args.args[1], 0.2)
        record = json.loads((out / "group-final.json").read_text())
        self.assertEqual(record["shuffle"]["draws"], 50)
        self.assertEqual(set(record["primary"]), {"C2-B", "C2-D2"})
        self.assertFalse(record["success"])


if __name__ == "__main__":
    unittest.main()
