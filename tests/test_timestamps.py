"""First-log checks on small fixtures, including archive-only verification."""

import hashlib
import io
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from relimarkov import timestamps as ts
from relimarkov.events import GAP, START


class TimestampChecks(unittest.TestCase):
    def test_ties_and_links(self):
        frame = pd.DataFrame(
            [
                (1, 0, 1, START),
                (1, 1, 1, START + 1),
                (1, 2, 1, START + 1),
                (1, 4, 1, START + 2),
                (1, 4, 1, START + 2),
                (1, 5, 1, START + 3),
                (1, 6, 1, START + 3 + GAP),
                (1, 7, 1, START + 4 + 2 * GAP),
                (2, 9, 1, START + 3),
            ],
            columns=ts.FIELDS,
        )
        g = ts.grouped(frame)
        self.assertEqual(
            ts.links(g),
            {
                "adjacent": 5,
                "within_30min": 4,
                "outside_30min": 1,
                "single_to_single": 1,
                "single_to_multiple": 1,
                "multiple_to_single": 1,
                "multiple_to_multiple": 1,
            },
        )
        self.assertEqual(ts.verify_order(frame, g), 1)
        d = ts.describe(frame, g)
        self.assertEqual(d["groups_with_repeated_video"], 1)
        self.assertEqual(d["group_sizes"], {1: 5, 2: 2})
        self.assertEqual(
            d["group_sizes"],
            ts.describe(frame.iloc[::-1], ts.grouped(frame.iloc[::-1]))["group_sizes"],
        )

    def test_comparison_preserves_row_position(self):
        a = pd.DataFrame([(1, 3, 1, START), (1, 3, 1, START + 1)], columns=ts.FIELDS)
        result = ts.compare(a, a.iloc[::-1])
        self.assertEqual(result["different_rows"], 2)
        self.assertEqual(result["different_by_field"]["time_ms"], 2)
        with self.assertRaises(ValueError):
            ts.compare(a, a.iloc[:1])

    def test_archive_accepts_only_pinned_checksum_and_first_member(self):
        data = b"user_id,video_id,tab,time_ms\n1,2,1,1649347200100\n"
        with TemporaryDirectory() as temp:
            path = Path(temp) / "release.tar.gz"
            with tarfile.open(path, "w:gz") as fh:
                for name, raw in [
                    ("ignore.csv", b"not input"),
                    ("./" + ts.MEMBER, data),
                ]:
                    entry = tarfile.TarInfo(name)
                    entry.size = len(raw)
                    fh.addfile(entry, io.BytesIO(raw))
            with self.assertRaises(ValueError):
                ts.archive_check(path)
            with patch.object(
                ts,
                "RELEASE_MD5",
                hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest(),
            ):
                self.assertFalse(ts.archive_check(path)["identical_csv"])
                with patch.object(ts, "STUDY_SHA", hashlib.sha256(data).hexdigest()):
                    self.assertTrue(ts.archive_check(path)["identical_csv"])
                    self.assertEqual(
                        ts.release(path)[1].time_ms.tolist(), [START + 100]
                    )

    def test_parquet_position_gate(self):
        try:
            import pyarrow
        except ImportError:
            self.skipTest("Optional pyarrow unavailable")
        self.assertTrue(pyarrow.__version__)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "test.parquet"
            d = pd.DataFrame(
                [
                    (2, "1", "3", "1", str(START + 1)),
                    (3, "outside", "x", "x", "x"),
                    (1, "1", "3", "1", str(START)),
                ],
                columns=["source_row", *ts.FIELDS],
            )
            d.to_parquet(path, index=False)
            self.assertEqual(ts.converted(path, 2).time_ms.tolist(), [START, START + 1])
            d.loc[0, "source_row"] = 1
            d.to_parquet(path, index=False)
            with self.assertRaises(ValueError):
                ts.converted(path, 2)
