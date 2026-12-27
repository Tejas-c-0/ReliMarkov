"""Check the first standard log only. See docs/timestamp-protocol.md."""

import argparse
import csv
import hashlib
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .events import DAY, GAP, LOGS, START, prepare

MEMBER = "KuaiRand-1K/data/" + LOGS[0]
RELEASE_MD5 = "6b0b9c8222d67fcd4c676218edca3f1f"
STUDY_SHA = "355355897a84baa4df26b78b0271bb9a27b127a39cd7aa4a898cf86db0bc1810"
FIELDS = ["user_id", "video_id", "tab", "time_ms"]
FIRST_ROWS = 5_055_984
STOP = START + 14 * DAY


def digest(stream, algorithm="sha256"):
    h = hashlib.new(algorithm, usedforsecurity=False)
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def read_csv(stream):
    return pd.read_csv(stream, usecols=FIELDS, dtype="int64")[FIELDS]


def release(path, *, fields=True):
    with path.open("rb") as stream:
        if digest(stream, "md5") != RELEASE_MD5:
            raise ValueError("Archive checksum mismatch. No log was opened.")
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if member.name.removeprefix("./") != MEMBER:
                continue
            if not member.isfile():
                raise ValueError("Expected a regular CSV file")
            with tar.extractfile(member) as stream:
                sha = digest(stream)
            break
        else:
            raise ValueError("First standard log missing from archive")
    if not fields:
        return sha, None
    with tarfile.open(path, "r:gz") as tar:
        for entry in tar:
            if entry.name == member.name:
                with tar.extractfile(entry) as stream:
                    return sha, read_csv(stream)
    raise ValueError("Archive changed during verification")


def archive_check(path):
    sha, _ = release(path, fields=False)
    return {
        "archive_md5": RELEASE_MD5,
        "first_log_sha256": sha,
        "study_csv_sha256": STUDY_SHA,
        "identical_csv": sha == STUDY_SHA,
    }


def converted(path, n=FIRST_ROWS):
    import pyarrow.parquet as pq

    table = pq.read_table(
        path,
        columns=["source_row", *FIELDS],
        filters=[("source_row", ">=", 1), ("source_row", "<=", n)],
    )
    if len(table) != n:
        raise ValueError("Unexpected first-log row count")
    index = table.column("source_row").to_numpy()
    order = np.argsort(index)
    if not np.array_equal(index[order], np.arange(1, n + 1)):
        raise ValueError("Missing or duplicate original positions")
    return pd.DataFrame(
        {col: table.column(col).cast("int64").to_numpy()[order] for col in FIELDS}
    )


def compare(reference, other):
    if len(reference) != len(other):
        raise ValueError("Different first-log lengths")
    diff = reference[FIELDS].to_numpy() != other[FIELDS].to_numpy()
    return {
        "rows": len(diff),
        "different_rows": int(diff.any(axis=1).sum()),
        "different_by_field": {k: int(v) for k, v in zip(FIELDS, diff.sum(axis=0))},
    }


def text_histogram(path):
    # Independent read. Do not parse or convert any timestamp before grouping.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        u, t, tab = map(header.index, ["user_id", "time_ms", "tab"])
        sizes = Counter((row[u], row[t]) for row in reader if row[tab] == "1")
    return dict(sorted(Counter(sizes.values()).items()))


def grouped(frame):
    return frame.groupby(["user_id", "time_ms"], sort=True).size()


def describe(frame, groups):
    redundant = frame.duplicated(["user_id", "time_ms", "video_id"])
    return {
        "events": len(frame),
        "viewers": int(frame.user_id.nunique()),
        "groups": len(groups),
        "singleton_events": int((groups == 1).sum()),
        "group_sizes": {
            int(k): int(v) for k, v in groups.value_counts().sort_index().items()
        },
        "extra_rows_with_repeated_video": int(redundant.sum()),
        "groups_with_repeated_video": len(grouped(frame.loc[redundant])),
        "aligned_events": {
            name: int((frame.time_ms % unit == 0).sum())
            for name, unit in [("second", 1000), ("minute", 60000), ("hour", 3600000)]
        },
    }


def links(groups):
    counts = groups.to_numpy()
    uid, ts = (
        groups.index.get_level_values(k).to_numpy() for k in ("user_id", "time_ms")
    )
    same = uid[1:] == uid[:-1]
    gaps = np.diff(ts)
    ok = same & (gaps > 0) & (gaps <= GAP)
    result = {
        "adjacent": int(same.sum()),
        "within_30min": int(ok.sum()),
        "outside_30min": int((same & ~ok).sum()),
    }
    for i, left in enumerate(("single", "multiple")):
        for j, right in enumerate(("single", "multiple")):
            result[left + "_to_" + right] = int(
                (ok & ((counts[:-1] > 1) == i) & ((counts[1:] > 1) == j)).sum()
            )
    return result


def verify_order(frame, groups):
    # Reverse the rows of each tied group, leaving its clock and viewer unchanged.
    backwards = frame.iloc[::-1].sort_values(["user_id", "time_ms"], kind="stable")
    if not grouped(backwards).equals(groups):
        raise ValueError("Within-tie reversal changed group counts")
    # Supply inert fields for the existing selector. It uses only viewer and time
    # to build its pair mask. No feedback or creator metadata needs to be loaded.
    items = prepare(
        backwards.assign(
            author_id=0,
            play_time_ms=0,
            duration_ms=0,
            is_like=0,
            is_forward=0,
            is_hate=0,
        )
    )
    actual = int(items.pair.sum())
    if actual != links(groups)["single_to_single"]:
        raise ValueError("Singleton count disagrees with the item rule")
    return actual


def run(first, archive=None, star=None):
    with first.open("rb") as stream:
        sha = digest(stream)
    if sha != STUDY_SHA:
        raise ValueError("Use the pinned study CSV as the reference")
    data = read_csv(first)
    if len(data) != FIRST_ROWS or data.time_ms.ge(STOP).any():
        raise ValueError("Unexpected first log")
    out = {"study_csv_sha256": sha, "release_verified": False}
    if archive:
        official_sha, official = release(archive)
        out["official"] = {
            "archive_md5": RELEASE_MD5,
            "csv_sha256": official_sha,
            "identical_csv": official_sha == sha,
            **compare(data, official),
        }
        out["release_verified"] = official_sha == sha
        del official
    if star:
        out["star"] = compare(data, converted(star))
    selected = data.loc[data.tab.eq(1)]
    all_groups = grouped(selected)
    out["first_log_tab_1"] = describe(selected, all_groups)
    if text_histogram(first) != out["first_log_tab_1"]["group_sizes"]:
        raise ValueError("Raw timestamp strings and int64 counts disagree")
    out["raw_text_histogram_matches"] = True
    study = selected.loc[selected.time_ms.ge(START)]
    study_groups = grouped(study)
    out["study_window_tab_1"] = describe(study, study_groups)
    out["group_links"] = links(study_groups)
    out["published_rule_pairs"] = verify_order(study, study_groups)
    out["reversal_invariant"] = True
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=Path, help="Study mirror first-log CSV")
    p.add_argument("--archive", type=Path, help="Publisher's KuaiRand-1K.tar.gz")
    p.add_argument("--star", type=Path, help="Optional KuaiRand-Star 1K events parquet")
    args = p.parse_args()
    if args.first is None:
        if args.archive is None or args.star is not None:
            p.error("Pass --archive alone or specify --first for the full audit")
        print(json.dumps(archive_check(args.archive), indent=2))
    else:
        print(json.dumps(run(args.first, args.archive, args.star), indent=2))


if __name__ == "__main__":
    main()
