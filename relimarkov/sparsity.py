"""Audit next-exposure support in training without fitting or ranking anything."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from .evaluate import user_interval
from .events import (
    END,
    META,
    START,
    TRAIN_END,
    VALID_START,
    prepare,
    read_kuairand,
    transition_rows,
)

LEVELS = (
    ("video", "video"),
    ("creator", "creator"),
    ("tag", "tag"),
    ("video", "creator"),  # The most specific transition in ReliMarkov 2.1
    ("tag", "creator"),
    ("tag", "video"),
)


def parse_tags(value):
    """Allow multiple tags per item. Keep zero until the mapping policy is applied."""
    labels = set()
    for token in value.split(","):
        token = token.strip()
        if token.lower() in {"", "nan", "none", "null", "-1"}:
            continue
        if not token.isdecimal():
            raise ValueError(f"Invalid tag ID {token!r}")
        labels.add(int(token))
    return frozenset(labels)


def load_tags(path, needed):
    result = {}
    with pd.read_csv(
        path,
        usecols=["video_id", "tag"],
        dtype={"tag": str},
        keep_default_na=False,
        chunksize=200_000,
    ) as chunks:
        for part in chunks:
            selected = part.loc[part.video_id.isin(needed), ["video_id", "tag"]]
            for video, value in selected.itertuples(index=False, name=None):
                labels = parse_tags(value)
                if result.setdefault(video, labels) != labels:
                    raise ValueError("Inconsistent video tags")
    if needed.difference(result):
        raise ValueError("Metadata missing for one or more transition videos")
    return result


def labels(row, level, tags, source):
    video = row.source if source else row.target
    if level == "tag":
        return tags[video]
    if level == "video":
        return (video,)
    if level == "creator":
        return (row.author if source else row.target_author,)
    raise ValueError(f"Unknown level {level}")


def history_group(count):
    if not count:
        return "0"
    if count < 10:
        return "1-9"
    if count < 100:
        return "10-99"
    return "100+"


def support(train, valid, tags, src, dst, by_state):
    """Count each validation event once, even if several tag pairs match."""
    # For every training edge store its sole viewer or None if shared by viewers.
    edges = defaultdict(dict)
    for row in train:
        state = row.state if by_state else None
        for x in labels(row, src, tags, True):
            for y in labels(row, dst, tags, False):
                evidence = edges[x, state]
                if evidence.setdefault(y, row.user) != row.user:
                    evidence[y] = None

    # Bit i represents the whole i-th target. Union deduplicates multi-tag matches.
    target_mask, viewer_mask = defaultdict(int), defaultdict(int)
    for i, row in enumerate(valid):
        viewer_mask[row.user] |= 1 << i
        for y in labels(row, dst, tags, False):
            target_mask[y] |= 1 << i
    reachable = {}
    for key, destinations in edges.items():
        mask = 0
        for y in destinations:
            mask |= target_mask.get(y, 0)
        reachable[key] = mask

    size = len(valid)
    counts = Counter(r.user for r in train)
    matches, any_users = Counter(), set()
    groups = defaultdict(Counter)
    any_row = other = global_pairs = 0
    expected, differences = [], []
    for i, row in enumerate(valid):
        keys = [
            (x, row.state if by_state else None) for x in labels(row, src, tags, True)
        ]
        active = [key for key in keys if key in edges]
        mask = 0
        for key in active:
            mask |= reachable[key]
        hit = bool(mask & (1 << i))
        any_row += bool(active)
        if active:
            any_users.add(row.user)
        if hit:
            matches[row.user] += 1
            other += any(
                y in edges[key] and edges[key][y] != row.user
                for key in active
                for y in labels(row, dst, tags, False)
            )
        global_pairs += mask.bit_count()
        viewer = viewer_mask[row.user]
        chance = (mask & viewer).bit_count() / viewer.bit_count()
        expected.append(chance)
        differences.append(int(hit) - chance)
        group = groups[history_group(counts[row.user])]
        group.update(
            queries=1,
            any=int(bool(active)),
            correct=int(hit),
            expected_correct_within_viewer_shuffle=chance,
        )

    # Exact expected match counts over uniform permutations, including fixed points.
    within = sum(expected)
    correct = sum(matches.values())
    return {
        "training_edges": sum(map(len, edges.values())),
        "any": any_row,
        "any_rate": any_row / size,
        "users_with_any": len(any_users),
        "correct": correct,
        "correct_rate": correct / size,
        "users_with_correct": len(matches),
        "correct_supported_by_another_viewer": other,
        "most_correct_from_one_viewer": max(matches.values(), default=0),
        "expected_correct_global_shuffle": global_pairs / size,
        "expected_correct_within_viewer_shuffle": within,
        "excess_rate_over_within_viewer_shuffle": (correct - within) / size,
        "excess_rate_user_bootstrap_95": user_interval(
            [r.user for r in valid], differences
        ),
        "by_viewer_training_pairs": dict(groups),
    }


def audit(train, valid, tags, *, exclude_zero):
    if not len(train) or not len(valid):
        raise ValueError("Both windows need at least one transition")
    train = list(train.itertuples(index=False))
    valid = list(valid.itertuples(index=False))
    used = {v: t - {0} for v, t in tags.items()} if exclude_zero else tags
    history = Counter(row.user for row in train)
    viewers = Counter(row.user for row in valid)
    report = {
        "dataset": "KuaiRand-1K standard logs, tab 1",
        "target": "next logged exposure in an eligible ordered pair",
        "training_pairs": len(train),
        "queries": len(valid),
        "users": len(viewers),
        "users_by_training_pairs": dict(
            Counter(history_group(history[u]) for u in viewers)
        ),
        "single_query_users": sum(n == 1 for n in viewers.values()),
        "largest_user_queries": max(viewers.values()),
        "exclude_zero_tag": exclude_zero,
        "training_tag_count": len(
            {t for r in train for v in (r.source, r.target) for t in used[v]}
        ),
    }
    for key, rows in (("training", train), ("validation", valid)):
        report[key + "_missing_tags"] = {
            "source": sum(not used[r.source] for r in rows),
            "target": sum(not used[r.target] for r in rows),
            "either": sum(not used[r.source] or not used[r.target] for r in rows),
        }
    for mode, by_state in (("same_watch_state", True), ("ignore_watch_state", False)):
        report[mode] = {
            f"{src}_to_{dst}": support(train, valid, used, src, dst, by_state)
            for src, dst in LEVELS
        }
    if exclude_zero:
        report["zero_as_tag_sensitivity"] = {}
        for src, dst in LEVELS:
            if src == "tag":
                full = support(train, valid, tags, src, dst, True)
                report["zero_as_tag_sensitivity"][f"{src}_to_{dst}"] = {
                    k: full[k] for k in ("any", "correct")
                }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, help="CSV with video_id,author_id,tag")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--exclude-zero-tag",
        action=argparse.BooleanOptionalAction,
        help="Defaults to true for item_features_mapped.csv only",
    )
    args = parser.parse_args()
    meta = args.metadata or args.data / META
    exclude = args.exclude_zero_tag
    if exclude is None:
        exclude = meta.name == "item_features_mapped.csv"
    raw = read_kuairand(args.data, metadata=meta)
    train = transition_rows(prepare(raw.loc[raw.time_ms < TRAIN_END]), START, TRAIN_END)
    valid = transition_rows(
        prepare(raw.loc[raw.time_ms >= TRAIN_END]), VALID_START, END
    )
    del raw
    needed = (
        set(train.source) | set(train.target) | set(valid.source) | set(valid.target)
    )
    print("Reading tags and measuring support", flush=True)
    result = audit(train, valid, load_tags(meta, needed), exclude_zero=exclude)
    folder = args.out / datetime.now().strftime("sparsity_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    output = folder / "sparsity.json"
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(f"{len(valid)} validation queries. Same source watch state")
    print(f"{'Transition':24} {'Any':>7} {'Correct':>9} {'Within-viewer shuffle':>23}")
    for name, row in result["same_watch_state"].items():
        print(
            f"{name:24} {row['any']:7} {row['correct']:9} {row['expected_correct_within_viewer_shuffle']:23.2f}"
        )
    print(f"Saved in {output.resolve()}")


if __name__ == "__main__":
    main()
