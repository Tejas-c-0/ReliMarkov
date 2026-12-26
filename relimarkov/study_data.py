"""Time-gated study input and pair accounting. No fitted statistics here."""

from pathlib import Path

import numpy as np
import pandas as pd

from .events import DAY, END, FIELDS, GAP, LOGS, START, TRAIN_END, VALID_START, prepare
from .sparsity import parse_tags

INNER_END = START + 16 * DAY
INNER_VALID = INNER_END + DAY


def read_window(root, end):
    """Use timestamps alone to select lines before loading any outcomes."""
    if end not in (TRAIN_END, END):
        raise ValueError("Invalid study boundary")
    for name in LOGS:
        path = Path(root) / name
        times = pd.read_csv(path, usecols=["time_ms"], skip_blank_lines=False).time_ms
        keep = times.ge(START) & times.lt(end)
        expected = int(keep.sum())
        skip = np.flatnonzero(~keep.to_numpy()) + 1
        del times, keep
        seen = 0
        with pd.read_csv(
            path,
            usecols=FIELDS + ["tab"],
            skiprows=skip,
            skip_blank_lines=False,
            chunksize=200_000,
        ) as chunks:
            for frame in chunks:
                if not frame.time_ms.between(START, end - 1).all():
                    raise ValueError("CSV gate failed")
                seen += len(frame)
                yield frame
        if seen != expected:
            raise ValueError("CSV line count mismatch")


def inputs(root, metadata, end):
    """Return stable event IDs and compact codes for distinct whole tag sets."""
    tabs, events = [], []
    offset = 0
    for part in read_window(root, end):
        part.index = pd.RangeIndex(offset, offset + len(part))
        offset += len(part)
        tabs.append(part[["user_id", "time_ms", "tab"]].copy())
        events.append(part.loc[part.tab.eq(1), FIELDS].copy())
    all_tabs = pd.concat(tabs)
    data = pd.concat(events)
    del tabs, events
    needed = pd.Index(data.video_id.unique())
    pieces = []
    with pd.read_csv(
        metadata,
        usecols=["video_id", "author_id", "tag"],
        dtype={"tag": str},
        keep_default_na=False,
        chunksize=250_000,
    ) as chunks:
        for part in chunks:
            pieces.append(part.loc[part.video_id.isin(needed)].copy())
    meta = pd.concat(pieces, ignore_index=True)
    del pieces
    # Codes compress the static lookup only. Vocabulary and counts come from fit rows.
    mapping = {s: tuple(sorted(parse_tags(s) - {0})) for s in meta.tag.unique()}
    meta["tag"] = meta.tag.map(mapping)
    meta = meta.drop_duplicates().set_index("video_id", verify_integrity=True)
    index = meta.index.get_indexer(data.video_id)
    if (index < 0).any():
        raise ValueError("Missing metadata")
    codes, bundles = pd.factorize(meta.tag, sort=True)
    data["bundle"] = codes[index].astype(np.int32)
    data["author_id"] = meta.author_id.to_numpy()[index]
    return all_tabs, data, list(bundles)


def step(before, removed, added=0):
    return {
        "before": int(before),
        "removed": int(removed),
        "added": int(added),
        "net_removed": int(removed - added),
        "remaining": int(before - removed + added),
    }


def window(all_tabs, events, start, score_start, end):
    """The original positional line ID identifies the same row across both feeds."""
    if not START <= start <= score_start < end <= END:
        raise ValueError("Window exceeds study bounds")
    rows = all_tabs.loc[all_tabs.time_ms.between(start, end - 1)].sort_values(
        ["user_id", "time_ms"], kind="stable"
    )
    users, times, tabs = (rows[k].to_numpy() for k in ("user_id", "time_ms", "tab"))
    positions = np.flatnonzero(tabs == 1)
    # Both endpoints must survive, otherwise an old slot disappears. A new
    # neighbor after filtering counts as an addition, even if rejected later.
    original = (users[1:] == users[:-1]) & (times[1:] >= score_start)
    kept = original & (tabs[1:] == 1) & (tabs[:-1] == 1)
    ts, us = times[positions], users[positions]
    candidates = (us[1:] == us[:-1]) & (ts[1:] >= score_start)
    tab = step(
        original.sum(), original.sum() - kept.sum(), candidates.sum() - kept.sum()
    )
    ids = rows.index.to_numpy()[positions]
    del rows, original, kept, users, times, tabs, positions
    ties = (us[1:] == us[:-1]) & (ts[1:] == ts[:-1])
    unique = ~(np.r_[ties, False] | np.r_[False, ties])
    untied = candidates & unique[:-1] & unique[1:]
    gap = np.diff(ts)
    eligible = untied & (gap > 0) & (gap <= GAP)
    flow = {
        "tab_1": tab,
        "timestamp_ties": step(candidates.sum(), candidates.sum() - untied.sum()),
        "gap": step(untied.sum(), untied.sum() - eligible.sum()),
    }
    ordered = events.loc[ids]
    frame = prepare(ordered)
    frame["bundle"] = ordered.bundle.to_numpy()
    chosen = (frame.pair & frame.time_ms.ge(score_start)).to_numpy()
    if (
        not np.array_equal(frame.user_id.to_numpy(), us)
        or not np.array_equal(frame.time_ms.to_numpy(), ts)
        or not np.array_equal(frame.video_id.to_numpy(), ordered.video_id.to_numpy())
        or not np.array_equal(np.flatnonzero(chosen), np.flatnonzero(eligible) + 1)
    ):
        raise ValueError("Pair identities do not reconcile")
    frame["pair"] = chosen
    return frame, flow


def load_stage(root, metadata, *, inner):
    cutoff, first, end = (
        (INNER_END, INNER_VALID, TRAIN_END) if inner else (TRAIN_END, VALID_START, END)
    )
    tabs, events, bundles = inputs(root, metadata, end)
    fit, fit_flow = window(tabs, events, START, START, cutoff)
    score, score_flow = window(tabs, events, cutoff, first, end)
    return fit, score, bundles, {"fit": fit_flow, "scoring": score_flow}
