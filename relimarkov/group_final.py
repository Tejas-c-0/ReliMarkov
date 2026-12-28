"""Single fixed evaluation of protocol 3. No fitting choices or development calls."""

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import group_mixture as frozen
from . import group_study as original
from .events import DAY, END, LOGS, START
from .group_tags import Study, make_groups

FREEZE = "826089259070a7b2949334ab78172b40eeeff98f"
LOCK = "090ef1d6895b5df9355aa19c18d879abec41e790806bd35b71f3bfa3d23928d0"
PROTOCOL_HASH = "53945e4f2678c751938bfd11477090c79a2bc5ee33a5c4535f0c08e023beec55"
STOP = END + 5 * DAY
PINS = {
    **original.PINS,
    LOGS[1]: "548daf771e54e2b73086cc8e7c6f56787d44421f5026c2100421810e47ae9dd4",
}
COLUMNS = ["time_ms", "user_id", "video_id", "tab"]


def verify(root):
    docs = Path(__file__).resolve().parents[1] / "docs"
    path = docs / "results" / "mixture-weights.json"
    if (
        original.sha256(path) != LOCK
        or original.sha256(docs / "group-tag-protocol.md") != PROTOCOL_HASH
    ):
        raise ValueError("Protocol or weight file does not match the freeze")
    lock = json.loads(path.read_text(encoding="utf-8"))
    for name, expected in lock["source_sha256"].items():
        if original.sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Changed source file: {name}")
    if (
        lock["protocol_commit"] != frozen.PROTOCOL
        or lock["weights"] != {**asdict(frozen.FIXED), "lambda": 0.20}
        or lock["inputs_sha256"] != original.PINS
    ):
        raise ValueError("Frozen configuration mismatch")
    for name, expected in PINS.items():
        resource = root / name
        if resource.is_symlink() or original.sha256(resource) != expected:
            raise ValueError(f"Unrecognized input: {name}")
    return lock


def window(path):
    """Reject out-of-scope records by timestamp before parsing IDs and tab."""
    t = pd.read_csv(
        path, usecols=["time_ms"], dtype="int64", skip_blank_lines=False
    ).time_ms
    in_range = t.ge(START) & t.lt(STOP)
    skip = np.flatnonzero(~in_range.to_numpy()) + 1
    stats = {
        "raw": len(t),
        "before_start": int(t.lt(START).sum()),
        "after_end": int(t.ge(STOP).sum()),
        "in_window": int(in_range.sum()),
    }
    del t, in_range
    parsed = 0
    pieces = []
    for chunk in pd.read_csv(
        path,
        skiprows=skip,
        usecols=COLUMNS,
        dtype="int64",
        chunksize=200_000,
        skip_blank_lines=False,
    ):
        if not chunk.time_ms.between(START, STOP - 1).all():
            raise ValueError("Timestamp scan disagrees with event window")
        parsed += len(chunk)
        pieces.append(chunk.loc[chunk.tab.eq(1)].copy())
    if parsed != stats["in_window"]:
        raise ValueError("Timestamp scan disagrees with row count")
    rows = pd.concat(pieces, ignore_index=True)
    stats["tab_1"] = len(rows)
    return rows, stats


def prepare(root):
    frames = []
    counts = {}
    for name in LOGS:
        rows, counts[name] = window(root / name)
        frames.append(rows)
    data = pd.concat(frames, ignore_index=True)
    del frames, rows
    need = pd.Index(data.video_id.unique())
    with pd.read_csv(
        root / original.META,
        usecols=["video_id", "tag"],
        dtype={"tag": str},
        keep_default_na=False,
        chunksize=200_000,
    ) as chunks:
        metadata = pd.concat(
            [chunk.loc[chunk.video_id.isin(need)] for chunk in chunks],
            ignore_index=True,
        )
    fit_mask = data.time_ms.lt(END)
    counts["fit_events"] = int(fit_mask.sum())
    counts["test_events"] = int((~fit_mask).sum())
    fit = make_groups(data.loc[fit_mask], metadata, START, END)
    score = make_groups(data.loc[~fit_mask], metadata, END, STOP)
    del data, metadata
    return Study(fit, score), counts


def run(root, out):
    if out.exists():
        raise FileExistsError(out)
    lock = verify(root)
    print("Verified protocol, model, weights and pinned inputs", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    study, counts = prepare(root)
    record = {
        "protocol_commit": lock["protocol_commit"],
        "model_commit": FREEZE,
        "protocol_sha256": PROTOCOL_HASH,
        "weight_file_sha256": LOCK,
        "runner_sha256": original.sha256(Path(__file__)),
        "inputs_sha256": PINS,
        "weights": lock["weights"],
        "seeds": lock["seeds"],
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "fit": "2022-04-08 through 2022-05-03 UTC+8",
        "test": "2022-05-04 through 2022-05-08 UTC+8",
        "events": counts,
        "counts": study.counts,
    }
    original.write_new(out / "manifest.json", record)
    print("Rebuilt pre-test counts. Evaluating frozen models once", flush=True)
    results = frozen.evaluate_fixed(study, lock["weights"]["lambda"])
    changed = results["shuffle"]["changed_vectors"]
    decision = frozen.final_success(results["primary"], changed)
    original.write_new(
        out / "group-final.json",
        {
            **record,
            **results,
            "informative_shuffle": bool(changed),
            "minimum_estimate": original.MARGIN,
            "minimum_lower_endpoint_exclusive": 0,
            "success": decision,
        },
    )
    print("Final aggregate saved", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    run(args.data, args.out)


if __name__ == "__main__":
    main()
