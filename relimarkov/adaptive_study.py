"""Two explicit stages. Calibrate first. Test only against the published lock."""

import argparse
import gc
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq

from . import adaptive as model
from . import group_study as original
from .group_tags import Study, make_groups

PROTOCOL = "684bb156009003e94deb4222cf6771d13297898b"
PROTOCOL_SHA = "898f6939546227b9b6461440d50c22bdc0d250a9d7bfd901b25ba4d4a0e11c4d"
PINS = {
    "big.parquet": "a289fec6b32f67ecbc05193343ca1f8c7af6ddb973ac1ae7983ca34b58cf0069",
    "categories.parquet": "89949ba83c682f9e0417991639ca4b37272431e9bfe6b28275ddde9f78b59bac",
}
HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"
SOURCES = (
    "adaptive.py",
    "adaptive_study.py",
    "group_tags.py",
    "group_study.py",
    "group_mixture.py",
    "events.py",
    "sparsity.py",
)
START, CUT, TEST, STOP = [
    pd.Timestamp(f"2020-{md}T00:00:00+08:00").value // 1_000_000
    for md in ("07-05", "08-02", "08-16", "09-06")
]


def fingerprint():
    if original.sha256(DOCS / "adaptive-protocol.md") != PROTOCOL_SHA:
        raise ValueError("Protocol differs from registration")
    return {
        "protocol": PROTOCOL,
        "protocol_sha256": PROTOCOL_SHA,
        "inputs": PINS,
        "kuairand_april": original.PINS,
        "sources": {name: original.sha256(HERE / name) for name in SOURCES},
        "grid": model.GRID.tolist(),
        "seeds": {"shuffle": list(model.SEEDS), "bootstrap": 42021, "draws": 10000},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
        },
    }


def categories(raw):
    values = json.loads(raw or "[]")
    if not isinstance(values, list) or not all(type(x) is int for x in values):
        raise ValueError("Malformed category list")
    return ",".join(str(x + 1) for x in sorted(set(values)) if x >= 0)


def load(root, final=False):
    for name, digest in PINS.items():
        path = root / name
        if path.is_symlink() or original.sha256(path) != digest:
            raise ValueError(f"Wrong input: {name}")
    cut, end = (TEST, STOP) if final else (CUT, TEST)
    # Mirror event_at is a timezone-naive UTC timestamp. Filter before collecting events.
    parquet = pq.ParquetFile(root / "big.parquet")
    clock = parquet.read(columns=["event_at"])["event_at"].to_pandas()
    invalid = int(clock.isna().sum())
    del clock
    part = pq.read_table(
        root / "big.parquet",
        columns=["user_id", "video_id", "event_at", "timestamp", "synthetic"],
        filters=[
            ("event_at", ">=", pd.Timestamp(START, unit="ms")),
            ("event_at", "<", pd.Timestamp(end, unit="ms")),
        ],
    )
    pieces = []
    invalid_in_window = 0
    for batch in part.to_batches(max_chunksize=200000):
        x = batch.to_pandas()
        if x.synthetic.any():
            raise ValueError("Unexpected synthetic observations")
        x = x.loc[x.user_id.astype("int64") % 5 == 0]
        raw = pd.to_numeric(x.timestamp, errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(raw)
        invalid_in_window += int((~valid).sum())
        ids = x.loc[valid, ["user_id", "video_id"]].astype("int64")
        times = np.rint(raw[valid] * 1000).astype("int64")
        mirror = x.event_at.to_numpy(dtype="datetime64[ms]").astype("int64")[valid]
        if not np.all((times >= START) & (times < end)) or not np.array_equal(
            times, mirror
        ):
            raise ValueError("Timestamp disagreement")
        pieces.append(ids.assign(time_ms=times, tab=1))
    events = pd.concat(pieces, ignore_index=True)
    counts = {
        "missing_mirror_clock_all_rows": invalid,
        "invalid_epoch_in_sample": invalid_in_window,
        "window_rows_before_sampling": part.num_rows,
        "sample_events": len(events),
    }
    del pieces, part
    meta = pd.read_parquet(root / "categories.parquet", columns=["video_id", "feat"])
    meta["video_id"] = meta.video_id.astype("int64")
    meta = meta.loc[meta.video_id.isin(events.video_id.unique())].copy()
    meta["tag"] = meta.feat.map(categories)
    mask = events.time_ms < cut
    counts["fit_events"] = int(mask.sum())
    counts["score_events"] = int((~mask).sum())
    fit = make_groups(events[mask], meta, START, cut)
    score = make_groups(events[~mask], meta, cut, end)
    del events, meta
    return Study(fit, score), counts


def calibrate(root, april):
    record = fingerprint()
    print("Learning the transfer table from the first KuaiRand log", flush=True)
    source = original.development(april)
    record["kuairand_counts"] = source.counts
    record["kuairand"] = model.Forecast(source).fit_policy()
    del source
    gc.collect()
    print("Calibrating on KuaiRec through August 15", flush=True)
    study, counts = load(root)
    record.update(
        {
            "kuairec_input": counts,
            "kuairec_counts": study.counts,
            "kuairec": model.Forecast(study).fit_policy(),
        }
    )
    return record


def verify_lock(path, digest):
    if original.sha256(path) != digest:
        raise ValueError("Calibration lock digest mismatch")
    record = json.loads(path.read_text(encoding="utf-8"))
    for key, value in fingerprint().items():
        if record.get(key) != value:
            raise ValueError(f"Frozen {key} mismatch")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["calibrate", "test"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--april", type=Path)
    parser.add_argument("--lock-sha256")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.stage == "calibrate":
        if not args.april or args.lock_sha256:
            parser.error("Calibration needs --april and no lock")
        args.out.mkdir(parents=True)
        lock = calibrate(args.data, args.april)
        path = args.out / "adaptive-weights.json"
        original.write_new(path, lock)
        print("Calibration lock", original.sha256(path))
    else:
        if args.april or not args.lock_sha256:
            parser.error("Test needs --lock-sha256 and no April input")
        lock = verify_lock(DOCS / "results/adaptive-weights.json", args.lock_sha256)
        args.out.mkdir(parents=True)
        print("Verified calibration. Rebuilding counts through August 15", flush=True)
        study, counts = load(args.data, True)
        manifest = {
            "protocol": PROTOCOL,
            "lock_sha256": args.lock_sha256,
            "fit": "2020-07-05 to 2020-08-15 UTC+8",
            "test": "2020-08-16 to 2020-09-05 UTC+8",
            "input": counts,
            "counts": study.counts,
        }
        original.write_new(args.out / "manifest.json", manifest)
        print("Scoring the fixed policies", flush=True)
        results = model.evaluate(study, lock)
        original.write_new(args.out / "adaptive-final.json", {**manifest, **results})
        print("Saved final aggregates")


if __name__ == "__main__":
    main()
