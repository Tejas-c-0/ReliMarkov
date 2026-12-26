"""CLI for a generated demonstration or a local KuaiRand-1K study."""

import argparse
import json
import platform
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .demo import example
from .evaluate import describe, evaluate
from .events import END, GAP, START, TRAIN_END, VALID_START, read_kuairand


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--demo", action="store_true", help="Run a deterministic, generated example"
    )
    source.add_argument(
        "--data",
        type=Path,
        help="Folder of KuaiRand-1K standard log and basic feature CSVs",
    )
    parser.add_argument(
        "--metadata", type=Path, help="Optional alternate video_id,author_id CSV"
    )
    parser.add_argument("--tab", type=int, default=1, choices=range(15))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    label = (
        "SYNTHETIC DEMO" if args.demo else f"KuaiRand-1K standard logs, tab {args.tab}"
    )
    print(label, flush=True)
    raw = example() if args.demo else read_kuairand(args.data, args.tab, args.metadata)
    result, sample = evaluate(raw, lambda s: print(s, flush=True))
    result.update(
        dataset=label,
        version=__version__,
        metadata_source="generated"
        if args.demo
        else ("alternate" if args.metadata else "standard"),
        seed=42,
        environment={
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        window_ms={
            "train_start": START,
            "train_end_exclusive": TRAIN_END,
            "validation_start": VALID_START,
            "validation_end_exclusive": END,
            "max_gap": GAP,
        },
    )
    summary = describe(result, label)
    tag = "demo" if args.demo else "kuairand"
    folder = args.out / (tag + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "summary.txt").write_text(summary, encoding="utf8")
    for name, value in [("metrics", result), ("example_prediction", sample)]:
        (folder / (name + ".json")).write_text(
            json.dumps(value, indent=2, allow_nan=False), encoding="utf8"
        )
    with zipfile.ZipFile(
        folder / (tag + "_aggregates.zip"), "x", zipfile.ZIP_DEFLATED
    ) as z:
        for name in ["summary.txt", "metrics.json"]:
            z.write(folder / name, name)
    print("\n" + summary)
    print(f"Saved in {folder.resolve()}")


if __name__ == "__main__":
    main()
