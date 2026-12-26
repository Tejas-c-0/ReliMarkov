"""Two separate commands for the inner selection record and locked validation."""

import argparse
import json
import platform
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

from .events import END, TRAIN_END, VALID_START, transition_rows
from .model import ReliMarkov
from .study_data import INNER_END, load_stage
from .tag_ranking import BOOT_SEED, SEEDS, Queries, TagFit, report, score_all, select

PROTOCOL = "7f2e845c935c897297ab031327d128120680d401"


def runtime():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def inner_run(root, meta):
    fit, score, bundles, flow = load_stage(root, meta, inner=True)
    model = TagFit(fit, bundles, INNER_END)
    return {
        "protocol": PROTOCOL,
        "runtime": runtime(),
        "shuffle_seeds": [min(SEEDS), max(SEEDS)],
        "bootstrap_seed": BOOT_SEED,
        "flow": flow,
        "fit_tags": len(model.vocab),
        **select(model, Queries.from_events(score)),
    }


def check_lock(lock):
    if (
        lock["protocol"] != PROTOCOL
        or lock["bootstrap_seed"] != BOOT_SEED
        or lock["shuffle_seeds"] != [min(SEEDS), max(SEEDS)]
    ):
        raise ValueError("Protocol mismatch")
    if lock["runtime"] != runtime():
        raise ValueError("Software changed since selection")
    previous = {}
    for name, n in (("A", 3), ("B", 16), ("C", 5)):
        records = [r for r in lock["inner_scores"] if r["stage"] == name]
        if len(records) != n or any(
            not previous.items() <= r["settings"].items() for r in records
        ):
            raise ValueError("Incomplete or inconsistent selection record")
        previous = min(
            records,
            key=lambda r: (-r["equal_viewer"]["mrr"], r["equal_viewer"]["log_loss"]),
        )["settings"]
    if previous != lock["parameters"]:
        raise ValueError("Weights disagree with inner selection")


def hit_change(full, ablated):
    gained = int((full & ~ablated).sum())
    lost = int((~full & ablated).sum())
    if int(full.sum()) - int(ablated.sum()) != gained - lost:
        raise ValueError("Hit changes do not reconcile")
    return {
        "queries": len(full),
        "full": int(full.sum()),
        "ablated": int(ablated.sum()),
        "both": int((full & ablated).sum()),
        "gained": gained,
        "lost": lost,
        "neither": int((~full & ~ablated).sum()),
    }


def creator_check(model, pairs, cohorts):
    # Shallow copies share immutable fit statistics and both prefix caches.
    direct_only = copy(model)
    direct_only.authors = {}
    history = copy(direct_only)
    history.items = {}
    hits = []
    for r in pairs.itertuples(index=False):
        top = []
        for view in (model, direct_only, history):
            creators, _, _ = view.rank_both(r.user, r.source, r.author, r.state, k=20)
            top.append({c for c, _ in creators})
        hits.append([r.target_author in candidates for candidates in top])
    hits = np.asarray(hits, dtype=bool)
    return {
        name: {
            label: hit_change(hits[mask, 0], hits[mask, i])
            for i, label in enumerate(
                ("remove_creator_row", "remove_both_rows"), start=1
            )
        }
        for name, mask in cohorts.items()
    }


def validate(root, meta, lock):
    check_lock(lock)
    fit, score, bundles, flow = load_stage(root, meta, inner=False)
    pairs = transition_rows(score, VALID_START, END)
    queries = Queries.from_events(score)
    users, sizes = np.unique(queries.users, return_counts=True)
    if (
        int(fit.pair.sum()),
        len(pairs),
        len(users),
        int(sizes.max()),
        int((sizes == 633).sum()),
    ) != (17842, 2907, 458, 633, 1):
        raise ValueError("Outer denominator mismatch")
    if not np.array_equal(pairs.user.to_numpy(), queries.users):
        raise ValueError("Viewer alignment failure")
    cohorts = {
        "full": np.ones(len(pairs), dtype=bool),
        "without_633": queries.users != users[sizes.argmax()],
    }
    model = TagFit(fit, bundles, TRAIN_END)
    print("Scoring A–D using frozen weights", flush=True)
    scores, controls = score_all(model, queries, lock["parameters"])
    tags = {
        name: report(model, queries, scores, controls, mask)
        for name, mask in cohorts.items()
    }
    k = len(model.vocab)
    del model, score, bundles
    print("Checking paired creator hits", flush=True)
    creator = ReliMarkov().fit(fit)
    return {
        "protocol": PROTOCOL,
        "runtime": runtime(),
        "parameters": lock["parameters"],
        "flow": flow,
        "fit_tags": k,
        "tag_ranking": tags,
        "creator_top20": creator_check(creator, pairs, cohorts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "validate"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = args.data / "item_features_mapped.csv"
    lock_path = args.out / "tag-selection.json"
    selecting = args.stage == "select"
    path = lock_path if selecting else args.out / "tag-validation.json"
    if path.exists():
        parser.error("Output already exists. Preserve the original study records.")
    print("Preparing chronological windows", flush=True)
    if selecting:
        result = inner_run(args.data, meta)
    else:
        result = validate(
            args.data, meta, json.loads(lock_path.read_text(encoding="utf8"))
        )
    with path.open("x", encoding="utf8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
