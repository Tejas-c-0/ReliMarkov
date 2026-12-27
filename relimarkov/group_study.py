"""Development only. This command has no final-test input or evaluation mode."""

import argparse
import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .events import DAY, LOGS, START
from .group_tags import Shuffle, Study, make_groups, transitions, viewer, with_previous

PROTOCOL = "e58d14e8e43bca972cdbdc4c48efbed68a337063"
CUT = START + 9 * DAY
STOP = START + 14 * DAY
META = "item_features_mapped.csv"
PINS = {
    LOGS[0]: "355355897a84baa4df26b78b0271bb9a27b127a39cd7aa4a898cf86db0bc1810",
    META: "ae0108559e182825643c04a9d46a31eb1fdeb609e47f5c464ee689b8d1ff107c",
}
SEEDS = range(31000, 31050)
BOOTSTRAP = 42021
ROUNDS = 10000
MARGIN = 0.010


@dataclass(frozen=True)
class Weights:
    half_life_days: int
    viewer_mass: int
    transition_mass: int


def sha256(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def development(root):
    """Only two fixed file names and digests are permitted. No directory scan."""
    for name, expected in PINS.items():
        path = root / name
        if path.is_symlink() or sha256(path) != expected:
            raise ValueError(f"Unrecognized development file: {name}")
    data = pd.read_csv(
        root / LOGS[0], usecols=["user_id", "time_ms", "video_id", "tab"], dtype="int64"
    )
    if data.time_ms.ge(STOP).any():
        raise ValueError("Post-development timestamp in first log")
    data = data.loc[data.time_ms.ge(START) & data.tab.eq(1)]
    need = pd.Index(data.video_id.unique())
    with pd.read_csv(
        root / META,
        usecols=["video_id", "tag"],
        dtype={"tag": str},
        keep_default_na=False,
        chunksize=200_000,
    ) as chunks:
        metadata = pd.concat(
            [chunk.loc[chunk.video_id.isin(need)] for chunk in chunks],
            ignore_index=True,
        )
    fit = make_groups(data.loc[data.time_ms < CUT], metadata, START, CUT)
    score = make_groups(data.loc[data.time_ms >= CUT], metadata, CUT, STOP)
    return Study(fit, score)


def select(study):
    """Fixed grid, macro NDCG and first exact tie. D never participates."""
    b_rows = []
    for h in (1, 3, 7, 14):
        mass = study.history(h)
        for b in (1, 10, 100, 1000):
            value = study.objective(viewer(mass, study.prior, b))
            b_rows.append({"half_life_days": h, "viewer_mass": b, "ndcg5": value})
    best = max(b_rows, key=lambda r: r["ndcg5"])
    h, b = best["half_life_days"], best["viewer_mass"]
    base = viewer(study.history(h), study.prior, b)
    c_rows = []
    for c in (1, 10, 100, 1000, 10000):
        value = study.objective(with_previous(study.queries, base, study.matrix, c))
        c_rows.append({"transition_mass": c, "ndcg5": value})
    c = max(c_rows, key=lambda r: r["ndcg5"])["transition_mass"]
    return Weights(h, b, c), {"B": b_rows, "C": c_rows}


def paired(by_viewer, rounds=ROUNDS):
    """Two paired contrasts, equal viewer weight and common resampling draws."""
    deltas = np.column_stack([by_viewer["C"] - by_viewer[key] for key in ("B", "D")])
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP))
    n = len(deltas)
    draws = []
    for offset in range(0, rounds, 200):
        ids = rng.integers(n, size=(min(rounds - offset, 200), n))
        draws.append(deltas[ids].mean(axis=1))
    bounds = np.quantile(np.vstack(draws), [0.025, 0.975], axis=0, method="linear")
    return {
        key: {"estimate": float(deltas[:, i].mean()), "ci95": bounds[:, i].tolist()}
        for i, key in enumerate(("C-B", "C-D"))
    }


def final_success(contrasts, changed):
    """Final rule for synthetic tests. Never called by the development command."""
    return changed > 0 and all(
        contrasts[key]["estimate"] >= MARGIN and contrasts[key]["ci95"][0] > 0
        for key in ("C-B", "C-D")
    )


def evaluate_fixed(study, weights, seeds=SEEDS):
    base = viewer(
        study.history(weights.half_life_days), study.prior, weights.viewer_mass
    )

    def scores(matrix):
        return study.ndcg(
            with_previous(study.queries, base, matrix, weights.transition_mass)
        )

    by_viewer = {
        "A": study.per_viewer(study.ndcg(np.broadcast_to(study.prior, base.shape))),
        "B": study.per_viewer(study.ndcg(base)),
        "C": study.per_viewer(scores(study.matrix)),
    }
    control = Shuffle(study.fit)
    totals = np.zeros(int(study.keep.sum()))
    moved = changed = 0
    seed_scores = []
    for seed in seeds:
        order, m, v = control.draw(seed)
        moved += m
        changed += v
        values = scores(transitions(study.fit, order))
        totals += values
        seed_scores.append(float(study.per_viewer(values).mean()))
    by_viewer["D"] = study.per_viewer(totals / len(seeds))
    denom = len(control.slots) * len(seeds)
    return {
        "equal_viewer_ndcg5": {k: float(v.mean()) for k, v in by_viewer.items()},
        "paired": paired(by_viewer),
        "shuffle": {
            "participating_tagged_positions": len(control.slots),
            "draws": len(seeds),
            "moved_fraction": moved / denom if denom else None,
            "changed_fraction": changed / denom if denom else None,
            "changed_vectors": changed,
            "seed_ndcg5": seed_scores,
        },
    }


def write_new(path, obj):
    payload = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Folder with pinned first log and mapped metadata",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    print("Preparing April 8–21 only", flush=True)
    study = development(args.data)
    print("Selecting B and C on April 17–21", flush=True)
    weights, grid = select(study)
    lock = args.out / "group-weights.json"
    write_new(
        lock,
        {
            "protocol_commit": PROTOCOL,
            "status": "development only, final test locked",
            "fit": "2022-04-08 through 2022-04-16 UTC+8",
            "selection": "2022-04-17 through 2022-04-21 UTC+8",
            "weights": asdict(weights),
            "inputs_sha256": PINS,
            "development_counts": study.counts,
            "source_sha256": {
                f: sha256(Path(__file__).with_name(f))
                for f in ("group_tags.py", "group_study.py", "events.py", "sparsity.py")
            },
            "seeds": {
                "shuffle_first": min(SEEDS),
                "shuffle_last": max(SEEDS),
                "bootstrap": BOOTSTRAP,
                "resamples": ROUNDS,
            },
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "selection_grid": grid,
        },
    )
    print("Weights frozen. Checking all four methods on development only", flush=True)
    write_new(
        args.out / "group-development.json",
        {
            "status": "exploratory selection period only, no final decision",
            "weight_file_sha256": sha256(lock),
            **evaluate_fixed(study, weights),
        },
    )
    print("Development complete. No later log opened.", flush=True)


if __name__ == "__main__":
    main()
