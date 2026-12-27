"""Protocol 3. One April selection, no final-test input or mode."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from . import group_study as original
from .group_tags import Shuffle, transitions, viewer, with_previous

PROTOCOL = "2edba0c5ed81bf4278b508ce4328b7fc21a5a5e3"
PREVIOUS = "65ef1583b117672b05c8e695ec55a14c53be7117"
GRID = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)
FIXED = original.Weights(3, 1, 10000)
LOCK_HASH = "16cf8550a32421d5eebf28a8d4aa077bab69e77d54f8092cfffe5c9fd5b41d43"
PRIMARY = ("C2-B", "C2-D2")


def pooled(source, matrix):
    """Normalize each supported transition row before mixing by source mass."""
    mass = matrix.sum(axis=1, keepdims=True)
    rows = np.divide(
        matrix, mass, out=np.zeros_like(matrix, dtype=float), where=mass > 0
    )
    support = source @ (mass > 0).astype(float)
    available = support[:, 0] > 0
    result = source @ rows
    np.divide(result, support, out=result, where=support > 0)
    return result, available


def blend(base, prediction, weight):
    if weight not in GRID:
        raise ValueError("Weight outside protocol 3 grid")
    if weight == 0:
        return base
    t, available = prediction
    mixed = (1 - weight) * base + weight * t
    mixed[~available] = base[~available]
    return mixed


def baseline(study):
    return viewer(study.history(FIXED.half_life_days), study.prior, FIXED.viewer_mass)


def select(study):
    """Select once on ordered links. Python max keeps the first exact tie."""
    base = baseline(study)
    prediction = pooled(study.queries, study.matrix)
    trials = [
        {"lambda": w, "ndcg5": study.objective(blend(base, prediction, w))}
        for w in GRID
    ]
    return max(trials, key=lambda trial: trial["ndcg5"])["lambda"], trials


def primary_intervals(by_viewer):
    # Reuse the exact paired draws and percentile arithmetic from protocol 2.
    pairs = original.paired(
        {"C": by_viewer["C2"], "B": by_viewer["B"], "D": by_viewer["D2"]}
    )
    return {"C2-B": pairs["C-B"], "C2-D2": pairs["C-D"]}


def final_success(primary, changed_vectors):
    """Reserved for a future approved test. Never called by this command."""
    return changed_vectors > 0 and all(
        primary[key]["estimate"] >= original.MARGIN and primary[key]["ci95"][0] > 0
        for key in PRIMARY
    )


def evaluate_fixed(study, weight, seeds=original.SEEDS):
    """Score all methods on identical pairs with shared D and D2 permutations."""
    base = baseline(study)
    history_scores = study.ndcg(base)

    def score_table(table):
        legacy = study.ndcg(
            with_previous(study.queries, base, table, FIXED.transition_mass)
        )
        prediction = pooled(study.queries, table)
        updated = study.ndcg(blend(base, prediction, weight))
        return legacy, updated, int((~prediction[1] & study.keep).sum())

    c, c2, fallback = score_table(study.matrix)
    control = Shuffle(study.fit)
    moved = changed = 0
    d_sum, d2_sum = np.zeros_like(c), np.zeros_like(c2)
    diagnostics = []
    for seed in seeds:
        order, m, v = control.draw(seed)
        moved += m
        changed += v
        d, d2, empty = score_table(transitions(study.fit, order))
        d_sum += d
        d2_sum += d2
        diagnostics.append(
            {
                "seed": seed,
                "D": float(study.per_viewer(d).mean()),
                "D2": float(study.per_viewer(d2).mean()),
                "D2_unavailable": empty,
            }
        )
    draws = len(seeds)
    total = len(control.slots) * draws
    # At zero every draw equals B. Avoid roundoff in its repeated average.
    by_viewer = {
        "A": study.per_viewer(study.ndcg(np.broadcast_to(study.prior, base.shape))),
        "B": study.per_viewer(history_scores),
        "C": study.per_viewer(c),
        "D": study.per_viewer(d_sum / draws),
        "C2": study.per_viewer(c2),
        "D2": study.per_viewer(d2_sum / draws if weight else history_scores),
    }
    return {
        "equal_viewer_ndcg5": {k: float(x.mean()) for k, x in by_viewer.items()},
        "primary": primary_intervals(by_viewer),
        "descriptive": original.paired(by_viewer),
        "C2_unavailable": fallback,
        "shuffle": {
            "participating_tagged_positions": len(control.slots),
            "draws": draws,
            "moved_fraction": moved / total if total else None,
            "changed_fraction": changed / total if total else None,
            "changed_vectors": changed,
            "by_seed": diagnostics,
        },
    }


def verify_previous(folder):
    """Use the prior freeze as a reproducibility check, never as fitted counts."""
    lock = folder / "group-weights.json"
    if original.sha256(lock) != LOCK_HASH:
        raise ValueError("Original settings file differs from the April freeze")
    record = json.loads(lock.read_text(encoding="utf-8"))
    if (
        original.Weights(**record["weights"]) != FIXED
        or record["inputs_sha256"] != original.PINS
    ):
        raise ValueError("Changed settings or input hashes")
    sources = record["source_sha256"]
    for name, digest in sources.items():
        if original.sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError(f"Original source changed: {name}")
    return record


def verify_scores(results, reference):
    def same(a, b):
        if not np.allclose(a, b, atol=1e-12, rtol=0):
            raise ValueError("Protocol 2 score mismatch")

    for key in "ABCD":
        same(results["equal_viewer_ndcg5"][key], reference["equal_viewer_ndcg5"][key])
    same(
        [r["D"] for r in results["shuffle"]["by_seed"]],
        reference["shuffle"]["seed_ndcg5"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "docs" / "results"
    prior = verify_previous(folder)
    args.out.mkdir(parents=True, exist_ok=False)
    print("Preparing April 8–16 fit and April 17–21 selection", flush=True)
    study = original.development(args.data)
    if study.counts != prior["development_counts"]:
        raise ValueError("April cohort changed")
    weight, grid = select(study)
    lock = args.out / "mixture-weights.json"
    original.write_new(
        lock,
        {
            "protocol_commit": PROTOCOL,
            "previous_freeze_commit": PREVIOUS,
            "previous_weights_sha256": LOCK_HASH,
            "status": "final model freeze, April selection only, May 4–8 locked",
            **{
                key: prior[key]
                for key in (
                    "fit",
                    "selection",
                    "inputs_sha256",
                    "development_counts",
                    "seeds",
                )
            },
            "weights": {**prior["weights"], "lambda": weight},
            "selection_grid": grid,
            "source_sha256": {
                **prior["source_sha256"],
                Path(__file__).name: original.sha256(Path(__file__)),
            },
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
        },
    )
    print("Lambda frozen. Checking six rankers on April selection only", flush=True)
    results = evaluate_fixed(study, weight)
    reference = json.loads(
        (folder / "group-development.json").read_text(encoding="utf-8")
    )
    verify_scores(results, reference)
    original.write_new(
        args.out / "mixture-development.json",
        {
            "status": "exploratory April selection only, no final decision",
            "weight_file_sha256": original.sha256(lock),
            "original_scores_verified": True,
            **results,
        },
    )
    print("April scores verified. No later log opened.", flush=True)


if __name__ == "__main__":
    main()
