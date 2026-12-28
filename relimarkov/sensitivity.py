"""Post-hoc sensitivity analysis on saved viewer means. No fitting or prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .adaptive import intervals
from .group_study import sha256, write_new

SMALL_SHA = "700d13581f34d4c25573775beef9be43c1481eeb3b814a6a7839a198369dfb52"
FINAL_SHA = "d05773f62ba690de14e20efb8cac61d5062cc604c5a29e585fd2b2da69fc3640"


def membership(path):
    if sha256(path) != SMALL_SHA:
        raise ValueError("Small matrix digest mismatch")
    ids = pq.read_table(path, columns=["user_id"])["user_id"]
    return np.unique(ids.to_numpy().astype(np.int64))


def summarize(users, counts, means, members):
    if len(users) != len(counts) or np.any(np.diff(users) <= 0) or np.any(counts <= 0):
        raise ValueError("Expected ascending unique scorable viewers")
    for k in ("G", "B", "F", "S"):
        if means[k].shape != users.shape or not np.isfinite(means[k]).all():
            raise ValueError("Missing viewer scores")
    mask = np.isin(users, members)
    deltas = np.column_stack([means["G"] - means[k] for k in ("B", "F", "S")])
    result = {}
    for name, index in (("member", mask), ("nonmember", ~mask)):
        x = deltas[index]
        n = len(x)
        if n < 2:
            raise ValueError("Too few viewers")
        rng = np.random.Generator(np.random.PCG64(42021))
        samples = np.vstack(
            [x[rng.integers(n, size=(100, n))].mean(axis=1) for _ in range(100)]
        )
        bounds = np.quantile(samples, [0.025, 0.975], axis=0, method="linear")
        result[name] = {
            "viewers": n,
            "pairs": int(counts[index].sum()),
            "comparisons": {
                "G-" + k: {
                    "estimate": float(x[:, i].mean()),
                    "ci95": bounds[:, i].tolist(),
                }
                for i, k in enumerate(("B", "F", "S"))
            },
        }
    return result


def verified(users, counts, means, path):
    final = Path(__file__).resolve().parents[1] / "docs/results/adaptive-final.json"
    if sha256(final) != FINAL_SHA:
        raise ValueError("Changed primary result")
    ref = json.loads(final.read_bytes())
    if (
        len(users) != ref["counts"]["scorable_viewers"]
        or counts.sum() != ref["counts"]["scorable_targets"]
    ):
        raise ValueError("Cohort mismatch")
    if set(means) != set(ref["ndcg5"]):
        raise ValueError("Expected all 11 frozen model columns")
    for key in ref["ndcg5"]:
        if means[key].shape != users.shape or not np.isfinite(means[key]).all():
            raise ValueError("Invalid scores")
        if not np.isclose(means[key].mean(), ref["ndcg5"][key], rtol=0, atol=1e-12):
            raise ValueError("Score mismatch")
    for key, row in intervals(means).items():
        expected = ref["comparisons"][key]
        for field in ("estimate", "ci95"):
            if not np.allclose(row[field], expected[field], rtol=0, atol=1e-12):
                raise ValueError("Original contrast mismatch")
    members = membership(path)
    groups = summarize(users, counts, means, members)
    for key in ("G-B", "G-F", "G-S"):
        delta = sum(
            g["viewers"] * g["comparisons"][key]["estimate"] for g in groups.values()
        ) / len(users)
        if abs(delta - ref["comparisons"][key]["estimate"]) > 1e-12:
            raise ValueError("Contrasts do not reconcile")
    return {
        "analysis": "post-hoc sensitivity analysis",
        "primary_sha256": FINAL_SHA,
        "small_sha256": SMALL_SHA,
        "small_matrix_viewers": len(members),
        "bootstrap": {
            "seed": 42021,
            "draws": 10000,
            "unit": "viewer",
            "ci": "95% percentile, paired",
        },
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--small", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = pq.read_table(args.scores).to_pandas()
    users = data.pop("user_id").to_numpy()
    counts = data.pop("pairs").to_numpy()
    result = verified(users, counts, {k: data[k].to_numpy() for k in data}, args.small)
    write_new(args.out, result)


if __name__ == "__main__":
    main()
