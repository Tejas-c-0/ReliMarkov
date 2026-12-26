"""Single-model validation. No sampled negatives and no updates from validation."""

import math
import time

import numpy as np
import pandas as pd

from .events import DAY, END, TRAIN_END, VALID_START, prepare, transition_rows
from .model import ReliMarkov, repeat_labels


def user_interval(user_ids, hits, seed=42, rounds=1000):
    """Resample whole users and keep the result query-weighted."""
    codes, users = pd.factorize(np.asarray(user_ids))
    if len(users) < 2:
        return None
    counts = np.bincount(codes)
    sums = np.bincount(codes, weights=hits)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(rounds):
        draw = rng.integers(0, len(users), size=len(users))
        estimates.append(float(sums[draw].sum() / counts[draw].sum()))
    return [float(x) for x in np.quantile(estimates, [0.025, 0.975])]


def summarize(frame):
    n = len(frame)
    hit = frame["rank"].le(20)
    return {
        "queries": n,
        "users": int(frame.user.nunique()),
        "catalogue_targets": int(frame.in_catalogue.sum()),
        "retrieved100": int(frame["rank"].le(100).sum()),
        "hit_count10": int(frame["rank"].le(10).sum()),
        "hit_count20": int(hit.sum()),
        "hit_rate20": float(hit.mean()),
        "mrr20": float((hit / frame["rank"]).mean()),
        "ndcg20": float((hit / np.log2(frame["rank"] + 1)).mean()),
    }


def evaluate(raw, progress=print):
    start = time.perf_counter()
    progress("Fitting one model on training events")
    train = raw.loc[raw.time_ms < TRAIN_END]
    model = ReliMarkov().fit(train)
    # Include the buffer as source context only. No history is updated.
    future = prepare(raw.loc[raw.time_ms >= TRAIN_END])
    val = transition_rows(future, VALID_START, END)
    records = []
    example = None
    for i, r in enumerate(val.itertuples(index=False)):
        if i % 5000 == 0:
            progress(f"Predicting {i + 1:,} / {len(val):,}")
        top, mix = model.rank(r.user, r.source, r.author, r.state, k=100)
        if example is None:
            example = {
                "state": r.state,
                "coefficients": mix,
                "top5": [{"video_id": int(v), "probability": p} for v, p in top[:5]],
            }
        # The target is used only here, after ranking.
        rank = next(
            (idx for idx, (v, _) in enumerate(top, 1) if v == r.target), math.inf
        )
        if mix["item"] > 0:
            support = "observed_video_state"
        elif r.source in model.pop:
            support = "known_video_new_state"
        else:
            support = "unseen_video"
        records.append(
            (r.user, rank, r.target in model.pop, support, r.state, r.target_state)
        )
    df = pd.DataFrame(
        records,
        columns=[
            "user",
            "rank",
            "in_catalogue",
            "source_support",
            "source_watch",
            "target_watch",
        ],
    )
    totals = summarize(df)
    totals["user_bootstrap_95_hit20"] = user_interval(df.user, df["rank"].le(20))
    if not (
        totals["hit_count10"]
        <= totals["hit_count20"]
        <= totals["retrieved100"]
        <= totals["catalogue_targets"]
        <= totals["queries"]
    ):
        raise AssertionError("Inconsistent ranking counts")
    metrics = {
        "training_events": len(train),
        "training_singletons": model.singleton_events,
        "validation_events": int((future.time_ms >= VALID_START).sum()),
        "validation_singletons": int(
            (future.singleton & (future.time_ms >= VALID_START)).sum()
        ),
        "training_creators": len(model.videos),
        "training_pairs": model.pairs,
        "catalogue_videos": len(model.pop),
        "smoothing": list(model.strengths),
        "validation": totals,
        "calibration": model.calibration,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }
    for col in ["source_support", "source_watch", "target_watch"]:
        metrics[col] = {name: summarize(sub) for name, sub in df.groupby(col)}
    # This outcome check is computed only after all next-video lists are fixed.
    anchors = future.loc[future.time_ms.ge(VALID_START)].reset_index(drop=True)
    labels = repeat_labels(anchors, END)
    keep = anchors.time_ms < END - DAY
    audit = {}
    for state, group in anchors.loc[keep].groupby("state", observed=True):
        observed = labels[group.index.to_numpy()]
        expected = sum(
            int(n)
            * model.calibration["cells"]
            .get(cell, {})
            .get("rate", model.calibration["base_rate"])
            for cell, n in group.cell.value_counts().items()
        )
        audit[state] = {
            "events": len(group),
            "returns": int(observed.sum()),
            "observed_rate": float(observed.mean()),
            "estimated_rate": expected / len(group),
        }
    metrics["validation_creator_return_24h"] = audit
    metrics["creator_contrast"] = return_contrast(
        anchors.loc[keep], labels[keep.to_numpy()]
    )
    return metrics, example


def describe(result, mode):
    t = result["validation"]
    n = t["queries"]
    hits = t["hit_count20"]
    lines = ["ReliMarkov 2.0 | " + mode, ""]
    if mode.startswith("SYNTHETIC"):
        lines.append(
            "Generated software demonstration. These numbers are not KuaiRand results."
        )
    lines.extend(
        [
            f"Training transitions: {result['training_pairs']:,}",
            f"Validation queries: {n:,} from {t['users']:,} users",
            f"Targets outside the catalogue: {n - t['catalogue_targets']:,}",
            f"Eligible targets missing from Top 100: {t['catalogue_targets'] - t['retrieved100']:,}",
            f"Targets at ranks 21 to 100: {t['retrieved100'] - hits:,}",
            f"Top-20 hits: {hits:,} / {n:,} ({hits / n:.5%})",
            f"MRR@20: {t['mrr20']:.7f}   NDCG@20: {t['ndcg20']:.7f}",
        ]
    )
    interval = t["user_bootstrap_95_hit20"]
    if interval:
        lines.append(f"User bootstrap interval: [{interval[0]:.5%}, {interval[1]:.5%}]")
    if hits < 10:
        lines.append(
            "Very few hits. A narrow or zero-width interval can be misleading."
        )
    for label, key in [
        ("Source watch state", "source_watch"),
        ("Source evidence", "source_support"),
    ]:
        lines.extend(["", label + "                Hits@20 / queries"])
        for name, row in result[key].items():
            lines.append(f"{name:<30} {row['hit_count20']:>6,} / {row['queries']:,}")
    lines.extend(
        [
            "",
            "This run measures one model. It cannot establish superiority over another method.",
        ]
    )
    lines.extend(
        [
            "",
            "24-hour return to the same creator on a later timestamp",
            "Watch state     Estimated   Observed    Eligible events",
        ]
    )
    for key, v in result["validation_creator_return_24h"].items():
        lines.append(
            f"{key:<15} {v['estimated_rate']:>8.2%} {v['observed_rate']:>10.2%} {v['events']:>15,}"
        )
    return "\n".join(lines) + "\n"


def return_contrast(anchors, labels, seed=42, rounds=1000):
    """Compare complete and short exposure returns using shared user resamples."""
    groups = pd.factorize(anchors.user_id)[0]
    n = len(np.unique(groups))
    if n < 2:
        return None
    counts = []
    sums = []
    for state in ["complete", "short"]:
        ix = anchors.state.eq(state).to_numpy()
        if not ix.any():
            return None
        counts.append(np.bincount(groups[ix], minlength=n))
        sums.append(
            np.bincount(groups[ix], weights=np.asarray(labels)[ix], minlength=n)
        )
    rng = np.random.default_rng(seed)
    changes = []
    for _ in range(rounds):
        draw = rng.integers(0, n, size=n)
        den = [c[draw].sum() for c in counts]
        if min(den) > 0:
            changes.append(sums[0][draw].sum() / den[0] - sums[1][draw].sum() / den[1])
    both = (counts[0] > 0) & (counts[1] > 0)
    per_user = sums[0][both] / counts[0][both] - sums[1][both] / counts[1][both]
    return {
        "users": n,
        "users_with_both": int(both.sum()),
        "complete_minus_short": float(
            sums[0].sum() / counts[0].sum() - sums[1].sum() / counts[1].sum()
        ),
        "paired_user_bootstrap_95": np.quantile(changes, [0.025, 0.975]).tolist()
        if changes
        else None,
        "valid_draws": len(changes),
        "mean_within_user_difference": float(np.mean(per_user)) if both.any() else None,
    }
