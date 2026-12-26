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
        "hit_users20": int(frame.loc[hit, "user"].nunique()),
        "hit_count5": int(frame["rank"].le(5).sum()),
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
    creator_records = []
    example = None
    for i, r in enumerate(val.itertuples(index=False)):
        if i % 500 == 0:
            progress(f"Predicting {i + 1:,} / {len(val):,}")
        creator_top, top, mix = model.rank_both(
            r.user, r.source, r.author, r.state, k=100
        )
        if example is None:
            example = {
                "state": r.state,
                "coefficients": mix,
                "creator_top5": [
                    {"creator_id": int(b), "probability": p} for b, p in creator_top[:5]
                ],
                "top5": [{"video_id": int(v), "probability": p} for v, p in top[:5]],
            }
        # The target is used only here, after ranking.
        rank = next(
            (idx for idx, (v, _) in enumerate(top, 1) if v == r.target), math.inf
        )
        creator_rank = next(
            (j for j, (b, _) in enumerate(creator_top, 1) if b == r.target_author),
            math.inf,
        )
        if r.target in model.owner and model.owner[r.target] != r.target_author:
            raise ValueError("Inconsistent creator for validation video")
        if mix["item"] > 0:
            support = "observed_video_state"
        elif r.source in model.pop:
            support = "known_video_new_state"
        else:
            support = "unseen_video"
        history = (
            "seen_by_viewer"
            if r.target_author in model.users.get(r.user, {})
            else "other_known_creator"
            if r.target_author in model.mass
            else "outside_catalogue"
        )
        # A hit may be due entirely to the history distribution. Distinguish
        # support for this destination from having any outgoing transition.
        if r.target_author in model.items.get((r.source, r.state), {}):
            edge = "video_to_target"
        elif r.target_author in model.authors.get((r.author, r.state), {}):
            edge = "creator_to_target_only"
        elif mix["author"] > 0:
            edge = "other_destinations_only"
        else:
            edge = "history_and_prior_only"
        creator_records.append(
            (
                r.user,
                creator_rank,
                r.target_author in model.mass,
                history,
                r.state,
                support,
                r.target in model.pop,
                edge,
            )
        )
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
    creators = pd.DataFrame(
        creator_records,
        columns=[
            "user",
            "rank",
            "in_catalogue",
            "target_history",
            "source_watch",
            "source_support",
            "video_eligible",
            "transition_support",
        ],
    )
    creator_metrics = summarize(creators)
    creator_metrics["user_bootstrap_95_hit20"] = user_interval(
        creators.user, creators["rank"].le(20)
    )
    creator_metrics["hits_with_unavailable_video"] = int(
        (creators["rank"].le(20) & ~creators.video_eligible).sum()
    )
    if not (
        creator_metrics["hit_count10"]
        <= creator_metrics["hit_count20"]
        <= creator_metrics["retrieved100"]
        <= creator_metrics["catalogue_targets"]
        <= len(df)
    ):
        raise AssertionError("Inconsistent creator ranking counts")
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
        "creator_validation": creator_metrics,
        "creator_breakdown": {
            key: {name: summarize(sub) for name, sub in creators.groupby(key)}
            for key in [
                "target_history",
                "source_watch",
                "source_support",
                "transition_support",
            ]
        },
        "half_life_days": model.half_life_days,
        "calibration": model.calibration,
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
    metrics["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    return metrics, example


def describe(result, mode):
    lines = ["ReliMarkov 2.1 | " + mode, ""]
    if mode.startswith("SYNTHETIC"):
        lines.append("Generated example only. This is not a KuaiRand result.")
    lines.append(f"Training transitions: {result['training_pairs']:,}")
    for name, key in [
        ("Next creator (primary)", "creator_validation"),
        ("Next video (secondary)", "validation"),
    ]:
        t = result[key]
        n = t["queries"]
        hits = t["hit_count20"]
        lines.extend(
            [
                "",
                name,
                f"{n:,} queries from {t['users']:,} users",
                f"Targets in training: {t['catalogue_targets']:,} / {n:,}",
                f"Top-100 hits: {t['retrieved100']:,}",
                f"Top-20 hits: {hits:,} / {n:,} ({hits / n:.5%}) from {t['hit_users20']} users",
                f"Hits at 5 and 10: {t['hit_count5']} and {t['hit_count10']}",
                f"MRR@20: {t['mrr20']:.7f}   NDCG@20: {t['ndcg20']:.7f}",
            ]
        )
        interval = t["user_bootstrap_95_hit20"]
        if hits == 0:
            lines.append(
                "No observed hits. The bootstrap cannot estimate uncertainty here."
            )
        elif interval:
            lines.append(
                f"95% user bootstrap interval: [{interval[0]:.5%}, {interval[1]:.5%}]"
            )
    lines.append("\nCreator hits by viewer history (diagnostic only)")
    for name, row in result["creator_breakdown"]["target_history"].items():
        lines.append(f"{name:<25} {row['hit_count20']:>6,} / {row['queries']:,}")
    lines.append(
        "One model was evaluated. Creator and video hits answer different questions."
    )
    lines.extend(
        [
            "",
            "24-hour return to the same creator on a later timestamp",
            "Watch state        Pooled   Observed    Eligible events",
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
