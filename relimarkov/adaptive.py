"""ReliMarkov 3.0. Learn a lookup table for the history/transition mixture."""

import numpy as np

from .group_mixture import pooled
from .group_tags import Shuffle, dcg5, top5, transitions, viewer

GRID = np.array([0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0])
SEEDS = range(31000, 31010)
PRIMARY = ("G-B", "G-F", "G-S")
COMPARATORS = ("B", "F", "S", "H", "R", "N", "X")


def past_advantage(users, delta):
    """Exclusive rolling sum, in viewer/time order. Never count this target."""
    users = np.asarray(users)
    if len(users) != len(delta) or np.any(users[1:] < users[:-1]):
        raise ValueError("Expected aligned predictions in viewer order")
    values = np.zeros(len(users))
    starts = np.flatnonzero(np.r_[True, users[1:] != users[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(users)]):
        prefix = np.r_[0.0, np.cumsum(delta[a:b])]
        values[a:b] = prefix[:-1]
        if b - a > 20:
            values[a + 20 : b] -= prefix[: b - a - 20]
    return values


def context(advantage, drift, history_mass, evidence):
    """Bit order is shared by the fitted table and online inference."""
    return (
        (np.asarray(advantage) > 0).astype(int)
        + 2 * (np.asarray(drift) >= 0.25)
        + 4 * (np.asarray(history_mass) >= 20)
        + 8 * (np.asarray(evidence) >= 1000)
    )


def policy(cells, scores, viewer_counts, drop_error=False):
    """Each viewer has one vote. Small cells borrow ten votes from the full grid."""
    weights = 1.0 / np.asarray(viewer_counts)
    global_scores = np.average(scores, axis=0, weights=weights)
    index = cells // 2 if drop_error else cells
    n = 8 if drop_error else 16
    mass = np.bincount(index, weights=weights, minlength=n)
    sums = np.zeros((n, len(GRID)))
    np.add.at(sums, index, scores * weights[:, None])
    curve = (sums + 10 * global_scores) / (mass[:, None] + 10)
    # In an empty cell use the original values even at a floating-point tie.
    curve[mass == 0] = global_scores
    return {
        "global": global_scores.tolist(),
        "fixed": float(GRID[global_scores.argmax()]),
        "mass": mass.tolist(),
        "curves": curve.tolist(),
        "weights": GRID[curve.argmax(axis=1)].tolist(),
    }


def mix(base, transition, weight):
    w = np.asarray(weight, dtype=float)
    if w.ndim > 1 or not np.all((w >= 0) & (w <= 1)):
        raise ValueError("Invalid transition weight")
    if w.ndim == 1:
        if len(w) != len(base):
            raise ValueError("One weight per prediction")
        w = w[:, None]
    return (1 - w) * base + w * transition


def choose(table, advantage, drift, history_mass, evidence):
    cell = context(advantage, drift, history_mass, evidence)
    return np.asarray(table["weights"])[cell]


class Forecast:
    """Hold the common causal features once for all controls."""

    def __init__(self, study):
        self.s = study
        self.users = study.score.user[study.left]
        self.history = study.history(3)
        self.mass = self.history.sum(axis=1)
        self.b = viewer(self.history, study.prior, 1)
        self.short = study.history(1 / 48)
        self.drift = 0.5 * np.abs(viewer(self.short, study.prior, 1) - self.b).sum(
            axis=1
        )
        self.b_scores = self.gains(self.b)

    def gains(self, prob):
        # Missing labels contribute zero to the rolling error series only.
        s = self.s
        out = np.zeros(len(s.left))
        for a in range(0, len(out), 16384):
            cut = slice(a, a + 16384)
            ranks = top5(prob[cut])
            hit = dcg5(np.take_along_axis(s.truth[cut], ranks, axis=1))
            np.divide(hit, s.ideal[cut], out=out[cut], where=s.keep[cut])
        return out

    def features(self, matrix):
        source = self.s.queries
        t, ok = pooled(source, matrix)
        t[~ok] = self.b[~ok]
        counts = matrix.sum(axis=1)
        total = source @ (counts > 0).astype(float)
        evidence = np.divide(source @ counts, total, out=np.zeros_like(total), where=ok)
        # Previous eligible link targets have been observed by the source clock.
        prior = past_advantage(self.users, self.gains(t) - self.b_scores)
        return t, context(prior, self.drift, self.mass, evidence), ok

    def predict(self, t, cell, ok, table):
        w = np.asarray(table["weights"])[cell]
        return mix(self.b, t, np.where(ok, w, 0.0))

    def fit_policy(self):
        s = self.s
        t, cell, ok = self.features(s.matrix)
        scores = np.column_stack(
            [self.gains(mix(self.b, t, np.where(ok, w, 0.0)))[s.keep] for w in GRID]
        )
        return {
            k: policy(cell[s.keep], scores, s.n[s.codes], drop)
            for k, drop in [("adaptive", False), ("without_error", True)]
        }


def intervals(means):
    """Paired, equal-viewer bootstrap, shared draws across every comparison."""
    diffs = np.column_stack([means["G"] - means[k] for k in COMPARATORS])
    rng = np.random.Generator(np.random.PCG64(42021))
    n = len(diffs)
    samples = np.vstack(
        [diffs[rng.integers(n, size=(100, n))].mean(axis=1) for _ in range(100)]
    )
    bounds = np.quantile(samples, [0.025, 0.975], axis=0, method="linear")
    return {
        "G-" + k: {"estimate": float(diffs[:, i].mean()), "ci95": bounds[:, i].tolist()}
        for i, k in enumerate(COMPARATORS)
    }


def success(pairs, changed):
    return bool(
        changed > 0
        and all(
            pairs[k]["estimate"] >= 0.010 and pairs[k]["ci95"][0] > 0 for k in PRIMARY
        )
    )


def evaluate(study, lock):
    f = Forecast(study)
    table = lock["kuairec"]["adaptive"]
    t, cell, ok = f.features(study.matrix)

    def scores(prob):
        return f.gains(prob)[study.keep]

    g = scores(f.predict(t, cell, ok, table))
    fixed = scores(mix(f.b, t, np.where(ok, table["fixed"], 0.0)))

    def aggregate(prob):
        return study.per_viewer(scores(prob))

    output = {
        "A": aggregate(np.broadcast_to(study.prior, f.b.shape)),
        "B": study.per_viewer(f.b_scores[study.keep]),
        "T": aggregate(t),
        "C2": aggregate(mix(f.b, t, np.where(ok, 0.20, 0.0))),
        "F": study.per_viewer(fixed),
        "G": study.per_viewer(g),
        "H": aggregate(viewer(f.history + study.queries, study.prior, 1)),
        "R": aggregate(viewer(f.short + study.queries, study.prior, 1)),
        "N": aggregate(f.predict(t, cell // 2, ok, lock["kuairec"]["without_error"])),
        "X": aggregate(f.predict(t, cell, ok, lock["kuairand"]["adaptive"])),
    }
    del t
    detail = []
    for i, w in enumerate(table["weights"]):
        ix = cell[study.keep] == i
        users = study.codes[ix]
        detail.append(
            {
                "cell": i,
                "lambda": w,
                "pairs": int(ix.sum()),
                "viewers": len(np.unique(users)),
                "pooled_G_minus_F": float((g[ix] - fixed[ix]).mean())
                if ix.any()
                else None,
            }
        )
    shuffle = Shuffle(study.fit)
    totals = np.zeros_like(g)
    moved = changed = 0
    seeds = []
    for seed in SEEDS:
        order, m, v = shuffle.draw(seed)
        moved += m
        changed += v
        st, sc, usable = f.features(transitions(study.fit, order))
        result = scores(f.predict(st, sc, usable, table))
        totals += result
        seeds.append(float(study.per_viewer(result).mean()))
        del st
        print(f"Completed shuffle {seed}", flush=True)
    output["S"] = study.per_viewer(totals / len(SEEDS))
    pairs = intervals(output)
    denom = len(SEEDS) * len(shuffle.slots)
    return {
        "ndcg5": {k: float(v.mean()) for k, v in output.items()},
        "comparisons": pairs,
        "success": success(pairs, changed),
        "unavailable": int((~ok & study.keep).sum()),
        "contexts": detail,
        "shuffle": {
            "positions": len(shuffle.slots),
            "seed_scores": seeds,
            "moved_fraction": moved / denom if denom else None,
            "changed_fraction": changed / denom if denom else None,
        },
    }
