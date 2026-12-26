"""Tag distributions and scoring under docs/tag-ranking-protocol.md."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .events import DAY, START, TRAIN_END

METRICS = ("mrr", "hit1", "hit5", "log_loss")
SEEDS = range(31000, 31050)
BOOT_SEED = 42021


@dataclass
class Queries:
    users: np.ndarray
    source: np.ndarray
    target: np.ndarray

    @classmethod
    def from_events(cls, frame):
        i = np.flatnonzero(frame.pair)
        if not len(i) or i[0] == 0:
            raise ValueError("No valid queries")
        return cls(
            frame.user_id.to_numpy()[i],
            frame.bundle.to_numpy()[i - 1],
            frame.bundle.to_numpy()[i],
        )


class TagFit:
    """Only fit-window exposures set the vocabulary, prior and histories."""

    def __init__(self, fit, bundles, cutoff):
        if (
            fit.empty
            or cutoff > TRAIN_END
            or not fit.time_ms.between(START, cutoff - 1).all()
        ):
            raise ValueError("Fit window violation")
        self.codes = fit.bundle.to_numpy()
        self.age = (cutoff - fit.time_ms.to_numpy()) / DAY
        self.viewer, self.users = pd.factorize(fit.user_id, sort=True)
        self.fit_codes, compact, self.counts = np.unique(
            self.codes, return_inverse=True, return_counts=True
        )
        self.vocab = sorted({tag for k in self.fit_codes for tag in bundles[k]})
        if not self.vocab:
            raise ValueError("Empty training vocabulary")
        index = {tag: i for i, tag in enumerate(self.vocab)}
        self.x = np.zeros((len(bundles), len(index) + 1))
        for k, tags in enumerate(bundles):
            for tag in tags:
                self.x[k, index.get(tag, -1)] += 1 / len(tags)
        self.present = self.x.sum(axis=1) > 0
        self.fit_x = self.x[self.fit_codes]
        self.g = self.counts @ self.fit_x
        self.lookup = self.viewer * len(self.fit_x) + compact
        # Compress the union of source and destination positions. Every
        # occurrence is shuffled only once even when pairs overlap.
        targets = np.flatnonzero(fit.pair)
        if len(targets) and targets[0] == 0:
            raise ValueError("Source outside training")
        slots = np.union1d(targets - 1, targets)
        self.left = np.searchsorted(slots, targets - 1)
        self.right = np.searchsorted(slots, targets)
        self.slot_codes = self.codes[slots]
        valid = np.flatnonzero(self.present[self.slot_codes])
        owners = self.viewer[slots[valid]]
        self.groups = np.split(valid, np.flatnonzero(np.diff(owners)) + 1)

    def permute(self, seed):
        shuffled = self.slot_codes.copy()
        rng = np.random.Generator(np.random.PCG64(seed))
        for group in self.groups:
            shuffled[group] = rng.permutation(self.slot_codes[group])
        return shuffled

    def transitions(self, seed=None):
        slots = self.slot_codes if seed is None else self.permute(seed)
        return self.x[slots[self.left]].T @ self.x[slots[self.right]]

    def prior(self, a):
        return (self.g + a) / (self.g.sum() + len(self.g) * a)

    def history(self, users, h):
        n = len(self.users) * len(self.fit_x)
        mass = (
            np.bincount(
                self.lookup, weights=np.exp2(-self.age / h), minlength=n
            ).reshape(len(self.users), -1)
            @ self.fit_x
        )
        ix = self.users.get_indexer(users)
        return np.vstack((mass, np.zeros(mass.shape[1])))[ix]

    def predict(self, users, source, params, seeds=SEEDS):
        a = self.prior(params["a"])
        b = smooth(self.history(users, params["h"]), a, params["b"])
        yield "A", np.broadcast_to(a, b.shape)
        yield "B", b
        src = self.x[source]
        yield "C", ordered(src, b, self.transitions(), params["c"])
        for seed in seeds:
            yield "D", ordered(src, b, self.transitions(seed), params["c"])


def smooth(counts, prior, strength):
    return (counts + strength * prior) / (counts.sum(axis=1, keepdims=True) + strength)


def ordered(source, baseline, matrix, c):
    """Expand the mixture as transition mass plus residual baseline weight."""
    rows = matrix / (matrix.sum(axis=1, keepdims=True) + c)
    local = source @ rows
    return local + (1 - local.sum(axis=1, keepdims=True)) * baseline


def metrics(prob, truth):
    if not (
        np.isfinite(prob).all()
        and (prob > 0).all()
        and np.allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Invalid probability distribution")
    # Stable sorting resolves ties in vocabulary order. OOV is never ranked.
    order = np.argsort(-prob[:, :-1], axis=1, kind="stable")
    relevant = np.take_along_axis(truth[:, :-1] > 0, order, axis=1)
    rank = np.where(relevant.any(axis=1), relevant.argmax(axis=1) + 1, np.inf)
    values = np.column_stack(
        (1 / rank, rank <= 1, rank <= 5, -(truth * np.log(prob)).sum(axis=1))
    )
    values[truth.sum(axis=1) == 0] = np.nan
    return values


def score_all(model, queries, params, seeds=SEEDS):
    scores, controls = {}, []
    for name, prob in model.predict(queries.users, queries.source, params, seeds):
        result = metrics(prob, model.x[queries.target])
        if name == "D":
            controls.append(result)
        else:
            scores[name] = result
    scores["D"] = np.mean(controls, axis=0)
    return scores, np.asarray(controls)


def aggregate(users, values):
    ids, inverse, sizes = np.unique(users, return_inverse=True, return_counts=True)
    totals = np.zeros((len(ids), values.shape[1]))
    np.add.at(totals, inverse, values)
    return totals, sizes


def means(users, values):
    totals, sizes = aggregate(users, values)
    return {
        "pooled": values.mean(axis=0),
        "equal_viewer": (totals / sizes[:, None]).mean(axis=0),
    }


def named(values):
    return {key: float(x) for key, x in zip(METRICS, values)}


def select(model, queries):
    truth = model.x[queries.target]
    keep = model.present[queries.target]
    if not keep.any():
        raise ValueError("Empty selection cohort")
    records = []

    def evaluate(stage, settings, prob):
        summary = means(queries.users[keep], metrics(prob, truth)[keep])
        records.append(
            {
                "stage": stage,
                "settings": settings,
                **{key: named(row) for key, row in summary.items()},
            }
        )
        score = summary["equal_viewer"]
        return (-score[0], score[3])

    a = min(
        (0.01, 0.1, 1),
        key=lambda a: evaluate(
            "A", {"a": a}, np.broadcast_to(model.prior(a), truth.shape)
        ),
    )
    prior = model.prior(a)
    options = []
    for h in (1, 3, 7, 14):
        hist = model.history(queries.users, h)
        for b in (1, 10, 100, 1000):
            score = evaluate("B", {"a": a, "h": h, "b": b}, smooth(hist, prior, b))
            options.append((score, h, b))
    _, h, b = min(options, key=lambda row: row[0])
    base = smooth(model.history(queries.users, h), prior, b)
    matrix = model.transitions()
    source = model.x[queries.source]
    settings = {"a": a, "b": b, "h": h}
    c = min(
        (1, 10, 100, 1000, 10000),
        key=lambda c: evaluate(
            "C", {**settings, "c": c}, ordered(source, base, matrix, c)
        ),
    )
    return {
        "parameters": {**settings, "c": c},
        "inner_scores": records,
        "inner_scored": int(keep.sum()),
        "inner_queries": len(keep),
        "inner_scored_viewers": len(np.unique(queries.users[keep])),
    }


def paired(users, values, rounds=10000):
    """One row per query, each column a paired metric difference."""
    totals, sizes = aggregate(users, values)
    macro = totals / sizes[:, None]
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    samples = {"pooled": [], "equal_viewer": []}
    for start in range(0, rounds, 200):
        ix = rng.integers(len(sizes), size=(min(200, rounds - start), len(sizes)))
        samples["pooled"].append(
            totals[ix].sum(axis=1) / sizes[ix].sum(axis=1)[:, None]
        )
        samples["equal_viewer"].append(macro[ix].mean(axis=1))
    output = {}
    for avg, point in means(users, values).items():
        limits = np.quantile(
            np.vstack(samples[avg]), [0.025, 0.975], axis=0, method="linear"
        )
        output[avg] = {
            key: {"delta": float(point[i]), "ci95": limits[:, i].tolist()}
            for i, key in enumerate(METRICS)
        }
    return output


def report(model, queries, scores, controls, cohort):
    raw = queries.users[cohort]
    chosen = cohort & model.present[queries.target]
    users = queries.users[chosen]
    oov = model.x[queries.target, -1]
    in_vocab = model.x[queries.target, :-1].sum(axis=1) > 0
    table = {
        key: {k: named(v) for k, v in means(users, val[chosen]).items()}
        for key, val in scores.items()
    }
    diffs = {
        "C-" + key: paired(users, (scores["C"] - scores[key])[chosen])
        for key in ("B", "D")
    }
    sd = [means(users, row[chosen, :1]) for row in controls]
    return {
        "queries": len(raw),
        "viewers": len(np.unique(raw)),
        "scored": len(users),
        "scored_viewers": len(np.unique(users)),
        "no_scorable_viewers": len(np.unique(raw)) - len(np.unique(users)),
        "missing_source": int((~model.present[queries.source[cohort]]).sum()),
        "missing_target": len(raw) - len(users),
        "partial_unseen": int((chosen & (oov > 0) & in_vocab).sum()),
        "all_unseen": int((chosen & ~in_vocab).sum()),
        "scores": table,
        "differences": diffs,
        "D_mrr_seed_sd": {
            avg: float(np.std([row[avg][0] for row in sd], ddof=1))
            for avg in ("pooled", "equal_viewer")
        },
        "passes_mrr_rule": all(
            avg["mrr"]["ci95"][0] > 0
            for pair in diffs.values()
            for avg in pair.values()
        ),
    }
