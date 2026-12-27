"""Unordered timestamp groups, causal histories and tag rankers (protocol 2)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .events import DAY, GAP
from .sparsity import parse_tags

DISCOUNTS = 1.0 / np.log2(np.arange(2, 7))
CHUNK = 8192


@dataclass(frozen=True)
class Groups:
    user: np.ndarray
    time: np.ndarray
    size: np.ndarray
    tagged: np.ndarray
    tags: tuple
    x: np.ndarray

    def links(self):
        """Return source positions. Every target occurs exactly one position later."""
        gap = np.diff(self.time)
        return np.flatnonzero(
            (self.user[:-1] == self.user[1:]) & (gap > 0) & (gap <= GAP)
        )

    def restrict(self, vocabulary):
        # A missing fit tag has zero mass. Never reweight partially unseen groups.
        index = {tag: i for i, tag in enumerate(self.tags)}
        known = np.zeros((len(self.user), len(vocabulary)))
        for j, tag in enumerate(vocabulary):
            if tag in index:
                known[:, j] = self.x[:, index[tag]]
        return known


def make_groups(events, metadata, start, end):
    """Build a block independently. Only four log fields and static tags are used."""
    data = events.loc[events.tab.eq(1), ["user_id", "time_ms", "video_id"]]
    if (
        data.empty
        or data.isna().any().any()
        or not data.time_ms.between(start, end - 1).all()
    ):
        raise ValueError("Empty, missing or out-of-window events")
    if not all(pd.api.types.is_integer_dtype(d) for d in data.dtypes):
        raise ValueError("IDs and times must be integers")
    # Canonicalize sets for reproducible sums. A video's ID never gives its position in time.
    data = data.drop_duplicates().sort_values(["user_id", "time_ms", "video_id"])
    lookup = metadata.loc[
        metadata.video_id.isin(data.video_id.unique()), ["video_id", "tag"]
    ].copy()
    lookup["tag"] = lookup.tag.fillna("").astype(str)
    labels = {s: tuple(sorted(parse_tags(s) - {0})) for s in lookup.tag.unique()}
    lookup["tag"] = lookup.tag.map(labels)
    lookup = lookup.drop_duplicates().set_index("video_id", verify_integrity=True)
    positions = lookup.index.get_indexer(data.video_id)
    if (positions < 0).any():
        raise ValueError("Missing metadata for an observed video")
    codes, bundles = pd.factorize(lookup.tag, sort=True)
    codes = codes[positions]
    tags = tuple(sorted({j for group in bundles for j in group}))
    index = {tag: i for i, tag in enumerate(tags)}
    vectors = np.zeros((len(bundles), len(tags)))
    for i, bundle in enumerate(bundles):
        for j in bundle:
            vectors[i, index[j]] = 1 / len(bundle)

    u, t = data.user_id.to_numpy(), data.time_ms.to_numpy()
    starts = np.flatnonzero(np.r_[True, (u[1:] != u[:-1]) | (t[1:] != t[:-1])])
    size = np.diff(np.r_[starts, len(data)])
    valid = np.array([bool(b) for b in bundles], dtype=np.int64)[codes]
    tagged = np.add.reduceat(valid, starts)
    x = np.zeros((len(starts), len(tags)))
    for lo in range(0, len(starts), CHUNK):
        hi = min(lo + CHUNK, len(starts))
        first = starts[lo]
        stop = starts[hi] if hi < len(starts) else len(data)
        x[lo:hi] = np.add.reduceat(
            vectors[codes[first:stop]], starts[lo:hi] - first, axis=0
        )
    x /= np.maximum(tagged, 1)[:, None]
    return Groups(u[starts], t[starts], size, tagged, tags, x)


def histories(fit, score, source_vectors, half_life):
    """Prefix at every source clock, including skipped links. No target-time input."""
    if fit.time.max() >= score.time.min() or half_life <= 0:
        raise ValueError("History window overlap or invalid decay")
    if source_vectors.shape != (len(score.time), len(fit.tags)):
        raise ValueError("History vocabulary mismatch")
    result = np.empty_like(source_vectors, dtype=np.float64)
    scale = DAY * half_life
    # Both blocks sort by (viewer, timestamp). Sum the fit prefix directly
    # at the first source, then decay and append one observed group at a time.
    starts = np.flatnonzero(np.r_[True, score.user[1:] != score.user[:-1]])
    for start, stop in zip(starts, np.r_[starts[1:], len(score.time)]):
        user = score.user[start]
        a = fit.user.searchsorted(user)
        b = fit.user.searchsorted(user, side="right")
        weight = np.exp2((fit.time[a:b] - score.time[start]) / scale)
        state = weight @ fit.x[a:b]
        decay = np.exp2(-np.diff(score.time[start:stop]) / scale)
        for i in range(start, stop):
            if i > start:
                state *= decay[i - start - 1]
            result[i] = state
            state += source_vectors[i]
    return result


def popularity(fit):
    mass = fit.x.sum(axis=0)
    if mass.sum() == 0:
        raise ValueError("No tagged groups in fit")
    return mass / mass.sum()


def viewer(history, prior, b):
    return (history + b * prior) / (history.sum(axis=1, keepdims=True) + b)


def transitions(fit, assignment=None):
    """Accumulate source/target outer products. Empty endpoints contribute zero."""
    left = fit.links()
    order = np.arange(len(fit.time)) if assignment is None else assignment
    matrix = np.zeros((len(fit.tags), len(fit.tags)))
    for lo in range(0, len(left), CHUNK):
        i = left[lo : lo + CHUNK]
        matrix += fit.x[order[i]].T @ fit.x[order[i + 1]]
    return matrix


def with_previous(source, baseline, matrix, c):
    # Unknown, empty and unsupported source mass gets exactly the baseline.
    rows = matrix / (matrix.sum(axis=1, keepdims=True) + c)
    local = source @ rows
    return local + (1 - local.sum(axis=1, keepdims=True)) * baseline


class Shuffle:
    """One whole-group permutation per viewer and (size, tagged size) stratum."""

    def __init__(self, fit):
        self.fit = fit
        starts = fit.links()
        slots = np.union1d(starts, starts + 1)
        slots = slots[fit.tagged[slots] > 0]
        keys = np.column_stack((fit.user[slots], fit.size[slots], fit.tagged[slots]))
        order = np.lexsort((slots, keys[:, 2], keys[:, 1], keys[:, 0]))
        cuts = np.flatnonzero(np.any(np.diff(keys[order], axis=0), axis=1)) + 1
        self.slots = slots[order]
        self.strata = [g for g in np.split(self.slots, cuts) if len(g) > 1]

    def draw(self, seed):
        rng = np.random.Generator(np.random.PCG64(seed))
        order = np.arange(len(self.fit.user))
        for g in self.strata:
            order[g] = rng.permutation(g)
        moved = np.flatnonzero(order != np.arange(len(order)))
        changed = 0
        for lo in range(0, len(moved), CHUNK):
            i = moved[lo : lo + CHUNK]
            changed += int(
                np.any(
                    np.abs(self.fit.x[i] - self.fit.x[order[i]]) > 1e-12, axis=1
                ).sum()
            )
        return order, len(moved), changed


def dcg5(gains):
    k = min(5, gains.shape[1])
    return gains[:, :k] @ DISCOUNTS[:k]


def top5(prob):
    """Columns must be in ascending tag-ID order."""
    if (
        not np.isfinite(prob).all()
        or (prob < 0).any()
        or not np.allclose(prob.sum(axis=1), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("Invalid ranker distribution")
    return np.argsort(-prob, axis=1, kind="stable")[:, :5]


class Study:
    """Separated source features and scoring labels. Every ranker sees the same queries."""

    def __init__(self, fit, score):
        if fit.time.max() >= score.time.min():
            raise ValueError("Fit and scoring times overlap")
        self.fit = fit
        self.score = score
        self.prior = popularity(fit)
        self.matrix = transitions(fit)
        self.known = score.restrict(fit.tags)
        self.left = score.links()
        self.queries = self.known[self.left]
        right = self.left + 1
        truth = score.x[right]
        self.ideal = dcg5(np.sort(truth, axis=1)[:, ::-1])
        self.keep = self.ideal > 0
        self.truth = self.known[right]
        users = score.user[self.left]
        ids, self.codes, self.n = np.unique(
            users[self.keep], return_inverse=True, return_counts=True
        )
        if not len(ids):
            raise ValueError("No scorable viewers")
        unseen = ~np.isin(score.tags, fit.tags)
        unseen_mass = truth[:, unseen]
        self.counts = {
            "fit_groups": len(fit.time),
            "fit_tags": len(fit.tags),
            "fit_links": len(fit.links()),
            "fit_tagged_links": round(self.matrix.sum()),
            "score_groups": len(score.time),
            "eligible_pairs": len(users),
            "scorable_targets": int(self.keep.sum()),
            "missing_targets": int((~self.keep).sum()),
            "empty_sources": int((score.tagged[self.left] == 0).sum()),
            "distinct_unseen_target_tags": int((unseen_mass > 0).any(axis=0).sum()),
            "targets_with_unseen_tags": int((unseen_mass > 0).any(axis=1).sum()),
            "wholly_unseen_targets": int(
                (self.keep & (self.truth.sum(axis=1) == 0)).sum()
            ),
            "scorable_viewers": len(ids),
            "viewers_without_scorable_target": len(np.unique(score.user)) - len(ids),
            "viewers_with_eligible_pairs": len(np.unique(users)),
        }

    def history(self, h):
        return histories(self.fit, self.score, self.known, h)[self.left]

    def ndcg(self, prob):
        # Rank all eligible queries. Mask missing labels only after ranking.
        ranks = top5(prob)
        gains = np.take_along_axis(self.truth, ranks, axis=1)
        return dcg5(gains)[self.keep] / self.ideal[self.keep]

    def per_viewer(self, values):
        return np.bincount(self.codes, weights=values) / self.n

    def objective(self, prob):
        return float(self.per_viewer(self.ndcg(prob)).mean())
