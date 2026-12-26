"""A single sparse model with creator back-off and a train-only return signal."""

import heapq
import math
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

from .events import DAY, START, TRAIN_END, prepare, transition_rows, watch_state


def repeat_labels(frame, end):
    """Assign all rows at a shared instant the same strictly later return label."""
    if (frame.time_ms >= end).any():
        raise ValueError("Return window exceeded")
    view = (
        frame[["user_id", "author_id", "time_ms"]]
        .reset_index(drop=True)
        .sort_values(["user_id", "author_id", "time_ms"])
    )
    user, author, time = (view[c].to_numpy() for c in view)
    same = (user[1:] == user[:-1]) & (author[1:] == author[:-1])
    # A group ends before a different creator/user or a strictly later time.
    ends = np.flatnonzero(np.r_[~same | (time[1:] != time[:-1]), True])
    size = np.diff(np.r_[-1, ends])
    labels = np.r_[same & (np.diff(time) <= DAY), False][ends]
    result = np.empty(len(frame), dtype=bool)
    result[view.index.to_numpy()] = np.repeat(labels, size)
    return result


def return_weights(train, strength=50.0):
    """Shrink within-cell creator return rates; exclude right-censored examples."""
    if (train.time_ms >= TRAIN_END).any():
        raise ValueError("Calibration must use training events only")
    eligible = train.time_ms < TRAIN_END - DAY
    returned = pd.Series(repeat_labels(train, TRAIN_END), index=train.index)
    returned = returned.loc[eligible]
    group = train.loc[eligible, "cell"]
    prior = (int(returned.sum()) + 1) / (len(returned) + 2)
    summary = {}
    for name, values in returned.groupby(group, sort=True, observed=True):
        successes, n = int(values.sum()), len(values)
        rate = (successes + strength * prior) / (n + strength)
        summary[name] = {
            "events": n,
            "returns": successes,
            "rate": rate,
            "weight": float(np.clip(rate / prior, 0.25, 4.0)),
        }
    return {"base_rate": prior, "eligible": len(returned), "cells": summary}


class ReliMarkov:
    """Fit on pre-cutoff events and predict after observing the source video's play."""

    def __init__(
        self,
        item_strength=5.0,
        author_strength=20.0,
        user_strength=20.0,
        calibration_strength=50.0,
    ):
        self.strengths = (
            item_strength,
            author_strength,
            user_strength,
            calibration_strength,
        )
        if not all(math.isfinite(x) and x > 0 for x in self.strengths):
            raise ValueError("All smoothing strengths must be finite and positive")
        self.fitted = False

    def fit(self, events):
        """Accept only rows in the training window. Never consume validation outcomes."""
        self.fitted = False
        train = prepare(events)
        if (train.time_ms >= TRAIN_END).any():
            raise ValueError("Fit received post-training data")
        self.singleton_events = int(train.singleton.sum())
        self.calibration = return_weights(train, self.strengths[3])
        weights = {k: v["weight"] for k, v in self.calibration["cells"].items()}
        self.pop = Counter(train.video_id.tolist())
        self.total = len(train)
        self.owner = dict(
            train[["video_id", "author_id"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        self.videos = defaultdict(list)
        self.mass = Counter()
        for v, author in self.owner.items():
            self.videos[author].append(v)
            self.mass[author] += self.pop[v]

        pairs = transition_rows(train, START, TRAIN_END)
        self.pairs = len(pairs)
        self.items = defaultdict(Counter)
        self.authors = defaultdict(Counter)
        self.users = defaultdict(Counter)
        for r in pairs.itertuples(index=False):
            w = weights.get(r.target_cell, 1.0)
            self.items[(r.source, r.state)][r.target] += w
            self.authors[(r.author, r.state)][r.target] += w
        # The profile needs no ordering. Preserve even tied exposures here.
        cell_weights = np.array(
            [weights.get(name, 1.0) for name in train.cell.cat.categories]
        )
        historical = cell_weights[train.cell.cat.codes.to_numpy()]
        for u, a, w in zip(train.user_id, train.author_id, historical):
            self.users[u][a] += float(w)
        self._global = lru_cache(maxsize=8)(self._global_prefix)
        self._profile = lru_cache(maxsize=1024)(self._profile_prefix)
        self.fitted = True
        return self

    def _global_prefix(self, k):
        return heapq.nsmallest(k, self.pop, key=lambda v: (-self.pop[v], v))

    def _profile_prefix(self, user, k):
        """Only items from authors with user evidence can beat the global prefix."""
        beta = self.strengths[2]
        row = self.users.get(user, {})
        mass = sum(row.values())
        boosts = {a: w / self.mass[a] for a, w in row.items()}
        uniform = beta / self.total

        def probability(v):
            return (
                (boosts.get(self.owner[v], 0.0) + uniform) * self.pop[v] / (mass + beta)
            )

        base = self._global(k)
        if not row:
            return base, probability, mass
        pool = set(base)
        for author in row:
            pool.update(self.videos[author])
        best = heapq.nsmallest(
            k, pool, key=lambda v: (-probability(v), -self.pop[v], v)
        )
        return best, probability, mass

    def _distribution(self, user, video, author, state, k):
        if not self.fitted:
            raise RuntimeError("Call fit first")
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if state not in ("short", "partial", "complete", "unknown"):
            raise ValueError("Invalid watch state")
        if video in self.owner:
            if author is not None and author != self.owner[video]:
                raise ValueError("Source author disagrees with training metadata")
            author = self.owner[video]
        prefix, profile, n_user = self._profile(user, min(k, len(self.pop)))
        direct = self.items.get((video, state), {})
        group = self.authors.get((author, state), {})
        n_item, n_author = sum(direct.values()), sum(group.values())
        a, b, c, _ = self.strengths

        def probability(v):
            if v not in self.pop:
                return 0.0
            backed = (group.get(v, 0.0) + b * profile(v)) / (n_author + b)
            return (direct.get(v, 0.0) + a * backed) / (n_item + a)

        parts = {
            "item": n_item / (n_item + a),
            "author": n_author / (n_author + b),
            "user": n_user / (n_user + c),
        }
        return probability, set(prefix).union(direct, group), parts

    def rank(self, user, video, author, state, k=20):
        """Return exact Top-K probabilities, with support coefficients for interpretation."""
        score, pool, parts = self._distribution(user, video, author, state, k)
        scored = ((v, score(v)) for v in pool)
        top = heapq.nsmallest(k, scored, key=lambda p: (-p[1], -self.pop[p[0]], p[0]))
        return top, parts

    def recommend(self, user, video, author, play_ms, duration_ms, k=20):
        state = watch_state(play_ms, duration_ms)
        top, coefficients = self.rank(user, video, author, state, k)
        return {
            "watch_state": state,
            "mixing_coefficients": coefficients,
            "recommendations": [{"video_id": int(v), "probability": p} for v, p in top],
        }
