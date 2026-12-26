"""A creator-first recommender with personalized, time-decayed evidence."""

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


def return_weights(train, strength=50.0, *, labels=None):
    """Shrink within-cell creator return rates; exclude right-censored examples."""
    if (train.time_ms >= TRAIN_END).any():
        raise ValueError("Calibration must use training events only")
    eligible = train.time_ms < TRAIN_END - DAY
    if labels is None:
        labels = repeat_labels(train, TRAIN_END)
    returned = pd.Series(labels, index=train.index)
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
        half_life_days=7.0,
    ):
        self.strengths = (
            item_strength,
            author_strength,
            user_strength,
            calibration_strength,
        )
        if not all(math.isfinite(x) and x > 0 for x in self.strengths):
            raise ValueError("All smoothing strengths must be finite and positive")
        if not math.isfinite(half_life_days) or half_life_days < 1:
            raise ValueError("Half-life must be at least one day")
        self.half_life_days = float(half_life_days)
        self.fitted = False

    def _evidence(self, train):
        """Estimate user-cell weights without looking beyond training."""
        strength = self.strengths[3]
        labels = repeat_labels(train, TRAIN_END)
        self.calibration = return_weights(train, strength, labels=labels)
        anchors = (train.time_ms < TRAIN_END - DAY).to_numpy()
        user, ids = pd.factorize(train.user_id)
        cells = train.cell.cat.codes.to_numpy(dtype=np.int64)
        names = train.cell.cat.categories
        bins = user * len(names) + cells
        pooled = self.calibration["base_rate"]
        rates = np.array(
            [self.calibration["cells"].get(c, {}).get("rate", pooled) for c in names]
        )

        def shrink(index, prior):
            counts = np.bincount(index[anchors], minlength=len(prior))
            wins = np.bincount(
                index[anchors], weights=labels[anchors], minlength=len(prior)
            )
            return (wins + strength * prior) / (counts + strength)

        marginal = shrink(user, np.full(len(ids), pooled))
        personal = shrink(bins, np.tile(rates, len(ids)))
        weights = np.clip(personal[bins] / marginal[user], 0.25, 4.0)
        age_days = (TRAIN_END - train.time_ms.to_numpy()) / DAY
        return weights * np.exp2(-age_days / self.half_life_days)

    def fit(self, events):
        """Accept only rows in the training window. Never consume validation outcomes."""
        self.fitted = False
        train = prepare(events)
        if (train.time_ms >= TRAIN_END).any():
            raise ValueError("Fit received post-training data")
        self.singleton_events = int(train.singleton.sum())
        evidence = self._evidence(train)
        self.pop = Counter(train.video_id.tolist())
        self.total = len(train)
        self.owner = dict(
            train[["video_id", "author_id"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        exposure = pd.Series(evidence).groupby(train.video_id, sort=False).sum()
        self.video_mass = exposure.to_dict()
        self.videos = defaultdict(list)
        self.mass = Counter()
        self.creator_pop = Counter()
        for v, creator in self.owner.items():
            self.videos[creator].append(v)
            self.mass[creator] += self.video_mass[v]
            self.creator_pop[creator] += self.pop[v]
        self.max_mass = {
            b: max(self.video_mass[v] for v in vs) for b, vs in self.videos.items()
        }
        self.total_mass = math.fsum(self.mass.values())
        self.users = defaultdict(Counter)
        for u, b, w in zip(train.user_id, train.author_id, evidence):
            self.users[u][b] += float(w)
        self.items = defaultdict(Counter)
        self.authors = defaultdict(Counter)
        self.pairs = int(train.pair.sum())
        if self.pairs:
            pairs = transition_rows(train, START, TRAIN_END)
            for r, w in zip(
                pairs.itertuples(index=False), evidence[train.pair.to_numpy()]
            ):
                self.items[(r.source, r.state)][r.target_author] += float(w)
                self.authors[(r.author, r.state)][r.target_author] += float(w)
        self._global = lru_cache(maxsize=8)(self._global_prefix)
        self._profile = lru_cache(maxsize=1024)(self._profile_prefix)
        self.fitted = True
        return self

    def _global_prefix(self, k):
        creators = heapq.nsmallest(
            k, self.mass, key=lambda b: (-self.mass[b], -self.creator_pop[b], b)
        )
        videos = heapq.nsmallest(
            k, self.video_mass, key=lambda v: (-self.video_mass[v], -self.pop[v], v)
        )
        return creators, videos

    def _profile_prefix(self, user, k):
        """Compute exact sparse user prefixes once, before any source evidence."""
        gamma = self.strengths[2]
        history = self.users.get(user, {})
        count = math.fsum(history.values())

        def profile(b):
            return (history.get(b, 0.0) + gamma * self.mass[b] / self.total_mass) / (
                count + gamma
            )

        creators, videos = self._global(k)
        if not history:
            return creators, videos, profile, count
        pool = set(creators).union(history)
        best = heapq.nsmallest(
            k, pool, key=lambda b: (-profile(b), -self.creator_pop[b], b)
        )
        # A creator's highest-scoring video bounds the rest. Expand only
        # creators capable of contributing to the first k positions.
        global_owners = {self.owner[v] for v in videos}
        choices = global_owners.union(history)

        def peak(b):
            return profile(b) * (self.max_mass[b] / self.mass[b])

        limits = heapq.nlargest(k, (peak(b) for b in choices))
        threshold = limits[-1] if len(limits) == k else 0
        candidates = (
            v for b in choices if peak(b) >= threshold for v in self.videos[b]
        )

        def key(v):
            b = self.owner[v]
            return (-profile(b) * (self.video_mass[v] / self.mass[b]), -self.pop[v], v)

        return best, heapq.nsmallest(k, candidates, key=key), profile, count

    def _context(self, user, video, author, state, k):
        if not self.fitted:
            raise RuntimeError("Call fit first")
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        if state not in ("short", "partial", "complete", "unknown"):
            raise ValueError("Invalid watch state")
        if video in self.owner:
            if author is not None and author != self.owner[video]:
                raise ValueError("Source author disagrees with training metadata")
            author = self.owner[video]
        creators, videos, profile, n_user = self._profile(user, min(k, len(self.pop)))
        direct = self.items.get((video, state), {})
        group = self.authors.get((author, state), {})
        n_item, n_author = math.fsum(direct.values()), math.fsum(group.values())
        a, b, c, _ = self.strengths

        def creator_score(target):
            if target not in self.mass:
                return 0.0
            backed = (group.get(target, 0.0) + b * profile(target)) / (n_author + b)
            return (direct.get(target, 0.0) + a * backed) / (n_item + a)

        def video_score(v):
            if v not in self.owner:
                return 0.0
            target = self.owner[v]
            return creator_score(target) * (self.video_mass[v] / self.mass[target])

        extra = set(direct).union(group)
        video_pool = set(videos)
        for creator in extra:
            video_pool.update(self.videos[creator])
        parts = {
            "item": n_item / (n_item + a),
            "author": n_author / (n_author + b),
            "user": n_user / (n_user + c),
        }
        return creator_score, set(creators).union(extra), video_score, video_pool, parts

    def _distribution(self, user, video, author, state, k):
        _, _, score, pool, parts = self._context(user, video, author, state, k)
        return score, pool, parts

    def rank_both(self, user, video, author, state, k=20):
        """Return independent creator and video orderings from one normalized model."""
        creator, authors, video_score, videos, parts = self._context(
            user, video, author, state, k
        )

        def top(pool, score, pop):
            return heapq.nsmallest(
                k,
                ((x, score(x)) for x in pool),
                key=lambda p: (-p[1], -pop[p[0]], p[0]),
            )

        return (
            top(authors, creator, self.creator_pop),
            top(videos, video_score, self.pop),
            parts,
        )

    def rank(self, user, video, author, state, k=20):
        """Preserve the 2.0 video ranking API."""
        _, videos, mix = self.rank_both(user, video, author, state, k)
        return videos, mix

    def recommend(self, user, video, author, play_ms, duration_ms, k=20):
        state = watch_state(play_ms, duration_ms)
        creators, videos, mix = self.rank_both(user, video, author, state, k)
        return {
            "watch_state": state,
            "mixing_coefficients": mix,
            "creators": [{"creator_id": int(b), "probability": p} for b, p in creators],
            "recommendations": [
                {"video_id": int(v), "creator_id": int(self.owner[v]), "probability": p}
                for v, p in videos
            ],
        }
