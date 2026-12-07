"""Baseline aggregators operating on the same per-task representations E (N x D) and answers."""
from __future__ import annotations

from collections import Counter

import numpy as np

from core.geo_consensus import weiszfeld
from core.specgeo import weighted_vote


def majority(answers, rng):
    return weighted_vote(answers, np.ones(len(answers)), rng)


def _krum_scores(E, f):
    n = len(E)
    D = ((E[:, None, :] - E[None, :, :]) ** 2).sum(-1)
    k = max(1, n - f - 2)
    return np.array([np.sort(np.delete(D[i], i))[:k].sum() for i in range(n)])


def krum(E, answers, f, rng):
    return answers[int(np.argmin(_krum_scores(E, f)))]


def multi_krum(E, answers, f, rng):
    """Iteratively select m = n - f nodes with lowest Krum score, then vote among them."""
    idx = list(range(len(E)))
    sel = []
    m = len(E) - f
    while len(sel) < m:
        sub = E[idx]
        s = _krum_scores(sub, f) if len(idx) > f + 2 else np.zeros(len(idx))
        j = idx[int(np.argmin(s))]
        sel.append(j)
        idx.remove(j)
    return weighted_vote([answers[i] for i in sel], np.ones(len(sel)), rng)


def trimmed_mean(E, answers, f, rng):
    n = len(E)
    b = min(f, (n - 1) // 2)
    Es = np.sort(E, axis=0)
    z = Es[b:n - b].mean(0)
    return answers[int(np.argmin(np.linalg.norm(E - z, axis=1)))]


def geomed(E, answers, rng):
    z = weiszfeld(E)
    return answers[int(np.argmin(np.linalg.norm(E - z, axis=1)))]


class FoolsGold:
    """Fung et al. (RAID'20) sybil-resistant weighting from historical update similarity."""

    def __init__(self, n, kappa=1.0):
        self.H = None
        self.kappa = kappa
        self.n = n

    def step(self, E, answers, rng):
        self.H = E.copy() if self.H is None else self.H + E
        Hn = self.H / (np.linalg.norm(self.H, axis=1, keepdims=True) + 1e-12)
        cs = Hn @ Hn.T - np.eye(self.n)
        v = cs.max(1)
        for i in range(self.n):
            for j in range(self.n):
                if i != j and v[j] > v[i]:
                    cs[i, j] *= v[i] / v[j]
        a = 1 - cs.max(1)
        a = np.clip(a, 0, 1)
        a = a / (a.max() + 1e-12)
        a[a == 1] = 0.99
        a = self.kappa * (np.log(a / (1 - a) + 1e-12) + 0.5)
        a = np.clip(a, 0, 1)
        if a.sum() == 0:
            a = np.ones(self.n)
        return weighted_vote(answers, a, rng)
