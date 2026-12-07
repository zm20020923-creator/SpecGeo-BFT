"""SpecGeo-BFT online aggregator (one instance per task stream)."""
from __future__ import annotations

from collections import Counter, deque

import numpy as np

from .geo_consensus import Reputation, consensus_weights, kkt_geo_weights, weiszfeld
from .spectral_detector import raw_pooled_corr, suspicion


def weighted_vote(answers, w, rng=None):
    score = Counter()
    for a, wi in zip(answers, w):
        if a is not None:
            score[a] += wi
    if not score:
        return None
    best = max(score.values())
    top = [a for a, s in score.items() if abs(s - best) < 1e-12]
    return top[0] if len(top) == 1 or rng is None else top[int(rng.integers(len(top)))]


class SpecGeoBFT:
    def __init__(self, n, families, window=20, gamma=0.5, beta=8.0, perm_B=200, perm_q=0.95,
                 deviation_gate=True, gate_mode="lobe", eta1=0.25, eta2=2.0, alpha=0.15,
                 use_spectral=True, use_reputation=True, family_decorr=True, decode="geo_vote",
                 weiszfeld_iters=100, seed=0, min_window=3, null_mode="rmt", **_):
        self.null = null_mode
        self.n = n
        self.fam = np.array(families)
        self.buf = deque(maxlen=window)
        self.gamma, self.beta, self.B, self.q = gamma, beta, perm_B, perm_q
        self.gate = deviation_gate
        self.gate_mode = gate_mode
        self.use_spectral, self.use_rep = use_spectral, use_reputation
        self.family_decorr = family_decorr
        self.rep = Reputation(n, eta1, eta2, alpha)
        self.decode = decode
        self.iters = weiszfeld_iters
        self.rng = np.random.default_rng(seed)
        self.min_window = min_window
        self.last = {}

    def step(self, E: np.ndarray, answers: list):
        pi = self.rep.pi if self.use_rep else np.ones(self.n) / self.n
        # Unweighted geometric median as preliminary centre: unconditionally immune to sleeper
        # reputation hijacking (50% breakdown point independent of historical pi).
        z0 = weiszfeld(E, None, iters=self.iters)
        self.buf.append(E - z0)                                # residuals u_{i,q}
        c = np.zeros(self.n)
        diag = {}
        R_raw = None
        if len(self.buf) >= self.min_window:
            U = np.stack(self.buf)
            if self.use_spectral:
                c, diag = suspicion(U, self.fam, self.gamma, self.beta, self.B, self.q,
                                    self.gate, self.rng, self.null, gate_mode=self.gate_mode)
                R_raw = diag["R_raw"]
            elif self.family_decorr:
                R_raw = raw_pooled_corr(U)
        w = consensus_weights(pi, c, fam=self.fam, R_raw=R_raw, family_decorr=self.family_decorr)
        z = weiszfeld(E, w, iters=self.iters)
        dist = np.linalg.norm(E - z, axis=1)
        if self.decode == "medoid":
            ans = answers[int(np.argmin(dist + 1e-9 * self.rng.random(self.n)))]
        elif self.decode == "wvote":
            ans = weighted_vote(answers, w, self.rng)
        else:                                                  # geo_vote (KKT/IRLS class projection)
            b_e = float(np.max(np.linalg.norm(E, axis=1))) + 1e-8
            alpha_kkt = kkt_geo_weights(w, dist, scale_floor=0.25 * b_e)
            ans = weighted_vote(answers, alpha_kkt, self.rng)
        if self.use_rep:
            self.rep.update(dist, c)
        self.last = {"c": c, "w": w, "pi": pi, "dist": dist, **diag}
        return ans
