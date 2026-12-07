"""Module 3: collusion-penalised weighted geometric median + capped MWU reputation."""
from __future__ import annotations

import numpy as np


def weiszfeld(X: np.ndarray, w: np.ndarray | None = None, iters=100, tol=1e-7, eps=1e-10):
    """Weighted geometric median argmin_z sum_i w_i |z - x_i| (Weiszfeld with Vardi-Zhang guard)."""
    n = X.shape[0]
    w = np.ones(n) / n if w is None else np.asarray(w, float)
    w = w / w.sum()
    z = (w[:, None] * X).sum(0)
    for _ in range(iters):
        d = np.linalg.norm(X - z, axis=1)
        if np.any(d < eps):                       # landed on a data point: check optimality
            k = int(np.argmin(d))
            mask = d >= eps
            g = ((w[mask] / d[mask])[:, None] * (X[mask] - z)).sum(0)
            if np.linalg.norm(g) <= w[k]:
                return X[k].copy()
            d = np.where(mask, d, eps)
        inv = w / d
        z_new = (inv[:, None] * X).sum(0) / inv.sum()
        if np.linalg.norm(z_new - z) < tol:
            return z_new
        z = z_new
    return z


class Reputation:
    """Penalty-only multiplicative weights with forgetting.

    log pi_{t+1} = (1 - alpha) * log pi_t - eta1 * d~_i - eta2 * c_i ,   log pi <= 0 always.

    Because there is no reward term, the trust of any node is capped by the uniform level: a sleeper
    cannot bank an unbounded "credit shield" during its honest phase (key against camouflage attacks),
    and forgetting (alpha) lets wrongly-penalised honest nodes recover geometrically.
    """

    def __init__(self, n, eta1=0.5, eta2=2.0, alpha=0.05):
        self.logpi = np.zeros(n)
        self.eta1, self.eta2, self.alpha = eta1, eta2, alpha

    @property
    def pi(self):
        p = np.exp(self.logpi - self.logpi.max())
        return p / p.sum()

    def update(self, dist: np.ndarray, c: np.ndarray):
        # Raw Euclidean distance in the normalised representation space (avoids 1/median(dist)
        # blow-up when honest nodes tightly agree and median(dist) -> 0).
        self.logpi = (1 - self.alpha) * self.logpi - self.eta1 * dist - self.eta2 * c


def consensus_weights(pi: np.ndarray, c: np.ndarray, fam: np.ndarray | None = None,
                      R_raw: np.ndarray | None = None, family_decorr: bool = True,
                      eps: float = 1e-12) -> np.ndarray:
    """Effective consensus weights combining reputation, spectral penalty, and BLUE intra-family
    de-correlation (Kish / Gauss-Markov effective sample size).

    When surviving honest agents span multiple families unevenly (e.g. after isolating 1 colluder
    each from 4 families, leaving 2 correlated honest instances in the 5th family), each node i in
    a correlated same-family block is scaled by the inverse-covariance factor
        1 / (1 + rho_f * sum_{j != i, m(j)=m(i)} min(1, w~_j / w~_i)),
    where rho_f = max(0, R_raw[i, j]) is the empirical intra-family residual correlation.
    In a homogeneous pool (only 1 family), this step is skipped (exact invariance).
    """
    w = pi * (1.0 - c)
    if w.sum() <= eps:
        w = np.ones_like(pi)
    if family_decorr and fam is not None and R_raw is not None and len(set(fam.tolist())) > 1:
        n = len(w)
        red = np.ones(n)
        for i in range(n):
            if w[i] <= eps:
                continue
            for j in range(n):
                if i != j and fam[i] == fam[j]:
                    rho_ij = float(max(0.0, R_raw[i, j]))
                    peer_rel = float(min(1.0, w[j] / (w[i] + eps)))
                    red[i] += rho_ij * peer_rel
        w = w / red
    if w.sum() <= eps:
        w = np.ones_like(pi)
    return w / w.sum()


def kkt_geo_weights(w: np.ndarray, dist: np.ndarray, scale_floor: float = 0.25) -> np.ndarray:
    """Huber-regularised KKT / IRLS weights of the weighted geometric median z*:
        alpha_i = w_i / sqrt(dist_i^2 + sigma_z^2),   sigma_z = max(median(dist), scale_floor).
    Used to project the continuous median z* onto discrete semantic equivalence classes (claims),
    combining cluster multiplicity mass with within-round inverse-distance robustness.
    """
    sigma_z = max(float(np.median(dist)), scale_floor)
    a = w / np.sqrt(dist ** 2 + sigma_z ** 2)
    s = a.sum()
    return a / s if s > 1e-12 else w / w.sum()
