"""Module 2: Residual Spectral Collusion Detection.

Improvements over the initial draft (see docs/METHOD.md):
  * window-pooled correlation  R_ij = sum_q <u_iq,u_jq> / sqrt(sum_q|u_iq|^2 sum_q|u_jq|^2)
    (well-conditioned; the per-task cosine of near-zero honest residuals is pure noise),
  * tau_noise from a *robust random-matrix null* (default): common mode removed by the median
    off-diagonal, noise level sigma by MAD (robust to a small collusion block), threshold =
    sigma x finite-N GOE lambda_max quantile (BBP-style spike test, no labels, no calibration set).
    A task-permutation null is kept as an ablation; NOTE it is blind to *task-invariant* collusion
    directions (colluders always "support B / oppose H"), which permutation preserves,
  * multi-spike scoring over all eigenvalues above tau (handles several collusion groups),
  * suspicion c_i = 1 - exp(-beta * s_i) so that c_i = 0 when there is no spike
    (the draft's sigmoid gave c_i = 0.5 for everyone in the clean case),
  * deviation gate: collusion = synchronised AND deviant from the robust centre.
"""
from __future__ import annotations

import numpy as np


def raw_pooled_corr(U: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Unweighted zero-diagonal pooled residual correlation R_raw in [-1, 1]^{N x N}."""
    G = np.einsum("qid,qjd->ij", U, U)                     # sum_q <u_iq, u_jq>
    nrm = np.sqrt(np.clip(np.diag(G), 0, None))
    R = G / (np.outer(nrm, nrm) + eps)
    np.fill_diagonal(R, 0.0)
    return R


def pooled_corr(U: np.ndarray, fam: np.ndarray, gamma: float, eps: float = 1e-8) -> np.ndarray:
    """U: (W, N, D) residuals. Returns zero-diagonal (N, N) synchrony matrix.

    Positive-only cross-family amplification: only *positive* cross-family residual synchrony
    (collusion signal) is amplified by (1 + gamma), avoiding distortion of negative anti-correlated
    pairs and preventing unnecessary inflation of the MAD null scale.
    """
    R = raw_pooled_corr(U, eps)
    if gamma:
        diff = (fam[:, None] != fam[None, :]).astype(float)
        R = R + gamma * diff * np.maximum(0.0, R)
    np.fill_diagonal(R, 0.0)
    return R


def top_eig(R):
    lam, V = np.linalg.eigh(R)
    order = np.argsort(lam)[::-1]
    return lam[order], V[:, order]


def permutation_tau(U, fam, gamma, B=200, q=0.95, rng=None):
    rng = rng or np.random.default_rng(0)
    W, N, _ = U.shape
    if W < 2:
        return np.inf
    # Gram trick: only the (W*N) x (W*N) inner products are needed, computed once.
    Gfull = np.einsum("qid,pjd->qipj", U, U)                  # (W, N, W, N)
    nrm = np.sqrt(np.clip(np.einsum("qiqi->i", Gfull), 0, None))   # permutation-invariant norms
    scale = np.outer(nrm, nrm) + 1e-8
    diff = (fam[:, None] != fam[None, :]).astype(float) if gamma else None
    perms = np.argsort(rng.random((B, N, W)), axis=-1)        # (B, N, W) independent per node
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    Pi, Pj = perms[:, ii], perms[:, jj]                        # (B, N, N, W)
    # G_b[i,j] = sum_q Gfull[P_b[i,q], i, P_b[j,q], j]
    Gb = Gfull[Pi, ii[None, :, :, None], Pj, jj[None, :, :, None]].sum(-1)   # (B, N, N)
    Rb = Gb / scale
    if gamma:
        Rb = Rb + gamma * diff[None, :, :] * np.maximum(0.0, Rb)
    Rb[:, np.arange(N), np.arange(N)] = 0.0
    lam1 = np.linalg.eigvalsh(Rb)[:, -1]
    return float(np.quantile(lam1, q))


_GOE_Q = {}


def goe_edge_quantile(N, q=0.95, sims=4000, seed=123):
    """q-quantile of lambda_max for an N x N zero-diagonal symmetric matrix with N(0,1) entries."""
    key = (N, q)
    if key not in _GOE_Q:
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((sims, N, N))
        A = np.triu(A, 1)
        A = A + np.transpose(A, (0, 2, 1))
        _GOE_Q[key] = float(np.quantile(np.linalg.eigvalsh(A)[:, -1], q))
    return _GOE_Q[key]


def rmt_tau(R, q=0.95):
    """Robust random-matrix null: remove *positive-only* common mode max(0, median(off(R)))
    so that subtracting a negative cross-block median (which occurs whenever f(N-f) > N(N-1)/4)
    never injects a spurious rank-1 all-ones positive mode, estimate the noise level sigma by
    MAD of off-diagonal entries, and scale the finite-N GOE edge quantile.
    Returns (R_centered, tau)."""
    N = R.shape[0]
    iu = np.triu_indices(N, 1)
    off = R[iu]
    med = float(np.median(off))
    shift = max(0.0, med)
    Rc = R - shift
    np.fill_diagonal(Rc, 0.0)
    sigma = 1.4826 * float(np.median(np.abs(off - med))) + 1e-6
    return Rc, sigma * goe_edge_quantile(N, q)


def _lobe_coherence(w: np.ndarray, M: np.ndarray) -> float:
    """Normalized pairwise 2nd-order synchrony within a signed eigenvector lobe w >= 0."""
    p = w ** 2
    den = float(p.sum() ** 2 - (p ** 2).sum())
    if den <= 1e-10:
        return -np.inf
    return float((p @ M @ p) / den)


def suspicion(U: np.ndarray, fam: np.ndarray, gamma=0.5, beta=8.0, B=200, q=0.95,
              deviation_gate=True, rng=None, null="rmt", gate_mode="lobe"):
    """Returns (c in [0,1]^N, diagnostics).

    gate_mode:
      * 'lobe' (default, pure 2nd-order): resolves the ±v_k eigenvector sign ambiguity by
        comparing the pairwise internal coherence of v_k^+ and v_k^- on R, weighting the
        more coherent lobe by its relative excess coherence margin (hi - max(lo, 0)) / hi.
        Remains invariant even when low-cardinality honest accidental alignment pulls z0
        toward a tight Byzantine clone cluster (zero extra tunable hyperparameters).
      * 'dev' (ablation, legacy 1st-order): multiplies unsigned v_k^2 by excess residual
        norm clip(dev / median(dev) - 1, 0, 1).
      * When deviation_gate=False: raw unsigned (lam_k - tau) * v_k^2.
    """
    W, N, _ = U.shape
    R_raw = raw_pooled_corr(U)
    if gamma:
        diff = (fam[:, None] != fam[None, :]).astype(float)
        R = R_raw + gamma * diff * np.maximum(0.0, R_raw)
    else:
        R = R_raw.copy()
    np.fill_diagonal(R, 0.0)
    if null == "perm":
        tau = permutation_tau(U, fam, gamma, B=B, q=q, rng=rng)
        Rc = R
    else:
        Rc, tau = rmt_tau(R, q)
    lam, V = top_eig(Rc)
    s = np.zeros(N)
    if deviation_gate and gate_mode == "lobe":
        for k in range(N):
            if lam[k] <= tau:
                break
            v = V[:, k]
            vp = np.maximum(v, 0.0)
            vn = np.maximum(-v, 0.0)
            cp = _lobe_coherence(vp, R)
            cn = _lobe_coherence(vn, R)
            chosen, hi, lo = (vp, cp, cn) if cp >= cn else (vn, cn, cp)
            if hi <= 0.0:
                continue
            margin = float(np.clip((hi - max(lo, 0.0)) / (hi + 1e-8), 0.0, 1.0))
            s += (lam[k] - tau) * (chosen ** 2) * margin
    else:
        for k in range(N):
            if lam[k] <= tau:
                break
            s += (lam[k] - tau) * V[:, k] ** 2
        if deviation_gate and gate_mode == "dev":
            dev = np.sqrt((U ** 2).sum(-1)).mean(0)           # mean residual norm per node
            med = np.median(dev) + 1e-8
            kappa = np.clip(dev / med - 1.0, 0.0, 1.0)        # excess deviation over median
            s = s * kappa
    c = 1.0 - np.exp(-beta * s)
    return c, {"lambda": lam, "tau": tau, "R": R, "R_raw": R_raw}
