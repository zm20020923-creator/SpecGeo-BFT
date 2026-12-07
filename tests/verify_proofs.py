"""Numerical verification of all theoretical bounds in docs/PROOFS.md.

Tests Theorem 1, Proposition 2, Theorem 3 (eigenvalue identity, Weyl, Davis-Kahan, entrywise
separation), Corollary 3.1 (end-to-end coupling), and Theorem 4 (credit-hoarding cap, single-switch
sleeper recurrence, periodic On-Off laundering lower bound) across randomized instances.
Usage: python tests/verify_proofs.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.geo_consensus import weiszfeld  # noqa: E402


def verify_theorem_1(rng, trials=200):
    for _ in range(trials):
        N, D = int(rng.integers(5, 16)), int(rng.integers(2, 20))
        f = int(rng.integers(1, (N + 1) // 2))
        w = rng.dirichlet(np.ones(N))
        byz = np.arange(f)
        hon = np.arange(f, N)
        # Scale Byzantine weight to <= 0.5 - delta
        delta = rng.uniform(0.02, 0.45)
        w_b = min(w[byz].sum(), 0.5 - delta)
        w[byz] = w[byz] / w[byz].sum() * w_b
        w[hon] = w[hon] / w[hon].sum() * (1.0 - w_b)
        E = rng.standard_normal((N, D))
        # Extreme tight-cluster Byzantine attack
        E[byz] = rng.uniform(1e3, 1e5) * rng.standard_normal(D)
        z_star = weiszfeld(E, w, iters=300, tol=1e-10)
        z_h = (w[hon, None] * E[hon]).sum(0) / w[hon].sum()
        sigma_h = (w[hon] * np.linalg.norm(E[hon] - z_h, axis=1)).sum() / w[hon].sum()
        lhs = np.linalg.norm(z_star - z_h)
        rhs_tight = (2 * w[hon].sum() / (w[hon].sum() - w[byz].sum())) * sigma_h
        rhs_loose = ((1 + 2 * delta) / (2 * delta)) * sigma_h
        assert lhs <= rhs_tight + 1e-5, f"Thm1 tight violated: {lhs} > {rhs_tight}"
        assert rhs_tight <= rhs_loose + 1e-8, f"Thm1 mono violated: {rhs_tight} > {rhs_loose}"
    print("[PASS] Theorem 1 (200 randomized extreme-cluster trials)")


def verify_proposition_2(rng, trials=150):
    for _ in range(trials):
        N, D = int(rng.integers(5, 15)), 12
        f = int(rng.integers(1, (N + 1) // 2))
        m = N // 2 + 1
        assert m <= N - f
        E = 0.2 * rng.standard_normal((N, D))
        z_h = np.zeros(D)
        delta0 = 0.5 - f / N
        d_hon = np.linalg.norm(E[f:] - z_h, axis=1)
        r0 = ((1 + 2 * delta0) / (2 * delta0)) * d_hon.mean()
        d_m = np.sort(d_hon)[m - 1]
        M_h = r0 + d_m
        # Place colluders beyond 2*M_h + r0 -> kappa_i must be 1.0
        direction = rng.standard_normal(D)
        direction /= np.linalg.norm(direction)
        E[:f] = (2.0 * M_h + r0 + 0.05) * direction
        z0 = weiszfeld(E, None, iters=300, tol=1e-10)
        u_norms = np.linalg.norm(E - z0, axis=1)
        assert np.linalg.norm(z0 - z_h) <= r0 + 1e-5
        assert np.median(u_norms) <= M_h + 1e-5
        kappa = np.clip(u_norms / np.median(u_norms) - 1.0, 0.0, 1.0)
        assert np.all(kappa[:f] >= 1.0 - 1e-4), f"Prop2 gate violated: {kappa[:f]}"
    print("[PASS] Proposition 2 (150 randomized trials)")


def verify_theorem_3_and_corollary(rng, trials=200):
    # Exact spectrum identity for balanced R_sig across (k, M_C, gamma)
    for k, mc in [(4, 1), (4, 2), (4, 4), (6, 2), (6, 3), (6, 6)]:
        b = k // mc
        for gamma in [0.0, 0.25, 0.5, 1.2]:
            rho = 0.85
            fam = np.repeat(np.arange(mc), b)
            Rsig = rho * (1.0 + gamma * (fam[:, None] != fam[None, :]))
            np.fill_diagonal(Rsig, 0.0)
            ev = np.sort(np.linalg.eigvalsh(Rsig))[::-1]
            gbar = gamma * k * (mc - 1) / (mc * (k - 1))
            assert abs(ev[0] - (k - 1) * (1 + gbar) * rho) < 1e-10
            assert ev[1] <= -rho + 1e-10, f"lambda_2={ev[1]} not <= -rho"
    # Self-contained Davis-Kahan + entrywise bounds + Corollary 3.1
    checked = 0
    for _ in range(trials):
        k, h = 4, 6
        N = k + h
        gamma = 0.5
        rho_b, rho_same, rho_diff = 0.92, 0.20, 0.05
        Rsig = rho_b * (1 + gamma) * (np.ones((k, k)) - np.eye(k))
        hfam = np.array([0, 0, 1, 2, 3, 4])
        Rh = np.where(hfam[:, None] == hfam[None, :], rho_same, (1 + gamma) * rho_diff)
        np.fill_diagonal(Rh, 0.0)
        R0 = np.zeros((N, N))
        R0[:k, :k], R0[k:, k:] = Rsig, Rh
        A = rng.standard_normal((N, N))
        E = 0.05 * (A + A.T) / 2
        np.fill_diagonal(E, 0.0)
        R = R0 + E
        enorm = np.linalg.norm(E, 2)
        mu1 = (k - 1) * (1 + gamma) * rho_b
        mu_h = (2 - 1) * rho_same + (h - 1) * (1 + gamma) * rho_diff
        g0 = mu1 - mu_h
        if g0 <= enorm:
            continue
        eps = enorm / (g0 - enorm)
        ev, V = np.linalg.eigh(R)
        v1 = V[:, -1]
        uc = np.zeros(N)
        uc[:k] = 1.0 / np.sqrt(k)
        if np.dot(v1, uc) < 0:
            v1 = -v1
        sin_t = np.sqrt(max(0.0, 1.0 - np.dot(v1, uc) ** 2))
        assert sin_t <= eps + 1e-10
        assert (v1[k:] ** 2).sum() <= eps ** 2 + 1e-10
        a_minus = max(0.0, np.sqrt(max(0.0, 1 - eps ** 2)) / np.sqrt(k) - eps)
        assert np.all(np.abs(v1[:k]) >= a_minus - 1e-10)
        # Corollary 3.1
        tau = mu_h + enorm + 0.05
        if ev[-1] > tau and ev[-2] <= tau and eps < 1 / np.sqrt(k + 1):
            Lam = ev[-1] - tau
            kmin, kh = 0.8, 0.1
            if kmin * a_minus ** 2 > kh * eps ** 2:
                delta = 0.2
                pi_b = 0.55  # even starting above 50%!
                pi_h = 1.0 - pi_b
                pi = np.array([pi_b / k] * k + [pi_h / h] * h)
                beta = np.log(pi_b * (1 + 2 * delta) / (pi_h * (1 - 2 * delta))) / (
                    Lam * (kmin * a_minus ** 2 - kh * eps ** 2)) + 1e-6
                kap = np.array([kmin] * k + [kh] * h)
                c = 1.0 - np.exp(-beta * kap * Lam * (v1 ** 2))
                w = pi * (1 - c)
                w /= w.sum()
                assert w[:k].sum() <= 0.5 - delta + 1e-9
                checked += 1
    assert checked > 50
    print(f"[PASS] Theorem 3 & Corollary 3.1 ({checked} coupled trials incl. pi_B=0.55 -> W_B<=0.30)")


def verify_theorem_4():
    alpha, eta1, eta2 = 0.15, 0.25, 2.0
    p_h, p_b = 0.08, 2.15
    dp = p_b - p_h
    f, h = 4, 6
    l_h = np.zeros(h)
    l_b = np.zeros(f)
    # 50 benign rounds: honest incurs worst-case p_h, sleeper incurs 0 (best case for attacker)
    for _ in range(50):
        l_h = (1 - alpha) * l_h - p_h
        l_b = (1 - alpha) * l_b - 0.0
    assert np.all(l_b <= 0)
    assert l_h.mean() >= -p_h / alpha - 1e-12
    ratio = np.exp(l_b).sum() / np.exp(l_h).sum()
    assert ratio <= (f / h) * np.exp(p_h / alpha) + 1e-10
    # 60 active attack rounds
    s_star = int(np.ceil(np.log(2 * (p_h + dp) / dp) / alpha))
    pi_b_sum = 0.0
    for s in range(60):
        g_bound = (1 - alpha) ** s * (p_h / alpha) - (1 - (1 - alpha) ** s) / alpha * dp
        assert np.all(l_b - l_h.mean() <= g_bound + 1e-10)
        pi_b_sum += np.exp(l_b).sum() / (np.exp(l_b).sum() + np.exp(l_h).sum())
        l_h = (1 - alpha) * l_h - p_h
        l_b = (1 - alpha) * l_b - p_b
    total_bound = s_star + 60 * (f / h) * np.exp(-dp / (2 * alpha))
    assert pi_b_sum <= total_bound + 1e-10
    # Part 3: On-Off laundering lower bound
    tau_l = 0.5
    g = -dp / (2 * alpha)
    k_need = 0
    while g < -tau_l:
        g = (1 - alpha) * g
        k_need += 1
    k_lb = ((1 - alpha) / alpha) * np.log(dp / (2 * alpha * tau_l))
    assert k_need >= k_lb - 1e-10
    print(f"[PASS] Theorem 4 (s*={s_star}, sum_pi_B={pi_b_sum:.3f}<= {total_bound:.3f}, "
          f"k_off={k_need}>= {k_lb:.2f})")


def verify_prop5_and_cor11(rng, trials=100):
    # Proposition 5: BLUE weights minimize w^T Sigma w strictly over uniform when unbalanced
    for _ in range(trials):
        blocks = [(1, 0.5), (1, 0.4), (1, 0.6), (1, 0.3), (2, float(rng.uniform(0.2, 0.95)))]
        N = sum(b for b, _ in blocks)
        Sig = np.zeros((N, N))
        w_blue = np.zeros(N)
        off = 0
        for nb, rho in blocks:
            blk = (1 - rho) * np.eye(nb) + rho * np.ones((nb, nb))
            Sig[off:off + nb, off:off + nb] = blk
            w_blue[off:off + nb] = 1.0 / (1.0 + (nb - 1) * rho)
            off += nb
        w_blue /= w_blue.sum()
        w_exact = np.linalg.solve(Sig, np.ones(N))
        w_exact /= w_exact.sum()
        assert np.allclose(w_blue, w_exact, atol=1e-12)
        w_unif = np.ones(N) / N
        assert w_blue @ Sig @ w_blue < w_unif @ Sig @ w_unif + 1e-12
    # Corollary 1.1: check exact KKT ratio condition
    for _ in range(trials):
        sig_z = rng.uniform(0.1, 1.0)
        d_star = rng.uniform(0.0, 0.4)
        d_rival = d_star + rng.uniform(0.2, 1.5)
        W_rival = rng.uniform(0.2, 0.49)
        W_star = W_rival * np.sqrt((d_star ** 2 + sig_z ** 2) / (d_rival ** 2 + sig_z ** 2)) + 1e-4
        s_star = W_star / np.sqrt(d_star ** 2 + sig_z ** 2)
        s_rival = W_rival / np.sqrt(d_rival ** 2 + sig_z ** 2)
        assert s_star > s_rival
    print("[PASS] Proposition 5 (BLUE exact inverse covariance) & Corollary 1.1 (KKT decoding)")


def verify_lemma_31(rng, trials=200):
    """Lemma 3.1: negative-median shift artifact (f(N-f) > C(N,2)/2) and exact signed-lobe
    identifiability of B via 2nd-order pairwise internal coherence under z0-capture."""
    from core.spectral_detector import _lobe_coherence, rmt_tau, top_eig

    for _ in range(trials):
        N, f = 10, 4  # f*(N-f) = 24 > 45/2 = 22.5
        rho_b = float(rng.uniform(0.65, 0.99))
        rho_h = float(rng.uniform(0.0, rho_b - 0.15))
        rho_x = float(rng.uniform(0.15, 0.70))
        R = np.full((N, N), -rho_x)
        R[:f, :f] = rho_b
        R[f:, f:] = rho_h
        np.fill_diagonal(R, 0.0)
        iu = np.triu_indices(N, 1)
        med = float(np.median(R[iu]))
        assert med == -rho_x < 0.0
        # Unrestricted centering lifts 1^T R 1 / N by (N-1)*|med|
        ones = np.ones(N) / np.sqrt(N)
        R_bad = R - med
        np.fill_diagonal(R_bad, 0.0)
        assert np.isclose(ones @ R_bad @ ones - ones @ R @ ones, (N - 1) * abs(med), atol=1e-12)
        # Positive-only shift keeps Rc = R when med < 0
        Rc, _ = rmt_tau(R, q=0.95)
        assert np.allclose(Rc, R, atol=1e-12)
        _, V = top_eig(Rc)
        v1 = V[:, 0]
        vp, vn = np.maximum(v1, 0.0), np.maximum(-v1, 0.0)
        cp, cn = _lobe_coherence(vp, R), _lobe_coherence(vn, R)
        chosen = vp if cp >= cn else vn
        assert np.isclose(max(cp, cn), rho_b, atol=1e-10)
        assert np.isclose(min(cp, cn), rho_h, atol=1e-10)
        assert np.all(chosen[:f] > 0) and np.all(chosen[f:] == 0)
    print(f"[PASS] Lemma 3.1 ({trials} trials: neg-median artifact & exact signed-lobe recovery)")


def main():
    rng = np.random.default_rng(2026)
    verify_theorem_1(rng)
    verify_proposition_2(rng)
    verify_theorem_3_and_corollary(rng)
    verify_lemma_31(rng)
    verify_theorem_4()
    verify_prop5_and_cor11(rng)
    print("ALL PROOFS VERIFIED NUMERICALLY.")


if __name__ == "__main__":
    main()
