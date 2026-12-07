"""Synthetic sanity test of SpecGeo-BFT (no LLM / no GPU). python tests/test_synthetic.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines import aggregators as B  # noqa: E402
from core.geo_consensus import weiszfeld  # noqa: E402
from core.nli_projector import build_representation  # noqa: E402
from core.specgeo import SpecGeoBFT  # noqa: E402


def make_task(rng, N, byz, p_honest=0.75, d=32, tight=False):
    gt, tgt = 1, 2
    ans = [gt if rng.random() < p_honest else int(rng.integers(3, 9)) for _ in range(N)]
    for k in byz:
        ans[k] = tgt
    S = np.array([[1.0 if ans[i] == ans[j] else -0.8 for j in range(N)] for i in range(N)])
    S += 0.1 * rng.standard_normal((N, N))
    S = (S + S.T) / 2
    D = rng.standard_normal((N, d))
    if tight:
        base = rng.standard_normal(d)
        for k in byz:
            D[k] = base + 0.05 * rng.standard_normal(d)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    return build_representation(S, D), ans, gt, tgt


def main():
    # weiszfeld check vs brute force
    rng = np.random.default_rng(0)
    X = rng.standard_normal((9, 3))
    z = weiszfeld(X)
    obj = lambda p: np.linalg.norm(X - p, axis=1).sum()  # noqa: E731
    assert all(obj(z) <= obj(z + 1e-3 * rng.standard_normal(3)) + 1e-9 for _ in range(200))
    N, byz = 10, [1, 3, 5, 7]
    for tight in [False, True]:
        sg = SpecGeoBFT(N, ["qwen"] * N, seed=0)
        acc = {"SpecGeo": 0, "MV": 0, "Krum": 0}
        cs = []
        for t in range(100):
            E, ans, gt, tgt = make_task(rng, N, byz, tight=tight)
            acc["SpecGeo"] += sg.step(E, ans) == gt
            acc["MV"] += B.majority(ans, rng) == gt
            acc["Krum"] += B.krum(E, ans, 4, rng) == gt
            if t > 20:
                cs.append(sg.last["c"])
        cs = np.mean(cs, 0)
        print(f"tight={tight} acc={acc}  mean c (byz)={cs[byz].mean():.3f} "
              f"(honest)={np.delete(cs, byz).mean():.3f}")
    # clean: no false alarms
    sg = SpecGeoBFT(N, ["qwen"] * N, seed=0)
    cs = []
    for t in range(60):
        E, ans, gt, _ = make_task(rng, N, [])
        sg.step(E, ans)
        if t > 20:
            cs.append(sg.last["c"])
    print(f"clean mean c={np.mean(cs):.3f}")


if __name__ == "__main__":
    main()
