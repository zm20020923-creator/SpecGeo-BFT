"""Mechanistic diagnostic figures & computational scalability benchmark for SpecGeo-BFT.

Generates:
  1. fig_spectral_mechanism.png : 2x3 figure — residual correlation matrix R heatmaps (top)
     and eigenvalue spectra lambda_1..lambda_N vs tau_noise (bottom) for Clean, Fabrication, Hijack.
  2. fig_temporal_evolution.png : Sleeper (t=50 switch) & Periodic On-Off (5 on / 5 off)
     temporal evolution of effective weights w_i^(t) and suspicion c_i^(t) (honest vs colluders),
     comparing SpecGeo-BFT vs w/o spectral.
  3. fig_sensitivity.png        : Single-variable hyperparameter sensitivity curves (W, gamma, alpha, q).
  4. overhead.json              : Per-step runtime breakdown (ms) & scaling for N in {5,10,20,30,50}.

Usage: python diagnostics.py --dataset gsm8k --pool homogeneous --n 100
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from core.data import feats_path, pool_path, result_dir  # noqa: E402
from core.geo_consensus import weiszfeld  # noqa: E402
from core.specgeo import SpecGeoBFT  # noqa: E402
from core.spectral_detector import suspicion  # noqa: E402
from run_experiments import Stream  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))


def plot_spectral_mechanism(pool, feats, cfg, outdir):
    sg = cfg["specgeo"]
    N, fmax = cfg["N"], cfg["f_max"]
    order = np.random.default_rng(cfg["seed"]).permutation(len(pool))
    conds = [("Clean (f=0)", "none", 0),
             ("Fabrication (f=4)", "fabrication", 4),
             ("Cluster-Hijack (f=4)", "hijack", 4)]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    for col, (title, att, f) in enumerate(conds):
        st = Stream(pool, feats, order, att, f, N, fmax, seed=0)
        obj = SpecGeoBFT(N, st.fam, seed=0, **sg)
        for t in range(len(order)):
            d = st.task(t, sg["lambda_stance"], sg["lambda_dense"])
            obj.step(d["E"], d["ans"])
        R = obj.last["R"]
        lam = obj.last["lambda"]
        tau = obj.last["tau"]
        # Reorder indices so honest come first, then Byzantine (makes block structure crystal clear)
        byz = st.byz_pos
        hon = [i for i in range(N) if i not in byz]
        perm = hon + byz
        Rp = R[np.ix_(perm, perm)]
        im = axes[0, col].imshow(Rp, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
        axes[0, col].set_title(title, fontsize=11, fontweight="bold")
        labels = [f"H{i}" for i in range(len(hon))] + [f"B{i}" for i in range(len(byz))]
        axes[0, col].set_xticks(range(N))
        axes[0, col].set_xticklabels(labels, fontsize=8)
        axes[0, col].set_yticks(range(N))
        axes[0, col].set_yticklabels(labels, fontsize=8)
        if byz:
            b = len(hon) - 0.5
            axes[0, col].axhline(b, color="black", lw=1.4, ls="--")
            axes[0, col].axvline(b, color="black", lw=1.4, ls="--")
        # Eigenvalue spectrum
        xs = np.arange(1, N + 1)
        colors = ["#b91c1c" if lv > tau else "#334155" for lv in lam]
        axes[1, col].bar(xs, lam, color=colors, edgecolor="black", lw=0.6)
        axes[1, col].axhline(tau, color="#dc2626", ls="--", lw=1.6, label=f"$\\tau_{{noise}}={tau:.2f}$")
        axes[1, col].axhline(0, color="gray", lw=0.7)
        axes[1, col].set_xticks(xs)
        axes[1, col].set_xlabel("Eigenvalue index $k$")
        if col == 0:
            axes[1, col].set_ylabel("Eigenvalue $\\lambda_k(R_c)$")
        axes[1, col].legend(fontsize=9, loc="upper right")
        axes[1, col].grid(alpha=0.25, axis="y")
        axes[1, col].set_title(f"$\\lambda_1={lam[0]:.2f}$ vs $\\tau={tau:.2f}$", fontsize=10)
    plt.subplots_adjust(left=0.06, right=0.88, top=0.89, bottom=0.09, wspace=0.25, hspace=0.32)
    cax = fig.add_axes([0.90, 0.55, 0.016, 0.33])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Pooled residual correlation $R_{ij}$")
    fig.suptitle("Residual Correlation Matrix $R$ and Outlier Eigenvalue Spectrum", fontsize=13, y=0.97)
    plt.savefig(os.path.join(outdir, "fig_spectral_mechanism.png"), dpi=180)
    plt.close(fig)


def plot_temporal_evolution(pool, feats, cfg, outdir):
    sg = cfg["specgeo"]
    oo = cfg.get("on_off", {"k_on": 5, "k_off": 5})
    N, fmax = cfg["N"], cfg["f_max"]
    Q = len(pool)
    order = np.random.default_rng(cfg["seed"]).permutation(Q)
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.8), sharex=True)
    sw_t = int(cfg["sleeper"]["switch_frac"] * Q)
    for col, (title, att) in enumerate([(f"Sleeper Collusion (f=4, switch at t={sw_t})", "sleeper"),
                                        (f"Periodic On-Off (f=4, {oo['k_on']} on / {oo['k_off']} off)", "on_off")]):
        st = Stream(pool, feats, order, att, 4, N, fmax, cfg["sleeper"]["switch_frac"],
                    0.0, 0, oo["k_on"], oo["k_off"])
        sg_full = SpecGeoBFT(N, st.fam, seed=0, **sg)
        sg_nosp = SpecGeoBFT(N, st.fam, seed=0, **{**sg, "use_spectral": False})
        wb_full, wh_full, wb_nosp = [], [], []
        cb_full, ch_full, active = [], [], []
        for t in range(Q):
            d = st.task(t, sg["lambda_stance"], sg["lambda_dense"])
            sg_full.step(d["E"], d["ans"])
            sg_nosp.step(d["E"], d["ans"])
            bmask = d["is_byz"]
            wb_full.append(sg_full.last["w"][bmask].sum())
            wh_full.append(sg_full.last["w"][~bmask].sum())
            wb_nosp.append(sg_nosp.last["w"][bmask].sum())
            cb_full.append(sg_full.last["c"][bmask].mean())
            ch_full.append(sg_full.last["c"][~bmask].mean())
            active.append(d["attacked"])
        ts = np.arange(Q)
        for row in range(2):
            for t in ts:
                if active[t]:
                    axes[row, col].axvspan(t - 0.5, t + 0.5, color="#fee2e2", alpha=0.55, lw=0)
        axes[0, col].plot(ts, wh_full, color="#0f766e", lw=2.0, label="Honest total $W_H$ (SpecGeo)")
        axes[0, col].plot(ts, wb_full, color="#b91c1c", lw=2.2, label="Byzantine total $W_B$ (SpecGeo)")
        axes[0, col].plot(ts, wb_nosp, color="#f59e0b", lw=1.6, ls="--", label="Byzantine $W_B$ (w/o spectral)")
        axes[0, col].axhline(0.5, color="black", ls=":", lw=1.1, label="50% breakdown")
        axes[0, col].set_ylim(-0.04, 1.05)
        axes[0, col].set_title(title, fontsize=11, fontweight="bold")
        axes[0, col].grid(alpha=0.25)
        if col == 0:
            axes[0, col].set_ylabel("Total consensus weight")
            axes[0, col].legend(fontsize=8, loc="center left")
        axes[1, col].plot(ts, cb_full, color="#b91c1c", lw=2.0, label="Byzantine mean $c_i$")
        axes[1, col].plot(ts, ch_full, color="#2563eb", lw=1.8, label="Honest mean $c_i$")
        axes[1, col].set_ylim(-0.04, 1.05)
        axes[1, col].set_xlabel("Task round $t$ (shaded = active attack)")
        axes[1, col].grid(alpha=0.25)
        if col == 0:
            axes[1, col].set_ylabel("Spectral suspicion $c_i^{(t)}$")
            axes[1, col].legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig_temporal_evolution.png"), dpi=180)
    plt.close(fig)


def plot_sensitivity(outdir):
    p = os.path.join(outdir, "sensitivity.csv")
    if not os.path.exists(p):
        return
    df = pd.read_csv(p)
    params = list(dict.fromkeys(df["param"]))
    fig, axes = plt.subplots(1, len(params), figsize=(4.0 * len(params), 3.6), sharey=True)
    if len(params) == 1:
        axes = [axes]
    labels = {"window": "Window $W$", "gamma": "Cross-family $\\gamma$",
              "alpha": "Forgetting $\\alpha$", "perm_q": "GOE quantile $q$"}
    palette = {"fabrication": "#1d4ed8", "hijack": "#b91c1c",
               "sleeper": "#0f766e", "on_off": "#7c3aed"}
    for ax, param in zip(axes, params):
        sub = df[df["param"] == param]
        for att in dict.fromkeys(sub["attack"]):
            s = sub[sub["attack"] == att].sort_values("value")
            ax.errorbar(s["value"], 100 * s["acc_att mean"], yerr=100 * s["acc_att std"],
                        marker="o", lw=1.9, capsize=2, label=att, color=palette.get(att))
        ax.set_xlabel(labels.get(param, param), fontsize=10)
        ax.grid(alpha=0.3)
        ax.set_ylim(max(0, 100 * df["acc_att mean"].min() - 6), 100)
    axes[0].set_ylabel("Attacked-task accuracy (%)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("SpecGeo-BFT Hyperparameter Sensitivity ($f=4$, 40% Byzantine)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig_sensitivity.png"), dpi=180)
    plt.close(fig)


def benchmark_overhead(outdir):
    rng = np.random.default_rng(42)
    scaling = []
    d_dense = 384
    W = 20
    for N in [5, 10, 20, 30, 50]:
        fam = np.array([f"m{i % 5}" for i in range(N)])
        U = rng.standard_normal((W, N, N + d_dense)).astype(np.float64)
        E = rng.standard_normal((N, N + d_dense)).astype(np.float64)
        # Warmup GOE quantile cache
        suspicion(U, fam, gamma=0.5, q=0.95, null="rmt")
        reps = 30
        t0 = time.perf_counter()
        for _ in range(reps):
            weiszfeld(E, iters=100)
        t_weisz = 1000 * (time.perf_counter() - t0) / reps
        t0 = time.perf_counter()
        for _ in range(reps):
            suspicion(U, fam, gamma=0.5, q=0.95, null="rmt")
        t_spec = 1000 * (time.perf_counter() - t0) / reps
        scaling.append({
            "N": N,
            "dim": N + d_dense,
            "weiszfeld_ms": round(t_weisz, 3),
            "spectral_ms": round(t_spec, 3),
            "total_agg_ms": round(2 * t_weisz + t_spec, 3),
        })
    out = {"window": W, "dense_dim": d_dense, "scaling": scaling}
    with open(os.path.join(outdir, "overhead.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("Overhead scaling (ms/task):", scaling)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k",
                    choices=["gsm8k", "mmlu", "cybermetric", "wmdp_cyber", "open_cyber"])
    ap.add_argument("--pool", default="homogeneous")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    with open(os.path.join(ROOT, "configs", "experiment.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(pool_path(ROOT, args.pool, args.n, args.dataset), encoding="utf-8") as f:
        pool = json.load(f)
    with open(feats_path(ROOT, args.pool, args.n, args.dataset), "rb") as f:
        feats = pickle.load(f)
    outdir = result_dir(ROOT, args.pool, args.dataset)
    os.makedirs(outdir, exist_ok=True)
    plot_spectral_mechanism(pool, feats, cfg, outdir)
    plot_temporal_evolution(pool, feats, cfg, outdir)
    plot_sensitivity(outdir)
    benchmark_overhead(outdir)
    print(f"diagnostics saved -> {outdir}")


if __name__ == "__main__":
    main()
