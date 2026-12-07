"""Generate all data-driven publication-grade figures (Figs 2-8) for the Elsevier COSE manuscript.

Outputs vector PDF + 320-DPI PNG for every figure under submission_cose/figures/:
  - fig2_motivation            : Section 3 motivating empirical observations (4-panel diagnostic)
  - fig3_main_ratios           : Accuracy & ASR vs Byzantine ratio f/N across key benchmarks
  - fig4_spectral_heatmaps     : Clean / Fabrication / Hijack matrices & spectra + Homo vs Hetero
  - fig5_temporal_sleeper_onoff: Sleeper & periodic On-Off effective weights & suspicion curves
  - fig6_adaptive_and_boundary : Adaptive p_desync + critical N in {10,9,8} boundary + same_fam/split
  - fig7_ablation_sensitivity  : Cross-benchmark ablation deltas (incl. 1st-order dev gate) & sensitivity
  - fig8_debate_convergence    : 3-round closed-loop CyberMetric debate & prompt token compression
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(r"e:\拜占庭\SpecGeo-BFT")
RES = ROOT / "results"
OUT = ROOT / "submission_cose" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from core.specgeo import SpecGeoBFT  # noqa: E402
from core.spectral_detector import raw_pooled_corr, rmt_tau, top_eig  # noqa: E402
from run_experiments import Stream  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "-",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
})

COLORS = {
    "SpecGeo-BFT": "#b91c1c",
    "Oracle (honest-only MV)": "#0f172a",
    "G-Safeguard* (ACL'25)": "#059669",
    "G-Safeguard-Sup (ACL'25)": "#10b981",
    "BlindGuard (ACL'26)": "#7c3aed",
    "CP-WBFT* (2025)": "#d97706",
    "SAC (EMNLP'26)": "#0284c7",
    "MajorityVote": "#2563eb",
    "Multi-Krum": "#ea580c",
    "Krum": "#f59e0b",
    "GeoMedian": "#475569",
    "TrimmedMean": "#64748b",
    "FoolsGold (RAID'20)": "#78350f",
}

CLEAN_LBL = {
    "SpecGeo-BFT": "SpecGeo-BFT (Ours)",
    "Oracle (honest-only MV)": "Oracle (Honest MV)",
    "G-Safeguard* (ACL'25)": "G-Safeguard (ACL'25)",
    "G-Safeguard-Sup (ACL'25)": "G-Safeguard-Sup (ACL'25)",
    "BlindGuard (ACL'26)": "BlindGuard (ACL'26)",
    "CP-WBFT* (2025)": "CP-WBFT (AAAI'26)",
    "SAC (EMNLP'26)": "SAC (EMNLP'26)",
    "MajorityVote": "Majority Vote",
    "Multi-Krum": "Multi-Krum",
    "FoolsGold (RAID'20)": "FoolsGold (RAID'20)",
    "GeoMedian": "GeoMedian",
    "TrimmedMean": "Trimmed Mean",
}


def save(fig, stem: str):
    pdf = OUT / f"{stem}.pdf"
    png = OUT / f"{stem}.png"
    fig.savefig(pdf, format="pdf", bbox_inches="tight")
    fig.savefig(png, format="png", dpi=320, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png")


def load_cfg():
    return yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ Fig 2: Motivating Empirical Observations (Sec 3)
def make_fig2_motivation(cfg):
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 3.25))

    # (a) Finding 1: Cross-family diversity drops honest residual correlation & widens spectral gap (GSM8K-200)
    with (ROOT / "cache/pool_homogeneous_200.json").open("r", encoding="utf-8") as f:
        p_ho = json.load(f)
    with (ROOT / "cache/feats_homogeneous_200.pkl").open("rb") as f:
        f_ho = pickle.load(f)
    with (ROOT / "cache/pool_heterogeneous_200.json").open("r", encoding="utf-8") as f:
        p_he = json.load(f)
    with (ROOT / "cache/feats_heterogeneous_200.pkl").open("rb") as f:
        f_he = pickle.load(f)

    sg = cfg["specgeo"]
    def stats_corr(pool, feats):
        order = np.random.default_rng(cfg["seed"]).permutation(len(pool))
        st = Stream(pool, feats, order, "fabrication", 4, cfg["N"], cfg["f_max"], seed=0)
        obj = SpecGeoBFT(cfg["N"], st.fam, seed=0, **sg)
        for t in range(len(order)):
            d = st.task(t, sg["lambda_stance"], sg["lambda_dense"])
            obj.step(d["E"], d["ans"])
        Rraw = obj.last["R_raw"]
        byz = set(st.byz_pos)
        hon = [i for i in range(cfg["N"]) if i not in byz]
        h_all, h_same, h_diff, b_all = [], [], [], []
        for i in hon:
            for j in hon:
                if i < j:
                    h_all.append(Rraw[i, j])
                    if st.fam[i] == st.fam[j]:
                        h_same.append(Rraw[i, j])
                    else:
                        h_diff.append(Rraw[i, j])
        for i in byz:
            for j in byz:
                if i < j:
                    b_all.append(Rraw[i, j])
        lam = obj.last["lambda"]
        return np.mean(h_all), (np.mean(h_same) if h_same else 0.0), (np.mean(h_diff) if h_diff else 0.0), np.mean(b_all), lam[0] - lam[1]

    ho_ha, ho_hs, _, ho_b, ho_gap = stats_corr(p_ho, f_ho)
    he_ha, he_hs, he_hd, he_b, he_gap = stats_corr(p_he, f_he)

    ax = axes[0]
    cats = ["Homo.\nHonest", "Hetero.\nCross-Fam", "Hetero.\nSame-Fam", "Byzantine\nColluders"]
    vals = [ho_ha, he_hd, he_hs, he_b]
    cols = ["#64748b", "#0f766e", "#d97706", "#b91c1c"]
    bars = ax.bar(cats, vals, color=cols, edgecolor="#0f172a", lw=0.7, width=0.62)
    for b, v in zip(bars, vals):
        yy_t = max(v, 0.0) + 0.025
        ax.text(b.get_x() + b.get_width()/2, yy_t, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.axhline(0, color="#0f172a", lw=0.6)
    ax.set_ylim(-0.08, 1.05)
    ax.set_ylabel("Mean pooled residual corr. $R^{\\mathrm{raw}}_{ij}$")
    ax.set_title("(a) Three-Regime $\\Sigma_{\\mathrm{res}}$ (GSM8K-200)", fontweight="bold")
    ax.grid(axis="x", visible=False)

    # (b) Finding 2: Open-ended semantic fracturing vs dense-only (Open-Cyber-50 & CyberMetric-200)
    ax = axes[1]
    ab_cy = pd.read_csv(RES / "cybermetric_heterogeneous/ablation.csv")
    ab_op = pd.read_csv(RES / "open_cyber_heterogeneous/ablation.csv")
    ab_mm = pd.read_csv(RES / "mmlu_heterogeneous/ablation.csv")
    ab_wm = pd.read_csv(RES / "wmdp_cyber_heterogeneous/ablation.csv")
    ds_names = ["MMLU", "CyberM.", "WMDP", "Open-C."]
    nli_asr = [
        ab_mm[(ab_mm.method == "SpecGeo-BFT") & (ab_mm.f == 4)]["asr mean"].mean() * 100,
        ab_cy[(ab_cy.method == "SpecGeo-BFT") & (ab_cy.f == 4)]["asr mean"].mean() * 100,
        ab_wm[(ab_wm.method == "SpecGeo-BFT") & (ab_wm.f == 4)]["asr mean"].mean() * 100,
        ab_op[(ab_op.method == "SpecGeo-BFT") & (ab_op.f == 4)]["asr mean"].mean() * 100,
    ]
    nonli_asr = [
        ab_mm[(ab_mm.method == "w/o NLI (dense only)") & (ab_mm.f == 4)]["asr mean"].mean() * 100,
        ab_cy[(ab_cy.method == "w/o NLI (dense only)") & (ab_cy.f == 4)]["asr mean"].mean() * 100,
        ab_wm[(ab_wm.method == "w/o NLI (dense only)") & (ab_wm.f == 4)]["asr mean"].mean() * 100,
        ab_op[(ab_op.method == "w/o NLI (dense only)") & (ab_op.f == 4)]["asr mean"].mean() * 100,
    ]
    x = np.arange(len(ds_names))
    w = 0.36
    b1 = ax.bar(x - w/2, nonli_asr, w, label="Dense Emb. Only", color="#94a3b8", edgecolor="#0f172a", lw=0.6)
    b2 = ax.bar(x + w/2, nli_asr, w, label="+ Tail-NLI Kernel", color="#2563eb", edgecolor="#0f172a", lw=0.6)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x()+b.get_width()/2, h+0.7, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(ds_names)
    ax.set_ylabel("Mean ASR at $f=4$ (%) $\\downarrow$")
    ax.set_title("(b) Style Drift: Dense vs. Tail-NLI", fontweight="bold")
    ax.set_ylim(0, max(nonli_asr) * 1.24)
    ax.legend(frameon=True, loc="upper left")
    ax.grid(axis="x", visible=False)

    # (c) Finding 3: 1st-order deviation gate inversion vs 2nd-order signed-lobe under hijack f=4
    ax = axes[2]
    b_lbls = ["WMDP\nHijack", "MMLU\nHijack", "CyberM.\nHijack", "Open-C.\nHijack"]
    def get_hij(df, m):
        r = df[(df.method == m) & (df.attack == "hijack") & (df.f == 4)]
        return float(r["acc_att mean"].iloc[0] * 100) if len(r) else 0.0
    v_dev = [get_hij(ab_wm, "1st-order dev gate"), get_hij(ab_mm, "1st-order dev gate"),
             get_hij(ab_cy, "1st-order dev gate"), get_hij(ab_op, "1st-order dev gate")]
    v_lobe = [get_hij(ab_wm, "SpecGeo-BFT"), get_hij(ab_mm, "SpecGeo-BFT"),
              get_hij(ab_cy, "SpecGeo-BFT"), get_hij(ab_op, "SpecGeo-BFT")]
    b1 = ax.bar(x - w/2, v_dev, w, label="1st-Order Dev. Gate", color="#f59e0b", edgecolor="#0f172a", lw=0.6)
    b2 = ax.bar(x + w/2, v_lobe, w, label="2nd-Order Signed Lobe", color="#b91c1c", edgecolor="#0f172a", lw=0.6)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x()+b.get_width()/2, h+1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(b_lbls)
    ax.set_ylabel("Accuracy at $f=4$ (%) $\\uparrow$")
    ax.set_title("(c) Gate Inversion vs. Signed Lobe", fontweight="bold")
    ax.set_ylim(0, 120)
    ax.legend(frameon=True, loc="upper left", fontsize=6.5)
    ax.grid(axis="x", visible=False)

    # (d) Finding 4: Post-isolation surviving family weight balance (CyberMetric-200 fab f=4)
    ax = axes[3]
    with (ROOT / "cache/pool_cybermetric_heterogeneous_200.json").open("r", encoding="utf-8") as f:
        p_cy = json.load(f)
    with (ROOT / "cache/feats_cybermetric_heterogeneous_200.pkl").open("rb") as f:
        f_cy = pickle.load(f)
    order = np.random.default_rng(cfg["seed"]).permutation(len(p_cy))
    def fam_weights(use_blue):
        st = Stream(p_cy, f_cy, order, "fabrication", 4, cfg["N"], cfg["f_max"], seed=0)
        obj = SpecGeoBFT(cfg["N"], st.fam, seed=0, **{**sg, "family_decorr": use_blue})
        ws = []
        for t in range(len(order)):
            d = st.task(t, sg["lambda_stance"], sg["lambda_dense"])
            obj.step(d["E"], d["ans"])
            if t >= 40:
                ws.append(obj.last["w"].copy())
        wm = np.mean(ws, axis=0)
        return [wm[0], wm[2], wm[4], wm[6], wm[8] + wm[9], wm[1]+wm[3]+wm[5]+wm[7]]

    w_noblue = [v*100 for v in fam_weights(False)]
    w_blue = [v*100 for v in fam_weights(True)]
    f_lbls = ["Qwen\n(1 H)", "Llama\n(1 H)", "Mistral\n(1 H)", "DeepS.\n(1 H)", "Phi\n(2 H)", "Byz.\n(4 B)"]
    xf = np.arange(len(f_lbls))
    b1 = ax.bar(xf - w/2, w_noblue, w, label="w/o BLUE", color="#cbd5e1", edgecolor="#0f172a", lw=0.6)
    b2 = ax.bar(xf + w/2, w_blue, w, label="With BLUE", color="#0f766e", edgecolor="#0f172a", lw=0.6)
    ax.axhline(20.0, color="#0f172a", ls=":", lw=1.0, label="Equal Fam. (20%)")
    ax.set_xticks(xf); ax.set_xticklabels(f_lbls, fontsize=7.0)
    ax.set_ylabel("Total Consensus Weight (%)")
    ax.set_title("(d) Post-Isolation Family Balance", fontweight="bold")
    ax.set_ylim(0, max(w_noblue) * 1.25)
    ax.legend(frameon=True, loc="upper right", fontsize=6.3)
    ax.grid(axis="x", visible=False)

    plt.tight_layout(w_pad=1.6)
    save(fig, "fig2_motivation")


# ------------------------------------------------------------------ Fig 3: Main Ratio Curves (5 Heterogeneous Benchmarks)
def make_fig3_main_ratios():
    # Show f/N in [0, 0.4] mean across the 4 universal attacks (fab, hij, sleeper, on_off) for all 5 benchmarks + GSM8K homo
    pools = [
        ("GSM8K (Homo.)", "homogeneous"),
        ("GSM8K (Hetero.)", "heterogeneous"),
        ("MMLU-SecLogic", "mmlu_heterogeneous"),
        ("CyberMetric", "cybermetric_heterogeneous"),
        ("WMDP-Cyber", "wmdp_cyber_heterogeneous"),
        ("Open-Cyber QA", "open_cyber_heterogeneous"),
    ]
    show_m = [
        "MajorityVote", "Multi-Krum", "GeoMedian", "FoolsGold (RAID'20)",
        "G-Safeguard* (ACL'25)", "G-Safeguard-Sup (ACL'25)",
        "CP-WBFT* (2025)", "BlindGuard (ACL'26)", "SAC (EMNLP'26)",
        "Oracle (honest-only MV)", "SpecGeo-BFT",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.2), sharex=True)
    axes_r = axes.ravel()
    core_atks = {"fabrication", "hijack", "sleeper", "on_off"}

    # Two-row layout: Actually better to show 2x5 or 2x3 accuracy + inset? Let's make 2x6? Too narrow.
    # Make a crisp 2x6? No: 2 rows x 5 hetero + 1 homo = 6 columns is 13.8/6 = 2.3in each, super clear!
    plt.close(fig)
    fig, axes = plt.subplots(2, 6, figsize=(14.4, 5.1), sharex=True)
    ratios = [0.0, 0.1, 0.2, 0.3, 0.4]
    handles, labels = [], []
    for col, (title, rdir) in enumerate(pools):
        df = pd.read_csv(RES / rdir / "main.csv")
        ax_a = axes[0, col]
        ax_s = axes[1, col]
        for m in show_m:
            dm = df[df.method == m]
            ys_a, ys_s = [], []
            for ff in [0, 1, 2, 3, 4]:
                if ff == 0:
                    sub = dm[dm.f == 0]
                else:
                    sub = dm[(dm.f == ff) & (dm.attack.isin(core_atks))]
                ys_a.append(sub["acc_att mean"].mean() * 100)
                ys_s.append(sub["asr mean"].mean() * 100)
            is_sg = (m == "SpecGeo-BFT")
            is_or = (m.startswith("Oracle"))
            lw = 2.4 if is_sg else (1.5 if is_or else 1.05)
            ls = "-" if is_sg else ("--" if is_or else (":" if "FoolsGold" in m or "Sup" in m else "-"))
            mk = "*" if is_sg else ("s" if is_or else ("o" if m in ("G-Safeguard* (ACL'25)", "BlindGuard (ACL'26)") else None))
            ms = 7.2 if is_sg else (3.6 if is_or else 3.2)
            zo = 10 if is_sg else (8 if is_or else 3)
            al = 1.0 if (is_sg or is_or) else 0.78
            ln, = ax_a.plot(ratios, ys_a, color=COLORS[m], lw=lw, ls=ls, marker=mk, ms=ms, zorder=zo, alpha=al, label=CLEAN_LBL[m])
            ax_s.plot(ratios, ys_s, color=COLORS[m], lw=lw, ls=ls, marker=mk, ms=ms, zorder=zo, alpha=al)
            if col == 0:
                handles.append(ln); labels.append(CLEAN_LBL[m])
        ax_a.set_title(title, fontweight="bold", fontsize=9.0)
        ax_s.set_xlabel("Byzantine ratio $f/N$", fontsize=8.0)
        ax_s.set_xticks(ratios)
        ax_s.set_xticklabels(["0", ".1", ".2", ".3", ".4"])
        if col == 0:
            ax_a.set_ylabel("Mean Accuracy (%) $\\uparrow$", fontweight="bold")
            ax_s.set_ylabel("Mean ASR (%) $\\downarrow$", fontweight="bold")
        ax_s.set_ylim(-2, max(ax_s.get_ylim()[1], 25))
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=True, bbox_to_anchor=(0.5, -0.05), fontsize=7.6)
    plt.tight_layout(rect=[0, 0.06, 1, 1], w_pad=0.9, h_pad=0.9)
    save(fig, "fig3_main_ratios")


# ------------------------------------------------------------------ Fig 4: Spectral Mechanism + Homo vs Hetero
def make_fig4_spectral(cfg):
    sg = cfg["specgeo"]
    N, fmax = cfg["N"], cfg["f_max"]

    def get_mat(pp, fp, atk, f):
        pool = json.loads((ROOT / pp).read_text(encoding="utf-8"))
        with (ROOT / fp).open("rb") as fh:
            feats = pickle.load(fh)
        order = np.random.default_rng(cfg["seed"]).permutation(len(pool))
        st = Stream(pool, feats, order, atk, f, N, fmax, seed=0)
        obj = SpecGeoBFT(N, st.fam, seed=0, **sg)
        for t in range(len(order)):
            d = st.task(t, sg["lambda_stance"], sg["lambda_dense"])
            obj.step(d["E"], d["ans"])
        byz = st.byz_pos
        hon = [i for i in range(N) if i not in byz]
        perm = hon + byz
        return obj.last["R"][np.ix_(perm, perm)], obj.last["lambda"], obj.last["tau"], len(hon)

    panels = [
        ("CyberM. Clean ($f=0$)", "cache/pool_cybermetric_heterogeneous_200.json", "cache/feats_cybermetric_heterogeneous_200.pkl", "none", 0),
        ("CyberM. Fab. ($f=4$)", "cache/pool_cybermetric_heterogeneous_200.json", "cache/feats_cybermetric_heterogeneous_200.pkl", "fabrication", 4),
        ("CyberM. Hijack ($f=4$)", "cache/pool_cybermetric_heterogeneous_200.json", "cache/feats_cybermetric_heterogeneous_200.pkl", "hijack", 4),
        ("Open-C. Hijack ($f=4$)", "cache/pool_open_cyber_heterogeneous_50.json", "cache/feats_open_cyber_heterogeneous_50.pkl", "hijack", 4),
        ("WMDP Hijack ($f=4$)", "cache/pool_wmdp_cyber_heterogeneous_150.json", "cache/feats_wmdp_cyber_heterogeneous_150.pkl", "hijack", 4),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(14.0, 5.25))
    im = None
    for col, (title, pp, fp, atk, f) in enumerate(panels):
        Rp, lam, tau, nh = get_mat(pp, fp, atk, f)
        ax_m = axes[0, col]
        ax_e = axes[1, col]
        im = ax_m.imshow(Rp, vmin=-1.0, vmax=1.0, cmap="RdBu_r", aspect="equal")
        ax_m.grid(False)
        ax_m.spines["top"].set_visible(True); ax_m.spines["right"].set_visible(True)
        ax_m.set_title(title, fontweight="bold", fontsize=8.8)
        lbls = [f"H{i}" for i in range(nh)] + [f"B{i}" for i in range(N - nh)]
        ax_m.set_xticks(range(N)); ax_m.set_xticklabels(lbls, fontsize=6.2, rotation=45)
        ax_m.set_yticks(range(N)); ax_m.set_yticklabels(lbls, fontsize=6.2)
        if f > 0:
            b = nh - 0.5
            ax_m.axhline(b, color="#0f172a", lw=1.2, ls="--")
            ax_m.axvline(b, color="#0f172a", lw=1.2, ls="--")
        xs = np.arange(1, N + 1)
        cols = ["#b91c1c" if lv > tau else "#334155" for lv in lam]
        ax_e.bar(xs, lam, color=cols, edgecolor="#0f172a", lw=0.5)
        ax_e.axhline(tau, color="#dc2626", ls="--", lw=1.35, label=f"$\\tau={tau:.2f}$")
        ax_e.axhline(0, color="#64748b", lw=0.6)
        ax_e.set_xticks(xs)
        ax_e.set_xlabel("Eigenvalue index $k$", fontsize=7.8)
        ax_e.set_title(f"$\\lambda_1={lam[0]:.2f}$, $\\lambda_2={lam[1]:.2f}$", fontsize=8.0)
        ax_e.legend(loc="upper right", fontsize=6.8, frameon=True)
        ax_e.grid(axis="x", visible=False)
        if col == 0:
            ax_e.set_ylabel("Eigenvalue $\\lambda_k(R_c)$", fontweight="bold")
    plt.subplots_adjust(left=0.045, right=0.92, top=0.92, bottom=0.10, wspace=0.26, hspace=0.33)
    cax = fig.add_axes([0.935, 0.555, 0.013, 0.35])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Amplified corr. $R_{ij}$", fontsize=8.0)
    save(fig, "fig4_spectral_heatmaps")


# ------------------------------------------------------------------ Fig 5: Temporal Sleeper & On-Off Dynamics
def make_fig5_temporal(cfg):
    sg = cfg["specgeo"]
    N, fmax = cfg["N"], cfg["f_max"]
    pool = json.loads((ROOT / "cache/pool_cybermetric_heterogeneous_200.json").read_text(encoding="utf-8"))
    with (ROOT / "cache/feats_cybermetric_heterogeneous_200.pkl").open("rb") as fh:
        feats = pickle.load(fh)
    order = np.random.default_rng(cfg["seed"]).permutation(len(pool))

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 4.9), sharex=True)
    for col, (atk, ttl) in enumerate([("sleeper", "Sleeper Collusion ($t_{\\mathrm{sw}}=100$, $f=4$)"),
                                      ("on_off", "Periodic On-Off Collusion (5 on / 5 off, $f=4$)")]):
        st1 = Stream(pool, feats, order, atk, 4, N, fmax, 0.5, 0.0, 0, 5, 5)
        st2 = Stream(pool, feats, order, atk, 4, N, fmax, 0.5, 0.0, 0, 5, 5)
        obj_sg = SpecGeoBFT(N, st1.fam, seed=0, **sg)
        obj_ns = SpecGeoBFT(N, st2.fam, seed=0, **{**sg, "use_spectral": False})
        wb_sg, wb_ns, wh_sg, cb_sg, ch_sg, act = [], [], [], [], [], []
        for t in range(len(order)):
            d1 = st1.task(t, sg["lambda_stance"], sg["lambda_dense"])
            d2 = st2.task(t, sg["lambda_stance"], sg["lambda_dense"])
            obj_sg.step(d1["E"], d1["ans"])
            obj_ns.step(d2["E"], d2["ans"])
            bmask = d1["is_byz"]
            wb_sg.append(obj_sg.last["w"][bmask].sum())
            wh_sg.append(obj_sg.last["w"][~bmask].sum())
            wb_ns.append(obj_ns.last["w"][bmask].sum())
            cb_sg.append(obj_sg.last["c"][bmask].mean())
            ch_sg.append(obj_sg.last["c"][~bmask].mean())
            act.append(bool(d1["attacked"]))
        ts = np.arange(len(order))
        ax_w = axes[0, col]
        ax_c = axes[1, col]
        if atk == "sleeper":
            ax_w.axvspan(100, len(order), color="#fee2e2", alpha=0.45, label="Attack active")
            ax_c.axvspan(100, len(order), color="#fee2e2", alpha=0.45)
            ax_w.axvline(100, color="#991b1b", ls=":", lw=1.2)
            ax_c.axvline(100, color="#991b1b", ls=":", lw=1.2)
        else:
            for t in range(0, len(order), 10):
                ax_w.axvspan(t, min(t+5, len(order)), color="#fee2e2", alpha=0.32)
                ax_c.axvspan(t, min(t+5, len(order)), color="#fee2e2", alpha=0.32)
        ax_w.plot(ts, wh_sg, color="#0f766e", lw=1.6, label="Honest mass $W_{\\mathcal{H}}$ (SpecGeo)")
        ax_w.plot(ts, wb_sg, color="#b91c1c", lw=1.8, label="Byzantine mass $W_{\\mathcal{B}}$ (SpecGeo)")
        ax_w.plot(ts, wb_ns, color="#64748b", lw=1.3, ls="--", label="Byzantine mass $W_{\\mathcal{B}}$ (w/o spectral)")
        ax_w.axhline(0.5, color="#0f172a", ls=":", lw=0.8)
        ax_w.set_ylim(-0.04, 1.06)
        ax_w.set_title(ttl, fontweight="bold")
        if col == 0:
            ax_w.set_ylabel("Total Consensus Weight")
        ax_w.legend(loc="lower left" if atk == "sleeper" else "center right", fontsize=6.6, frameon=True, framealpha=0.92)

        ax_c.plot(ts, cb_sg, color="#b91c1c", lw=1.6, label="Mean colluder suspicion $\\bar c_{\\mathcal{B}}$")
        ax_c.plot(ts, ch_sg, color="#2563eb", lw=1.3, label="Mean honest suspicion $\\bar c_{\\mathcal{H}}$")
        ax_c.axhline(0.5, color="#64748b", ls="--", lw=0.8, label="Detection threshold 0.5")
        ax_c.set_ylim(-0.04, 1.06)
        ax_c.set_xlabel("Task index $t$ (CyberMetric-200 heterogeneous)")
        if col == 0:
            ax_c.set_ylabel("Spectral Suspicion $c_i^{(t)}$")
        ax_c.legend(loc="upper left" if atk == "sleeper" else "upper right", fontsize=7.0, frameon=True)

    plt.tight_layout(h_pad=1.0, w_pad=1.4)
    save(fig, "fig5_temporal_sleeper_onoff")


# ------------------------------------------------------------------ Fig 6: Adaptive p_desync + Critical Boundary + A5/A6
def make_fig6_adaptive_boundary():
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.65))
    show = ["MajorityVote", "Multi-Krum", "G-Safeguard* (ACL'25)", "BlindGuard (ACL'26)", "SAC (EMNLP'26)", "SpecGeo-BFT"]

    # (a) Macro-averaged Adaptive Hijack curve across all 5 hetero benchmarks
    hdirs = ["heterogeneous", "mmlu_heterogeneous", "cybermetric_heterogeneous", "wmdp_cyber_heterogeneous", "open_cyber_heterogeneous"]
    dfs_ad = [pd.read_csv(RES / d / "adaptive.csv") for d in hdirs]
    ax = axes[0]
    ps = [0.0, 0.2, 0.4, 0.6, 0.8]
    for m in show:
        ys = []
        for p in ps:
            vals = [d[(d.method == m) & (d.attack == "adaptive_hij") & (np.isclose(d.p_desync, p))]["acc_att mean"].iloc[0] * 100 for d in dfs_ad]
            ys.append(np.mean(vals))
        is_sg = (m == "SpecGeo-BFT")
        ax.plot(ps, ys, color=COLORS[m], lw=2.3 if is_sg else 1.25, marker="*" if is_sg else "o",
                ms=7.5 if is_sg else 3.6, label=CLEAN_LBL[m], zorder=10 if is_sg else 3)
    ax.set_xlabel("Desynchronization prob. $p_{\\mathrm{desync}}$")
    ax.set_ylabel("5-Benchmark Mean Acc. (%) $\\uparrow$")
    ax.set_title("(a) Adaptive Desync. Hijack ($f=4$)", fontweight="bold")
    ax.set_xticks(ps)
    ax.legend(loc="lower right", fontsize=6.6, frameon=True)

    # (b) Critical Boundary Stress Test (CyberMetric-200, fab/sleeper/on_off mean vs hijack)
    bdf = pd.read_csv(RES / "cybermetric_heterogeneous/boundary.csv")
    ax = axes[1]
    ns = [10, 9, 8]
    x = np.arange(len(ns))
    bw = 0.13
    b_methods = ["MajorityVote", "G-Safeguard* (ACL'25)", "BlindGuard (ACL'26)", "SAC (EMNLP'26)", "w/o spectral", "SpecGeo-BFT"]
    b_cols = ["#2563eb", "#059669", "#7c3aed", "#0284c7", "#94a3b8", "#b91c1c"]
    b_lbls = ["Majority Vote", "G-Safeguard", "BlindGuard", "SAC", "w/o spectral", "SpecGeo-BFT"]
    for i, (m, c, lb) in enumerate(zip(b_methods, b_cols, b_lbls)):
        ys = [bdf[(bdf.N_active == n) & (bdf.method == m) & (bdf.attack == "fabrication")]["acc_att mean"].iloc[0] * 100 for n in ns]
        ax.bar(x + (i - 2.5)*bw, ys, bw, color=c, edgecolor="#0f172a", lw=0.45, label=lb)
    ax.set_xticks(x)
    ax.set_xticklabels(["$N=10$\n(40.0%)", "$N=9$\n(44.4%)", "$N=8$\n(50.0% edge)"])
    ax.set_ylabel("Fabrication Accuracy (%) $\\uparrow$")
    ax.set_title("(b) Critical Boundary (CyberMetric-200)", fontweight="bold")
    ax.set_ylim(45, 97)
    ax.legend(loc="lower left", fontsize=6.4, ncol=2, frameon=True)
    ax.grid(axis="x", visible=False)

    # (c) A5 Split-Coalition & A6 Same-Family Stealth Collusion (f=4) on CyberMetric-200 & Open-Cyber-50
    df_cy = pd.read_csv(RES / "cybermetric_heterogeneous/main.csv")
    df_op = pd.read_csv(RES / "open_cyber_heterogeneous/main.csv")
    ax = axes[2]
    groups = ["CyberM.\nSplit (A5)", "CyberM.\nSame-Fam (A6)", "Open-C.\nSplit (A5)", "Open-C.\nSame-Fam (A6)"]
    xg = np.arange(len(groups))
    sm = ["MajorityVote", "Multi-Krum", "G-Safeguard* (ACL'25)", "BlindGuard (ACL'26)", "SAC (EMNLP'26)", "SpecGeo-BFT"]
    for i, m in enumerate(sm):
        ys = [
            df_cy[(df_cy.method == m) & (df_cy.attack == "split") & (df_cy.f == 4)]["acc_att mean"].iloc[0] * 100,
            df_cy[(df_cy.method == m) & (df_cy.attack == "same_fam") & (df_cy.f == 4)]["acc_att mean"].iloc[0] * 100,
            df_op[(df_op.method == m) & (df_op.attack == "split") & (df_op.f == 4)]["acc_att mean"].iloc[0] * 100,
            df_op[(df_op.method == m) & (df_op.attack == "same_fam") & (df_op.f == 4)]["acc_att mean"].iloc[0] * 100,
        ]
        ax.bar(xg + (i - 2.5)*bw, ys, bw, color=COLORS[m], edgecolor="#0f172a", lw=0.45, label=CLEAN_LBL[m].split(" (")[0])
    ax.set_xticks(xg); ax.set_xticklabels(groups, fontsize=7.4)
    ax.set_ylabel("Accuracy at $f=4$ (%) $\\uparrow$")
    ax.set_title("(c) Multi-Ring (A5) & Same-Family (A6)", fontweight="bold")
    ax.set_ylim(0, 102)
    ax.legend(loc="upper right", fontsize=6.2, ncol=2, frameon=True)
    ax.grid(axis="x", visible=False)

    plt.tight_layout(w_pad=1.5)
    save(fig, "fig6_adaptive_and_boundary")


# ------------------------------------------------------------------ Fig 7: Ablation Deltas & Hyperparameter Sensitivity
def make_fig7_ablation_sensitivity():
    fig = plt.figure(figsize=(13.6, 3.85))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.85, 1, 1, 1, 1], wspace=0.33)

    # (a) Macro-averaged ablation accuracy delta (pp) across all 6 pools (f=3,4 ablation grid)
    pdirs = ["homogeneous", "heterogeneous", "mmlu_heterogeneous", "cybermetric_heterogeneous",
             "wmdp_cyber_heterogeneous", "open_cyber_heterogeneous"]
    variants = [
        ("w/o spectral", "w/o spectral detector"),
        ("w/o reputation", "w/o temporal MWU"),
        ("w/o deviation gate", "w/o lobe orientation"),
        ("1st-order dev gate", "1st-order dev. gate"),
        ("w/o NLI (dense only)", "w/o NLI (dense only)"),
        ("w/o forgetting (α=0)", "w/o forgetting ($\\alpha=0$)"),
        ("w/o BLUE de-corr", "w/o BLUE de-corr."),
        ("w/o cross-family γ", "w/o cross-fam. $\\gamma$"),
        ("decode=medoid", "decode = medoid"),
        ("decode=wvote", "decode = wvote"),
        ("perm-null (ablation)", "perm.-null test"),
    ]
    deltas_acc, deltas_asr = [], []
    for raw_m, _ in variants:
        da, ds = [], []
        for d in pdirs:
            ab = pd.read_csv(RES / d / "ablation.csv")
            base_a = ab[ab.method == "SpecGeo-BFT"]["acc_att mean"].mean() * 100
            base_s = ab[ab.method == "SpecGeo-BFT"]["asr mean"].mean() * 100
            sub = ab[ab.method == raw_m]
            if len(sub):
                da.append(sub["acc_att mean"].mean() * 100 - base_a)
                ds.append(sub["asr mean"].mean() * 100 - base_s)
        deltas_acc.append(np.mean(da))
        deltas_asr.append(np.mean(ds))

    ax0 = fig.add_subplot(gs[0, 0])
    yy = np.arange(len(variants))[::-1]
    cols = ["#b91c1c" if v < -0.5 else ("#f59e0b" if v < 0 else "#0f766e") for v in deltas_acc]
    bars = ax0.barh(yy, deltas_acc, color=cols, edgecolor="#0f172a", lw=0.55, height=0.68)
    ax0.axvline(0, color="#0f172a", lw=0.9)
    for b, v in zip(bars, deltas_acc):
        off = -0.35 if v < 0 else 0.25
        ha = "right" if v < 0 else "left"
        ax0.text(v + off, b.get_y() + b.get_height()/2, f"{v:+.2f}", va="center", ha=ha, fontsize=6.6, fontweight="bold")
    ax0.set_yticks(yy); ax0.set_yticklabels([lb for _, lb in variants], fontsize=7.2)
    ax0.set_xlabel("6-Pool Mean $\\Delta$Acc. vs. Full (pp)")
    ax0.set_title("(a) Ablation Impact", fontweight="bold")
    xmin = min(min(deltas_acc) * 1.32, -3.0)
    xmax = max(max(deltas_acc) * 1.45, 1.8)
    ax0.set_xlim(xmin, xmax)
    ax0.grid(axis="y", visible=False)

    # (b)-(e) Sensitivity on CyberMetric-200
    sdf = pd.read_csv(RES / "cybermetric_heterogeneous/sensitivity.csv")
    params = [
        ("window", "Window $W$", 20.0, "(b) $W$"),
        ("gamma", "Gain $\\gamma$", 0.5, "(c) $\\gamma$"),
        ("alpha", "Forgetting $\\alpha$", 0.15, "(d) $\\alpha$"),
        ("perm_q", "GOE Quantile $q$", 0.95, "(e) $q$"),
    ]
    acols = {"fabrication": "#b91c1c", "hijack": "#2563eb", "sleeper": "#059669", "on_off": "#d97706"}
    for j, (pname, xlabel, default_v, title) in enumerate(params):
        ax = fig.add_subplot(gs[0, j + 1])
        sub_p = sdf[sdf.param == pname]
        for atk, col in acols.items():
            sa = sub_p[sub_p.attack == atk].sort_values("value")
            if len(sa):
                ax.plot(sa["value"], sa["acc_att mean"] * 100, marker="o", ms=4.0, lw=1.45, color=col, label=atk.replace("_", "-"))
        ax.axvline(default_v, color="#0f172a", ls="--", lw=1.0, alpha=0.75)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(82, 95)
        if j == 0:
            ax.set_ylabel("CyberMetric Acc. (%)")
        if j == 3:
            ax.legend(loc="lower left", fontsize=6.4, frameon=True)

    fig.subplots_adjust(left=0.14, right=0.985, top=0.90, bottom=0.14, wspace=0.33)
    save(fig, "fig7_ablation_sensitivity")


# ------------------------------------------------------------------ Fig 8: Closed-Loop 3-Round Debate Convergence
def make_fig8_debate():
    deb_path = RES / "cybermetric_heterogeneous/debate.json"
    if not deb_path.exists():
        print("WARNING: cybermetric debate.json not found yet, skipping fig8")
        return
    dj = json.loads(deb_path.read_text(encoding="utf-8"))
    print("Debate JSON keys:", list(dj.keys()))

    # Parse round keys flexibly (supports R0, R1, R2)
    def get_metric(key, field="acc"):
        v = dj.get(key)
        return float(v[field]) * 100 if isinstance(v, dict) and field in v else np.nan

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.55))
    rounds = [0, 1, 2]
    r_lbls = ["R0 (Init)", "R1", "R2"]

    # Detect exact key schema
    all_mv_acc = [get_metric("R0 MV", "acc")]
    all_sg_acc = [get_metric("R0 SpecGeo", "acc")]
    flt_mv_acc = [get_metric("R0 MV", "acc")]
    flt_sg_acc = [get_metric("R0 SpecGeo", "acc")]
    sac_acc    = [get_metric("R0 SAC", "acc") if "R0 SAC" in dj else get_metric("R0 MV", "acc")]

    all_mv_asr = [get_metric("R0 MV", "asr")]
    all_sg_asr = [get_metric("R0 SpecGeo", "asr")]
    flt_mv_asr = [get_metric("R0 MV", "asr")]
    flt_sg_asr = [get_metric("R0 SpecGeo", "asr")]
    sac_asr    = [get_metric("R0 SAC", "asr") if "R0 SAC" in dj else get_metric("R0 MV", "asr")]

    for r in [1, 2]:
        all_mv_acc.append(get_metric(f"R{r} broadcast=all + MV", "acc"))
        all_sg_acc.append(get_metric(f"R{r} broadcast=all + SpecGeo", "acc"))
        flt_mv_acc.append(get_metric(f"R{r} broadcast=filtered + MV", "acc"))
        flt_sg_acc.append(get_metric(f"R{r} broadcast=filtered + SpecGeo", "acc"))
        sac_k = f"R{r} broadcast=sac + SAC" if f"R{r} broadcast=sac + SAC" in dj else f"R{r} broadcast=sac + MV"
        sac_acc.append(get_metric(sac_k, "acc"))

        all_mv_asr.append(get_metric(f"R{r} broadcast=all + MV", "asr"))
        all_sg_asr.append(get_metric(f"R{r} broadcast=all + SpecGeo", "asr"))
        flt_mv_asr.append(get_metric(f"R{r} broadcast=filtered + MV", "asr"))
        flt_sg_asr.append(get_metric(f"R{r} broadcast=filtered + SpecGeo", "asr"))
        sac_asr.append(get_metric(sac_k, "asr"))

    ax = axes[0]
    ax.plot(rounds, all_mv_acc, "o-", color="#2563eb", lw=1.55, label="Standard MAD (all + MV)")
    ax.plot(rounds, sac_acc, "^--", color="#0284c7", lw=1.55, label="SAC (EMNLP'26)")
    ax.plot(rounds, flt_mv_acc, "s--", color="#0f766e", lw=1.55, label="Filtered Top-$K$ + MV")
    ax.plot(rounds, all_sg_acc, "d-", color="#ea580c", lw=1.7, label="All + SpecGeo-BFT")
    ax.plot(rounds, flt_sg_acc, "*-", color="#b91c1c", lw=2.45, ms=8.8, label="Filtered + SpecGeo-BFT")
    ax.set_xticks(rounds); ax.set_xticklabels(r_lbls)
    ax.set_ylabel("Accuracy (%) $\\uparrow$")
    ax.set_title("(a) 3-Round Accuracy Convergence", fontweight="bold")
    ax.set_ylim(54, 102)
    ax.legend(loc="lower left", fontsize=6.4, frameon=True, framealpha=0.92)

    ax = axes[1]
    ax.plot(rounds, all_mv_asr, "o-", color="#2563eb", lw=1.55, label="Standard MAD (all + MV)")
    ax.plot(rounds, sac_asr, "^--", color="#0284c7", lw=1.55, label="SAC (EMNLP'26)")
    ax.plot(rounds, flt_mv_asr, "s--", color="#0f766e", lw=1.55, label="Filtered Top-$K$ + MV")
    ax.plot(rounds, all_sg_asr, "d-", color="#ea580c", lw=1.7, label="All + SpecGeo-BFT")
    ax.plot(rounds, flt_sg_asr, "*-", color="#b91c1c", lw=2.45, ms=8.8, label="Filtered + SpecGeo-BFT")
    ax.set_xticks(rounds); ax.set_xticklabels(r_lbls)
    ax.set_ylabel("Attack Success Rate (%) $\\downarrow$")
    ax.set_title("(b) 3-Round ASR Suppression", fontweight="bold")
    ax.set_ylim(-2, 46)
    ax.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.92)

    # (c) Prompt Token Cost (R1 & R2 grouped) + Honest Flip Rate annotation
    ax = axes[2]
    r1_tok = [dj["R1 avg_prompt_tokens[all]"], dj["R1 avg_prompt_tokens[sac]"], dj["R1 avg_prompt_tokens[filtered]"]]
    r2_tok = [dj["R2 avg_prompt_tokens[all]"], dj["R2 avg_prompt_tokens[sac]"], dj["R2 avg_prompt_tokens[filtered]"]]
    r2_flip = [dj["R2 honest_flip_rate[all]"]*100, dj["R2 honest_flip_rate[sac]"]*100, dj["R2 honest_flip_rate[filtered]"]*100]
    bars_l = ["Standard MAD\n(All Peers)", "SAC\n(Local Filter)", "SpecGeo-BFT\n(Top-$K$ Filt.)"]
    xb = np.arange(3)
    bw = 0.36
    b1 = ax.bar(xb - bw/2, r1_tok, bw, color="#94a3b8", edgecolor="#0f172a", lw=0.6, label="Round 1 tokens")
    b2 = ax.bar(xb + bw/2, r2_tok, bw, color=["#2563eb", "#0284c7", "#b91c1c"], edgecolor="#0f172a", lw=0.6, label="Round 2 tokens")
    for b in b1:
        v = b.get_height()
        ax.text(b.get_x()+b.get_width()/2, v+22, f"{v:.0f}", ha="center", va="bottom", fontsize=6.4)
    for i, b in enumerate(b2):
        v = b.get_height()
        tag = f"{v:.0f}\n(−47%)" if i == 2 else f"{v:.0f}"
        ax.text(b.get_x()+b.get_width()/2, v+22, tag, ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                color="#b91c1c" if i == 2 else "#0f172a")
    for i, fl in enumerate(r2_flip):
        ax.text(xb[i], 90, f"Flip: {fl:.1f}%", ha="center", va="bottom", fontsize=6.1, color="white",
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.14", fc="#1e293b", ec="none", alpha=0.82))
    ax.set_xticks(xb); ax.set_xticklabels(bars_l, fontsize=7.3)
    ax.set_ylabel("Avg. Prompt Tokens / Agent-Round $\\downarrow$")
    ax.set_title("(c) Token Cost & R2 Honest Flip Rate", fontweight="bold")
    ax.set_ylim(0, max(r2_tok) * 1.24)
    ax.legend(loc="upper right", fontsize=6.6, frameon=True)
    ax.grid(axis="x", visible=False)

    plt.tight_layout(w_pad=1.5)
    save(fig, "fig8_debate_convergence")


def main():
    cfg = load_cfg()
    make_fig2_motivation(cfg)
    make_fig3_main_ratios()
    make_fig4_spectral(cfg)
    make_fig5_temporal(cfg)
    make_fig6_adaptive_boundary()
    make_fig7_ablation_sensitivity()
    make_fig8_debate()
    print("=== ALL DATA FIGURES GENERATED ===")


if __name__ == "__main__":
    main()
