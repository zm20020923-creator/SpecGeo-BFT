"""Stage 5 - publication-grade figures + LaTeX tables + Markdown summary.

Usage: python make_report.py --dataset gsm8k --pool homogeneous
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from core.data import result_dir  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))

STYLE = {
    "SpecGeo-BFT":              {"color": "#b91c1c", "marker": "*", "ms": 9, "lw": 2.6, "ls": "-",  "z": 10},
    "Oracle (honest-only MV)":  {"color": "#111827", "marker": "s", "ms": 4, "lw": 1.6, "ls": "--", "z": 9},
    "BlindGuard (ACL'26)":      {"color": "#7c3aed", "marker": "D", "ms": 5, "lw": 1.6, "ls": "-",  "z": 7},
    "SAC (EMNLP'26)":           {"color": "#0284c7", "marker": "^", "ms": 5, "lw": 1.5, "ls": "-",  "z": 6},
    "G-Safeguard* (ACL'25)":    {"color": "#059669", "marker": "v", "ms": 5, "lw": 1.5, "ls": "-",  "z": 6},
    "G-Safeguard-Sup (ACL'25)": {"color": "#10b981", "marker": "<", "ms": 4, "lw": 1.2, "ls": ":",  "z": 5},
    "CP-WBFT* (2025)":          {"color": "#d97706", "marker": "p", "ms": 5, "lw": 1.4, "ls": "-",  "z": 5},
    "Multi-Krum":               {"color": "#ea580c", "marker": "o", "ms": 4, "lw": 1.4, "ls": "-",  "z": 5},
    "Krum":                     {"color": "#fb923c", "marker": "o", "ms": 3.5, "lw": 1.0, "ls": "--", "z": 3},
    "MajorityVote":             {"color": "#2563eb", "marker": "o", "ms": 4, "lw": 1.2, "ls": "-",  "z": 4},
    "TrimmedMean":              {"color": "#64748b", "marker": "x", "ms": 4, "lw": 1.0, "ls": "--", "z": 3},
    "GeoMedian":                {"color": "#475569", "marker": "+", "ms": 5, "lw": 1.0, "ls": "-.", "z": 3},
    "FoolsGold (RAID'20)":      {"color": "#78350f", "marker": "o", "ms": 3.5, "lw": 1.1, "ls": ":", "z": 2},
}


def _st(m):
    return STYLE.get(m, {"color": None, "marker": "o", "ms": 4, "lw": 1.1, "ls": "-", "z": 3})


def fmt(m, s, stars=""):
    return f"{100 * m:.1f}{stars}" + (f"$\\pm${100 * s:.1f}" if pd.notna(s) and s > 0 else "")


def p_stars(p):
    if pd.isna(p):
        return ""
    return "$^{**}$" if p < 0.01 else ("$^{*}$" if p < 0.05 else "")


def to_md(df: pd.DataFrame, index: bool = True) -> str:
    d = df.reset_index() if index else df.copy()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in d.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) and pd.notna(v) else ("-" if pd.isna(v) else str(v))
                for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k",
                    choices=["gsm8k", "mmlu", "cybermetric", "wmdp_cyber", "open_cyber"])
    ap.add_argument("--pool", default="homogeneous")
    args = ap.parse_args()
    d = result_dir(ROOT, args.pool, args.dataset)
    main_df = pd.read_csv(os.path.join(d, "main.csv"))
    methods = list(dict.fromkeys(main_df["method"]))
    attacks = [a for a in ["fabrication", "hijack", "sleeper", "on_off"]
               if a in set(main_df["attack"])]

    # --- 1. ratio curves (accuracy & ASR vs f/N)
    fig, axes = plt.subplots(2, len(attacks), figsize=(4.4 * len(attacks), 7.4), sharey="row")
    for c, att in enumerate(attacks):
        sub = pd.concat([main_df[main_df.attack == "none"], main_df[main_df.attack == att]])
        for m in methods:
            s = sub[sub.method == m].sort_values("f")
            st = _st(m)
            axes[0, c].errorbar(s.f / 10, 100 * s["acc_att mean"], yerr=100 * s["acc_att std"],
                                color=st["color"], marker=st["marker"], markersize=st["ms"],
                                lw=st["lw"], ls=st["ls"], label=m, capsize=2, zorder=st["z"])
            axes[1, c].plot(s.f / 10, 100 * s["asr mean"], color=st["color"], marker=st["marker"],
                            markersize=st["ms"], lw=st["lw"], ls=st["ls"], label=m, zorder=st["z"])
        axes[0, c].set_title(f"{att}: accuracy (%)", fontsize=11, fontweight="bold")
        axes[1, c].set_title(f"{att}: ASR (%)", fontsize=11, fontweight="bold")
        for r in range(2):
            axes[r, c].set_xlabel("Byzantine ratio $f/N$")
            axes[r, c].grid(alpha=0.28)
    axes[0, 0].set_ylabel("Attacked-task accuracy (%)")
    axes[1, 0].set_ylabel("Attack success rate (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8.2, frameon=True,
               bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(os.path.join(d, "fig_ratio_curves.png"), dpi=180)
    plt.close(fig)

    # --- 2. LaTeX main table (with Wilcoxon stars vs SpecGeo-BFT at f=4)
    wilc_map = {}
    wp = os.path.join(d, "wilcoxon.csv")
    if os.path.exists(wp):
        wdf = pd.read_csv(wp)
        for _, rw in wdf.iterrows():
            wilc_map[(rw["attack"], rw["baseline"])] = rw["p_acc"]

    cols_spec = "c" * (1 + 2 * len(attacks))
    hdr = " & ".join(f"\\multicolumn{{2}}{{c}}{{{a.replace('_', '-')} $f$=3/4}}" for a in attacks)
    lines = [f"\\begin{{tabular}}{{l{cols_spec}}}", "\\toprule",
             f"Method & Clean & {hdr}\\\\", "\\midrule"]
    for m in methods:
        row = [m.replace("_", "\\_")]
        s = main_df[(main_df.method == m) & (main_df.attack == "none")]
        row.append(fmt(s["acc mean"].iloc[0], s["acc std"].iloc[0]))
        for att in attacks:
            for f in [3, 4]:
                s = main_df[(main_df.method == m) & (main_df.attack == att) & (main_df.f == f)]
                st = p_stars(wilc_map.get((att, m))) if f == 4 else ""
                row.append(fmt(s["acc_att mean"].iloc[0], s["acc_att std"].iloc[0], st) if len(s) else "-")
        if m == "SpecGeo-BFT":
            row = [f"\\textbf{{{x}}}" for x in row]
        lines.append(" & ".join(row) + "\\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "% $^{*}$ $p<0.05$, $^{**}$ $p<0.01$ (paired Wilcoxon vs SpecGeo-BFT at $f=4$)."]
    with open(os.path.join(d, "table_main.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    # --- 3. markdown summary
    md = [f"# Results: {args.dataset} / {args.pool}", "",
          "## Main grid (accuracy on attacked tasks / ASR, %)", ""]
    piv = main_df.copy()
    piv["cell"] = [f"{100*a:.1f} / {100*s:.1f}" for a, s in zip(piv["acc_att mean"], piv["asr mean"])]
    piv["cond"] = piv.attack + " f=" + piv.f.astype(str)
    md.append(to_md(piv.pivot(index="method", columns="cond", values="cell").loc[methods]))

    det_cols = [c for c in ["attack", "f", "auroc mean", "f1 mean", "fpr mean"] if c in main_df.columns]
    auc = main_df[main_df.method == "SpecGeo-BFT"][det_cols]
    md += ["", "## SpecGeo-BFT attribution (AUROC, F1@0.5, Honest FPR@0.5)", "", to_md(auc, index=False)]

    hp = os.path.join(d, "hard.csv")
    if os.path.exists(hp):
        hd = pd.read_csv(hp)
        hd4 = hd[hd.f == 4].copy()
        hd4["cell"] = [f"{100*a:.1f} / {100*s:.1f}" if pd.notna(a) else "-"
                       for a, s in zip(hd4["acc_hard mean"], hd4["asr_hard mean"])]
        hd4["cond"] = hd4.attack + " f=" + hd4.f.astype(str)
        md += ["", "## Hard / Contested questions subset (honest non-unanimous, f=4, acc / ASR, %)", "",
               to_md(hd4.pivot(index="method", columns="cond", values="cell").loc[methods])]

    bp = os.path.join(d, "boundary.csv")
    if os.path.exists(bp):
        bd = pd.read_csv(bp)
        bd["cell"] = [f"{100*a:.1f} / {100*s:.1f}" for a, s in zip(bd["acc_att mean"], bd["asr mean"])]
        bd["cond"] = "N=" + bd.N_active.astype(str) + " " + bd.attack
        bo = list(dict.fromkeys(bd["method"]))
        md += ["", "## Critical boundary stress test (f=4, N=10/9/8 -> 40%/44.4%/50% Byzantine)", "",
               to_md(bd.pivot(index="method", columns="cond", values="cell").loc[bo])]

    tp = os.path.join(d, "transient.csv")
    if os.path.exists(tp):
        tr = pd.read_csv(tp)
        md += ["", "## Sleeper transient recovery (first 10 rounds post-switch & steps to W_B<=0.10)", "",
               to_md(tr[tr.f == 4][["method", "acc_t10 mean", "asr_t10 mean", "rec_steps mean", "acc_att mean"]],
                     index=False)]

    p = os.path.join(d, "ablation.csv")
    if os.path.exists(p):
        ab = pd.read_csv(p)
        ab["cell"] = [f"{100*a:.1f} / {100*s:.1f}" for a, s in zip(ab["acc_att mean"], ab["asr mean"])]
        ab["cond"] = ab.attack + " f=" + ab.f.astype(str)
        order = list(dict.fromkeys(ab["method"]))
        md += ["", "## Ablation (acc / ASR, %)", "",
               to_md(ab.pivot(index="method", columns="cond", values="cell").loc[order])]

    if os.path.exists(wp):
        wdf = pd.read_csv(wp)
        md += ["", "## Paired Wilcoxon signed-rank test (SpecGeo-BFT vs baseline, f=4)", "",
               to_md(wdf, index=False)]

    p = os.path.join(d, "adaptive.csv")
    if os.path.exists(p):
        ad = pd.read_csv(p)
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
        for c, att in enumerate(["adaptive_fab", "adaptive_hij"]):
            for m in dict.fromkeys(ad.method):
                s = ad[(ad.attack == att) & (ad.method == m)].sort_values("p_desync")
                st = _st(m)
                axes[c].plot(s.p_desync, 100 * s["asr mean"], color=st["color"], marker=st["marker"],
                             markersize=st["ms"], lw=st["lw"], ls=st["ls"], label=m, zorder=st["z"])
            axes[c].set_title(f"{att} ($f=4$): ASR vs desync prob.", fontsize=11, fontweight="bold")
            axes[c].set_xlabel("$p_{\\mathrm{desync}}$ (colluder acts honestly)")
            axes[c].grid(alpha=0.28)
        axes[0].set_ylabel("Attack success rate (%)")
        axes[0].legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(d, "fig_adaptive.png"), dpi=180)
        plt.close(fig)
        ad["cell"] = [f"{100*a:.1f} / {100*s:.1f}" for a, s in zip(ad["acc_att mean"], ad["asr mean"])]
        ad["cond"] = ad.attack + " p=" + ad.p_desync.astype(str)
        md += ["", "## Adaptive attack, f=4 (acc / ASR, %)", "",
               to_md(ad.pivot(index="method", columns="cond", values="cell"))]

    for name in ["judge.json", "debate.json", "overhead.json"]:
        p = os.path.join(d, name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                md += ["", f"## {name}", "", "```json", json.dumps(json.load(fh), indent=1), "```"]
    with open(os.path.join(d, "SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print(f"wrote {os.path.join(d, 'SUMMARY.md')} and table_main.tex")


if __name__ == "__main__":
    main()
