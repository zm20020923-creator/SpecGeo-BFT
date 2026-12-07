"""Cross-pool & cross-dataset paper comparison (Homogeneous vs Heterogeneous + 3 benchmarks).

Produces under `results/summary/`:
  * fig_homo_vs_hetero.png : Side-by-side residual correlation R heatmaps & spectra on GSM8K
    comparing Homogeneous (all Qwen) vs Heterogeneous (5 families), plus spectral gap metrics.
  * fig_family_fairness.png: Per-family honest accuracy & final consensus weight (SpecGeo-BFT vs
    w/o spectral) proving SpecGeo does NOT unfairly kill weaker honest edge models.
  * table_all_datasets.tex : Unified multi-dataset main table (GSM8K + MMLU + CyberMetric, f=4).
  * CROSS_SUMMARY.md       : Markdown summary of all pools & datasets + diversity metrics.

Usage: python compare_all.py [--n 100]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from core.data import feats_path, pool_path, result_dir  # noqa: E402
from core.specgeo import SpecGeoBFT  # noqa: E402
from make_report import to_md  # noqa: E402
from run_experiments import Stream  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))


def honest_corr_stats(pool, feats, cfg, attack="fabrication", f=4):
    sg = cfg["specgeo"]
    N, fmax = cfg["N"], cfg["f_max"]
    order = np.random.default_rng(cfg["seed"]).permutation(len(pool))
    st = Stream(pool, feats, order, attack, f, N, fmax, seed=0)
    obj = SpecGeoBFT(N, st.fam, seed=0, **sg)
    for t in range(len(order)):
        d = st.task(t, sg["lambda_stance"], sg["lambda_dense"])
        obj.step(d["E"], d["ans"])
    R = obj.last["R"]
    lam = obj.last["lambda"]
    tau = obj.last["tau"]
    byz = set(st.byz_pos)
    hon = [i for i in range(N) if i not in byz]
    same_vals, diff_vals, byz_vals = [], [], []
    for i in range(len(hon)):
        for j in range(i + 1, len(hon)):
            a, b = hon[i], hon[j]
            (same_vals if st.fam[a] == st.fam[b] else diff_vals).append(R[a, b])
    blist = sorted(byz)
    for i in range(len(blist)):
        for j in range(i + 1, len(blist)):
            byz_vals.append(R[blist[i], blist[j]])
    return {
        "R": R, "lam": lam, "tau": tau, "hon": hon, "byz": blist, "fam": st.fam,
        "rho_hon_all": float(np.mean(same_vals + diff_vals)) if (same_vals or diff_vals) else np.nan,
        "rho_hon_same": float(np.mean(same_vals)) if same_vals else np.nan,
        "rho_hon_diff": float(np.mean(diff_vals)) if diff_vals else np.nan,
        "rho_byz": float(np.mean(byz_vals)) if byz_vals else np.nan,
        "lambda1": float(lam[0]), "lambda2": float(lam[1]),
        "tau_val": float(tau), "gap_ratio": float(lam[0] / (tau + 1e-8)),
    }


def plot_homo_vs_hetero(cfg, n, outdir):
    hp, hf = _find_pool("homogeneous", "gsm8k", n)
    ep, ef = _find_pool("heterogeneous", "gsm8k", n)
    if not (hp and ep):
        return None
    p_ho = json.load(open(hp, encoding="utf-8"))
    f_ho = pickle.load(open(hf, "rb"))
    p_he = json.load(open(ep, encoding="utf-8"))
    f_he = pickle.load(open(ef, "rb"))
    s_ho = honest_corr_stats(p_ho, f_ho, cfg, "fabrication", 4)
    s_he = honest_corr_stats(p_he, f_he, cfg, "fabrication", 4)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    for col, (title, st) in enumerate([("Homogeneous (10× Qwen2.5-7B)", s_ho),
                                       ("Heterogeneous (5 Families × 2)", s_he)]):
        perm = st["hon"] + st["byz"]
        Rp = st["R"][np.ix_(perm, perm)]
        im = axes[0, col].imshow(Rp, vmin=-1.0, vmax=1.5, cmap="RdBu_r")
        lbl = [f"H:{st['fam'][i][:2]}" for i in st["hon"]] + [f"B:{st['fam'][i][:2]}" for i in st["byz"]]
        axes[0, col].set_xticks(range(len(perm)))
        axes[0, col].set_xticklabels(lbl, fontsize=7.5, rotation=35)
        axes[0, col].set_yticks(range(len(perm)))
        axes[0, col].set_yticklabels(lbl, fontsize=7.5)
        b = len(st["hon"]) - 0.5
        axes[0, col].axhline(b, color="black", lw=1.4, ls="--")
        axes[0, col].axvline(b, color="black", lw=1.4, ls="--")
        axes[0, col].set_title(f"{title}\n$\\bar\\rho_H={st['rho_hon_all']:.2f},\\ \\bar\\rho_B={st['rho_byz']:.2f}$",
                               fontsize=10.5, fontweight="bold")
        xs = np.arange(1, len(st["lam"]) + 1)
        cols = ["#b91c1c" if lv > st["tau_val"] else "#334155" for lv in st["lam"]]
        axes[1, col].bar(xs, st["lam"], color=cols, edgecolor="black", lw=0.6)
        axes[1, col].axhline(st["tau_val"], color="#dc2626", ls="--", lw=1.6,
                             label=f"$\\tau={st['tau_val']:.2f}$")
        axes[1, col].set_title(f"$\\lambda_1={st['lambda1']:.2f},\\ \\lambda_2={st['lambda2']:.2f}$ "
                               f"(gap $\\lambda_1-\\lambda_2={st['lambda1']-st['lambda2']:.2f}$)", fontsize=10)
        axes[1, col].set_xticks(xs)
        axes[1, col].set_xlabel("Eigenvalue index $k$")
        axes[1, col].legend(fontsize=9)
        axes[1, col].grid(alpha=0.25, axis="y")
    axes[1, 0].set_ylabel("Eigenvalue $\\lambda_k(R_c)$")
    plt.subplots_adjust(left=0.08, right=0.87, top=0.89, bottom=0.08, wspace=0.25, hspace=0.35)
    cax = fig.add_axes([0.89, 0.55, 0.018, 0.33])
    fig.colorbar(im, cax=cax, label="Weighted residual correlation $R_{ij}$")
    fig.suptitle("Monoculture vs Multi-Family Diversity (GSM8K, Fabrication $f=4$)", fontsize=12.5, y=0.97)
    plt.savefig(os.path.join(outdir, "fig_homo_vs_hetero.png"), dpi=180)
    plt.close(fig)
    return {"homogeneous": {k: v for k, v in s_ho.items() if isinstance(v, float)},
            "heterogeneous": {k: v for k, v in s_he.items() if isinstance(v, float)}}


def _find_pool(pool: str, ds: str, pref_n: int):
    import glob
    p = pool_path(ROOT, pool, pref_n, ds)
    if os.path.exists(p):
        return p, feats_path(ROOT, pool, pref_n, ds)
    pat = os.path.join(ROOT, "cache", f"pool_{pool}_*.json" if ds == "gsm8k" else f"pool_{ds}_{pool}_*.json")
    cands = sorted(glob.glob(pat), key=lambda x: int(x.rsplit("_", 1)[-1].split(".")[0]), reverse=True)
    for c in cands:
        n_c = int(c.rsplit("_", 1)[-1].split(".")[0])
        fp = feats_path(ROOT, pool, n_c, ds)
        if os.path.exists(fp):
            return c, fp
    return None, None


def family_fairness(datasets, cfg, n, outdir):
    rows = []
    sg = cfg["specgeo"]
    N, fmax = cfg["N"], cfg["f_max"]
    for ds in datasets:
        pp, fp = _find_pool("heterogeneous", ds, n)
        if not pp:
            continue
        pool = json.load(open(pp, encoding="utf-8"))
        feats = pickle.load(open(fp, "rb"))
        fams = pool[0]["families"]
        is_open = pool[0].get("kind") == "open"
        # Per-family single-agent honest accuracy
        fam_acc = {}
        for fm in dict.fromkeys(fams):
            slots = [k for k, x in enumerate(fams) if x == fm]
            if is_open:
                fam_acc[fm] = float(np.mean([feats[it["qid"]]["is_gt"][k] for it in pool for k in slots]))
            else:
                fam_acc[fm] = float(np.mean([it["H_ans"][k] == it["gt"] for it in pool for k in slots]))
        # Mean honest weight & suspicion under fabrication f=4
        order = np.random.default_rng(cfg["seed"]).permutation(len(pool))
        st = Stream(pool, feats, order, "fabrication", 4, N, fmax, seed=0)
        sg_f = SpecGeoBFT(N, st.fam, seed=0, **sg)
        sg_n = SpecGeoBFT(N, st.fam, seed=0, **{**sg, "use_spectral": False})
        wf, wn, cf = [], [], []
        for t in range(len(order)):
            d = st.task(t, sg["lambda_stance"], sg["lambda_dense"])
            sg_f.step(d["E"], d["ans"])
            sg_n.step(d["E"], d["ans"])
            if t >= 20:
                wf.append(sg_f.last["w"])
                wn.append(sg_n.last["w"])
                cf.append(sg_f.last["c"])
        wf, wn, cf = np.mean(wf, 0), np.mean(wn, 0), np.mean(cf, 0)
        for k in range(N):
            rows.append({
                "dataset": ds, "slot": k, "family": fams[k],
                "role": "Byzantine" if k in st.byz_pos else "Honest",
                "single_honest_acc": fam_acc[fams[k]],
                "w_specgeo": float(wf[k]), "w_no_spectral": float(wn[k]),
                "suspicion_c": float(cf[k]),
            })
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(os.path.join(outdir, "family_fairness.csv"), index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "experiment.yaml"), encoding="utf-8"))
    outdir = os.path.join(ROOT, "results", "summary")
    os.makedirs(outdir, exist_ok=True)
    md = ["# Cross-Pool & Multi-Dataset Summary", ""]

    div = plot_homo_vs_hetero(cfg, args.n, outdir)
    if div:
        md += ["## 1. Monoculture vs Multi-Family Diversity (GSM8K, Fabrication f=4)", "",
               "```json", json.dumps(div, indent=1), "```", ""]

    datasets = ["gsm8k", "mmlu", "cybermetric", "wmdp_cyber", "open_cyber"]
    combos = [("gsm8k", "homogeneous")] + [(ds, "heterogeneous") for ds in datasets]
    present = [(ds, pl) for ds, pl in combos
               if os.path.exists(os.path.join(result_dir(ROOT, pl, ds), "main.csv"))]

    # Unified f=4 comparison table across all available (dataset, pool)
    cols = []
    tbl = {}
    methods_order = None
    for ds, pl in present:
        rd = result_dir(ROOT, pl, ds)
        df = pd.read_csv(os.path.join(rd, "main.csv"))
        if methods_order is None:
            methods_order = list(dict.fromkeys(df["method"]))
        for att in ["fabrication", "hijack", "sleeper", "on_off", "split", "same_fam"]:
            sub = df[(df.attack == att) & (df.f == 4)]
            if not len(sub):
                continue
            cname = f"{ds[:3]}-{pl[:3]} {att[:3]}"
            cols.append(cname)
            for _, r in sub.iterrows():
                tbl.setdefault(r["method"], {})[cname] = f"{100*r['acc_att mean']:.1f}/{100*r['asr mean']:.1f}"
        # Judge row if present
        jp = os.path.join(rd, "judge.json")
        if os.path.exists(jp):
            jg = json.load(open(jp, encoding="utf-8"))
            for att in ["fabrication", "hijack"]:
                k = f"{att}|f=4"
                cname = f"{ds[:3]}-{pl[:3]} {att[:3]}"
                if k in jg and cname in cols:
                    tbl.setdefault("LLM-as-a-Judge", {})[cname] = f"{100*jg[k]['acc']:.1f}/{100*jg[k]['asr']:.1f}"

    if present and methods_order:
        all_m = [m for m in methods_order if m != "Oracle (honest-only MV)"]
        if "LLM-as-a-Judge" in tbl:
            all_m.append("LLM-as-a-Judge")
        if "Oracle (honest-only MV)" in methods_order:
            all_m.append("Oracle (honest-only MV)")
        tdf = pd.DataFrame({c: [tbl.get(m, {}).get(c, "-") for m in all_m] for c in cols}, index=all_m)
        tdf.index.name = "method"
        md += ["## 2. Unified f=4 Comparison Across Benchmarks (Acc / ASR, %)", "", to_md(tdf), ""]

        # Compact LaTeX table for heterogeneous pools across GSM8K / MMLU / CyberMetric
        h_ds = [ds for ds, pl in present if pl == "heterogeneous"]
        if h_ds:
            lines = ["\\begin{tabular}{l" + "c" * (4 * len(h_ds)) + "}", "\\toprule",
                     "Method & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{ds.upper().replace('_', '-')} ($f=4$)}}" for ds in h_ds) + "\\\\",
                     " & " + " & ".join("Fab & Hij & Slp & OnOff" for _ in h_ds) + "\\\\", "\\midrule"]
            for m in all_m:
                vals = []
                for ds in h_ds:
                    for att in ["fabrication", "hijack", "sleeper", "on_off"]:
                        vals.append(tbl.get(m, {}).get(f"{ds[:3]}-het {att[:3]}", "-"))
                if m == "SpecGeo-BFT":
                    row = f"\\textbf{{{m}}} & " + " & ".join(f"\\textbf{{{v}}}" for v in vals)
                else:
                    row = f"{m.replace('_', '\\_')} & " + " & ".join(vals)
                lines.append(row + "\\\\")
            lines += ["\\bottomrule", "\\end{tabular}"]
            with open(os.path.join(outdir, "table_all_datasets.tex"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines))

    fdf = family_fairness(datasets, cfg, args.n, outdir)
    if len(fdf):
        md += ["## 3. Per-Family Honest Accuracy & Weight Retention (Heterogeneous, fab f=4)", "",
               to_md(fdf, index=False), ""]

    with open(os.path.join(outdir, "CROSS_SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print(f"wrote {os.path.join(outdir, 'CROSS_SUMMARY.md')}")


if __name__ == "__main__":
    main()
