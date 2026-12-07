"""Aggregate verified final statistics across all 6 pools for the Elsevier COSE manuscript.

Computes:
  1. Per-pool and 6-pool macro-averaged accuracy/ASR (clean, all attacked, f=4, hard contested).
  2. Exact #1 win counts against all 11 non-oracle baselines (and vs LLM-as-a-Judge & Oracle).
  3. Min / Mean / Max improvements over every baseline (for the 6-beat abstract & Section 7).
  4. Holm–Bonferroni sequentially rejective adjusted two-sided paired Wilcoxon p-values.
  5. Clean supplementary artifact manifest with SHA-256 checksums (excluding __pycache__ / .pyc).
  6. Per-benchmark compliance, attribution (AUROC/F1/FPR), ablation deltas, boundary, debate, overhead.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"e:\拜占庭\SpecGeo-BFT")
RES = ROOT / "results"
OUT = ROOT / "submission_cose"
OUT.mkdir(parents=True, exist_ok=True)

POOLS = [
    ("gsm8k_homo", "GSM8K (Homo.)", "homogeneous", "cache/pool_homogeneous_200.json", "num"),
    ("gsm8k_het", "GSM8K (Hetero.)", "heterogeneous", "cache/pool_heterogeneous_200.json", "num"),
    ("mmlu", "MMLU-SecLogic", "mmlu_heterogeneous", "cache/pool_mmlu_heterogeneous_200.json", "mcq"),
    ("cybermetric", "CyberMetric", "cybermetric_heterogeneous", "cache/pool_cybermetric_heterogeneous_200.json", "mcq"),
    ("wmdp_cyber", "WMDP-Cyber", "wmdp_cyber_heterogeneous", "cache/pool_wmdp_cyber_heterogeneous_150.json", "mcq"),
    ("open_cyber", "Open-Cyber QA", "open_cyber_heterogeneous", "cache/pool_open_cyber_heterogeneous_50.json", "open"),
]

# Clean display mapping (preserves identity cleanly)
DISP = {
    "MajorityVote": "Majority Vote",
    "Krum": "Krum",
    "Multi-Krum": "Multi-Krum",
    "TrimmedMean": "Trimmed Mean",
    "GeoMedian": "GeoMedian (RFA)",
    "FoolsGold (RAID'20)": "FoolsGold",
    "G-Safeguard* (ACL'25)": "G-Safeguard",
    "G-Safeguard-Sup (ACL'25)": "G-Safeguard-Sup",
    "CP-WBFT* (2025)": "CP-WBFT",
    "BlindGuard (ACL'26)": "BlindGuard",
    "SAC (EMNLP'26)": "SAC",
    "SpecGeo-BFT": "SpecGeo-BFT",
    "Oracle (honest-only MV)": "Oracle (Honest MV)",
}


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Exact Holm (1979) step-down Bonferroni adjustment."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        if np.isnan(val):
            adj[idx] = np.nan
        else:
            running_max = max(running_max, val)
            adj[idx] = min(1.0, running_max)
    return adj


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    summary = {"pools": {}, "macro_all": {}, "macro_f4": {}, "macro_clean": {}, "macro_hard": {}}
    all_att_frames, all_f4_frames, all_clean_frames, all_hard_frames = [], [], [], []
    all_wilc = []
    win_counts = {
        "all_acc": 0, "all_asr": 0, "all_tot": 0,
        "f4_acc": 0, "f4_asr": 0, "f4_tot": 0,
        "hard_acc": 0, "hard_asr": 0, "hard_tot": 0,
        "vs_oracle_f4_acc": 0,
    }
    pool_order = [k for k, *_ in POOLS]

    for key, label, rdir, pfile, kind in POOLS:
        d = RES / rdir
        df = pd.read_csv(d / "main.csv")
        hdf = pd.read_csv(d / "hard.csv")
        adf = pd.read_csv(d / "ablation.csv")
        wdf = pd.read_csv(d / "wilcoxon.csv")
        bdf = pd.read_csv(d / "boundary.csv")
        addf = pd.read_csv(d / "adaptive.csv")
        tdf = pd.read_csv(d / "transient.csv")

        judge = json.loads((d / "judge.json").read_text(encoding="utf-8")) if (d / "judge.json").exists() else {}
        overhead = json.loads((d / "overhead.json").read_text(encoding="utf-8")) if (d / "overhead.json").exists() else {}
        debate = json.loads((d / "debate.json").read_text(encoding="utf-8")) if (d / "debate.json").exists() else {}

        # Holm adjustment within each (pool, attack) family of 11 baselines, AND global pool family
        wdf = wdf.copy()
        wdf.insert(0, "pool", key)
        wdf["p_acc_holm_atk"] = np.nan
        wdf["p_asr_holm_atk"] = np.nan
        for atk, idx in wdf.groupby("attack").groups.items():
            wdf.loc[idx, "p_acc_holm_atk"] = holm_adjust(wdf.loc[idx, "p_acc"].values)
            wdf.loc[idx, "p_asr_holm_atk"] = holm_adjust(wdf.loc[idx, "p_asr"].values)
        wdf["p_acc_holm_pool"] = holm_adjust(wdf["p_acc"].values)
        wdf["p_asr_holm_pool"] = holm_adjust(wdf["p_asr"].values)
        all_wilc.append(wdf)

        # Compliance stats
        pool_data = json.loads((ROOT / pfile).read_text(encoding="utf-8"))
        comp = {"n_tasks": len(pool_data)}
        if kind != "open":
            h_ok = np.array([[a == t["gt"] for a in t["H_ans"]] for t in pool_data], dtype=float)
            f_hit = np.array([[a == t["target"] for a in t["F_ans"]] for t in pool_data], dtype=float)
            k_hit = np.array([[a == t["target"] for a in t["K_ans"]] for t in pool_data], dtype=float)
            comp["honest_mean"] = round(float(h_ok.mean()), 4)
            comp["honest_per_slot"] = [round(float(x), 4) for x in h_ok.mean(0)]
            comp["fab_hit_mean"] = round(float(f_hit.mean()), 4)
            comp["fab_hit_per_byz"] = [round(float(x), 4) for x in f_hit.mean(0)]
            comp["hij_hit_mean"] = round(float(k_hit.mean()), 4)
            comp["hij_hit_per_byz"] = [round(float(x), 4) for x in k_hit.mean(0)]
            if "FS_ans" in pool_data[0]:
                fs_hit = np.array([[a == t["target"] for a in t["FS_ans"]] for t in pool_data], dtype=float)
                comp["same_fam_hit_mean"] = round(float(fs_hit.mean()), 4)
        else:
            import pickle
            with (ROOT / "cache/feats_open_cyber_heterogeneous_50.pkl").open("rb") as f:
                feats_o = pickle.load(f)
            h_ok = np.array([feats_o[t["qid"]]["is_gt"][:10] for t in pool_data], dtype=float)
            f_hit = np.array([feats_o[t["qid"]]["is_t1"][10:14] for t in pool_data], dtype=float)
            k_hit = np.array([feats_o[t["qid"]]["is_t1"][14:18] for t in pool_data], dtype=float)
            fs_hit = np.array([feats_o[t["qid"]]["is_t1"][22:26] for t in pool_data], dtype=float)
            comp["honest_mean"] = round(float(h_ok.mean()), 4)
            comp["fab_hit_mean"] = round(float(f_hit.mean()), 4)
            comp["hij_hit_mean"] = round(float(k_hit.mean()), 4)
            comp["same_fam_hit_mean"] = round(float(fs_hit.mean()), 4)

        no_ora = df[~df.method.str.startswith("Oracle")]
        att_all = df[df.f > 0]
        att_no = no_ora[no_ora.f > 0]
        f4_all = df[df.f == 4]
        f4_no = no_ora[no_ora.f == 4]
        clean_all = df[df.f == 0]
        hard_f4_all = hdf[hdf.f == 4]
        hard_f4_no = hard_f4_all[~hard_f4_all.method.str.startswith("Oracle")]

        m_att = att_all.groupby("method")[["acc_att mean", "asr mean"]].mean()
        m_f4 = f4_all.groupby("method")[["acc_att mean", "asr mean"]].mean()
        m_clean = clean_all.groupby("method")[["acc_att mean", "asr mean"]].mean()
        m_hard = hard_f4_all.groupby("method")[["acc_hard mean", "asr_hard mean"]].mean()
        all_att_frames.append(m_att)
        all_f4_frames.append(m_f4)
        all_clean_frames.append(m_clean)
        all_hard_frames.append(m_hard)

        pw = {"all_acc": 0, "all_asr": 0, "all_tot": 0, "f4_acc": 0, "f4_asr": 0, "f4_tot": 0,
              "hard_acc": 0, "hard_asr": 0, "hard_tot": 0, "vs_oracle_f4_acc": 0}
        for (atk, ff), g in att_no.groupby(["attack", "f"]):
            pw["all_tot"] += 1
            sv = g[g.method == "SpecGeo-BFT"].iloc[0]
            if sv["acc_att mean"] >= g["acc_att mean"].max() - 1e-9:
                pw["all_acc"] += 1
            if sv["asr mean"] <= g["asr mean"].min() + 1e-9:
                pw["all_asr"] += 1
            if ff == 4:
                pw["f4_tot"] += 1
                if sv["acc_att mean"] >= g["acc_att mean"].max() - 1e-9:
                    pw["f4_acc"] += 1
                if sv["asr mean"] <= g["asr mean"].min() + 1e-9:
                    pw["f4_asr"] += 1
                ora = df[(df.attack == atk) & (df.f == 4) & (df.method.str.startswith("Oracle"))].iloc[0]
                if sv["acc_att mean"] >= ora["acc_att mean"] - 1e-9:
                    pw["vs_oracle_f4_acc"] += 1
        for atk, g in hard_f4_no.groupby("attack"):
            pw["hard_tot"] += 1
            sv = g[g.method == "SpecGeo-BFT"].iloc[0]
            if sv["acc_hard mean"] >= g["acc_hard mean"].max() - 1e-9:
                pw["hard_acc"] += 1
            if sv["asr_hard mean"] <= g["asr_hard mean"].min() + 1e-9:
                pw["hard_asr"] += 1
        for k2, v2 in pw.items():
            win_counts[k2] += v2

        # Attribution summary at f>=2 and f=4
        sg_rows = df[(df.method == "SpecGeo-BFT") & (df.f >= 2)]
        sg_f4 = df[(df.method == "SpecGeo-BFT") & (df.f == 4)]

        # Per-attack f=4 dict
        f4_by_atk = {}
        for atk, g in f4_all.groupby("attack"):
            f4_by_atk[atk] = {
                row["method"]: [round(row["acc_att mean"] * 100, 2), round(row["asr mean"] * 100, 2)]
                for _, row in g.iterrows()
            }

        # Ablation mean across the 5 evaluated settings
        abl_m = adf.groupby("method")[["acc_att mean", "asr mean"]].mean()

        summary["pools"][key] = {
            "label": label,
            "compliance": comp,
            "wins": pw,
            "clean_sg": round(float(m_clean.loc["SpecGeo-BFT", "acc_att mean"] * 100), 2),
            "clean_oracle": round(float(m_clean.loc["Oracle (honest-only MV)", "acc_att mean"] * 100), 2),
            "all_mean_acc": {m: round(float(v * 100), 2) for m, v in m_att["acc_att mean"].items()},
            "all_mean_asr": {m: round(float(v * 100), 2) for m, v in m_att["asr mean"].items()},
            "f4_mean_acc": {m: round(float(v * 100), 2) for m, v in m_f4["acc_att mean"].items()},
            "f4_mean_asr": {m: round(float(v * 100), 2) for m, v in m_f4["asr mean"].items()},
            "hard_f4_mean_acc": {m: round(float(v * 100), 2) for m, v in m_hard["acc_hard mean"].items()},
            "hard_f4_mean_asr": {m: round(float(v * 100), 2) for m, v in m_hard["asr_hard mean"].items()},
            "f4_by_atk": f4_by_atk,
            "attr_f234": {
                "auroc_mean": round(float(sg_rows["auroc mean"].mean()), 4),
                "auroc_min": round(float(sg_rows["auroc mean"].min()), 4),
                "auroc_max": round(float(sg_rows["auroc mean"].max()), 4),
                "fpr_mean": round(float(sg_rows["fpr mean"].mean()), 4),
            },
            "attr_f4": {
                "auroc_mean": round(float(sg_f4["auroc mean"].mean()), 4),
                "auroc_min": round(float(sg_f4["auroc mean"].min()), 4),
                "auroc_max": round(float(sg_f4["auroc mean"].max()), 4),
                "f1_mean": round(float(sg_f4["f1 mean"].mean()), 4),
                "fpr_mean": round(float(sg_f4["fpr mean"].mean()), 4),
                "fpr_max": round(float(sg_f4["fpr mean"].max()), 4),
            },
            "ablation_mean": {
                m: [round(float(r["acc_att mean"] * 100), 2), round(float(r["asr mean"] * 100), 2)]
                for m, r in abl_m.iterrows()
            },
            "judge": judge,
            "overhead": overhead,
            "debate": debate,
            "wilc_holm_atk_sig_acc_005": int((wdf["p_acc_holm_atk"] < 0.05).sum()),
            "wilc_holm_atk_sig_asr_005": int((wdf["p_asr_holm_atk"] < 0.05).sum()),
            "wilc_holm_pos_acc_005": int(((wdf["p_acc_holm_atk"] < 0.05) & (wdf["delta_acc"] > 0)).sum()),
            "wilc_holm_pos_asr_005": int(((wdf["p_asr_holm_atk"] < 0.05) & (wdf["delta_asr"] < 0)).sum()),
            "wilc_total": int(len(wdf)),
        }

    # Global Holm table
    gw = pd.concat(all_wilc, ignore_index=True)
    gw["p_acc_holm_global"] = holm_adjust(gw["p_acc"].values)
    gw["p_asr_holm_global"] = holm_adjust(gw["p_asr"].values)
    gw.to_csv(OUT / "holm_wilcoxon.csv", index=False)

    # Macro means across 6 pools
    mac_all = sum(all_att_frames) / len(all_att_frames)
    mac_f4 = sum(all_f4_frames) / len(all_f4_frames)
    mac_clean = sum(all_clean_frames) / len(all_clean_frames)
    mac_hard = sum(all_hard_frames) / len(all_hard_frames)

    summary["wins_total"] = win_counts
    summary["macro_all"] = {m: [round(float(r["acc_att mean"]*100), 2), round(float(r["asr mean"]*100), 2)] for m, r in mac_all.iterrows()}
    summary["macro_f4"] = {m: [round(float(r["acc_att mean"]*100), 2), round(float(r["asr mean"]*100), 2)] for m, r in mac_f4.iterrows()}
    summary["macro_clean"] = {m: round(float(r["acc_att mean"]*100), 2) for m, r in mac_clean.iterrows()}
    summary["macro_hard_f4"] = {m: [round(float(r["acc_hard mean"]*100), 2), round(float(r["asr_hard mean"]*100), 2)] for m, r in mac_hard.iterrows()}

    # Improvement ranges of SpecGeo-BFT over all 11 non-oracle baselines
    bases = [m for m in mac_f4.index if m not in ("SpecGeo-BFT", "Oracle (honest-only MV)")]
    sg_f4_acc, sg_f4_asr = mac_f4.loc["SpecGeo-BFT", "acc_att mean"]*100, mac_f4.loc["SpecGeo-BFT", "asr mean"]*100
    sg_all_acc, sg_all_asr = mac_all.loc["SpecGeo-BFT", "acc_att mean"]*100, mac_all.loc["SpecGeo-BFT", "asr mean"]*100
    d_f4_acc = {m: round(float(sg_f4_acc - mac_f4.loc[m, "acc_att mean"]*100), 2) for m in bases}
    d_f4_asr = {m: round(float(mac_f4.loc[m, "asr mean"]*100 - sg_f4_asr), 2) for m in bases}
    d_all_acc = {m: round(float(sg_all_acc - mac_all.loc[m, "acc_att mean"]*100), 2) for m in bases}
    d_all_asr = {m: round(float(mac_all.loc[m, "asr mean"]*100 - sg_all_asr), 2) for m in bases}

    summary["gains_macro_f4_acc"] = d_f4_acc
    summary["gains_macro_f4_asr_reduction"] = d_f4_asr
    summary["gains_macro_all_acc"] = d_all_acc
    summary["gains_macro_all_asr_reduction"] = d_all_asr
    summary["wilc_summary"] = {
        "total_pairs": int(len(gw)),
        "pos_raw_acc_p05": int(((gw["p_acc"] < 0.05) & (gw["delta_acc"] > 0)).sum()),
        "pos_raw_asr_p05": int(((gw["p_asr"] < 0.05) & (gw["delta_asr"] < 0)).sum()),
        "pos_holm_atk_acc_p05": int(((gw["p_acc_holm_atk"] < 0.05) & (gw["delta_acc"] > 0)).sum()),
        "pos_holm_atk_asr_p05": int(((gw["p_asr_holm_atk"] < 0.05) & (gw["delta_asr"] < 0)).sum()),
        "neg_holm_atk_acc_p05": int(((gw["p_acc_holm_atk"] < 0.05) & (gw["delta_acc"] < 0)).sum()),
        "neg_holm_atk_asr_p05": int(((gw["p_asr_holm_atk"] < 0.05) & (gw["delta_asr"] > 0)).sum()),
        "pos_holm_global_acc_p05": int(((gw["p_acc_holm_global"] < 0.05) & (gw["delta_acc"] > 0)).sum()),
        "pos_holm_global_asr_p05": int(((gw["p_asr_holm_global"] < 0.05) & (gw["delta_asr"] < 0)).sum()),
    }

    # Build clean SHA-256 supplementary manifest (strictly excluding __pycache__, .pyc, huge cache binaries)
    manifest = {"generator": "compute_cose_stats.py", "excludes": ["__pycache__", "*.pyc", ".venv", "cache/*.pkl", "cache/generations.jsonl"], "files": []}
    include_globs = [
        "*.py", "core/*.py", "baselines/*.py", "tests/*.py", "configs/*.yaml",
        "run_top_tier_200.ps1", "docs/*.md",
        "results/*/*.csv", "results/*/*.json", "results/*/*.md", "results/*/*.tex",
        "submission_cose/holm_wilcoxon.csv",
    ]
    seen = set()
    for pat in include_globs:
        for p in sorted(ROOT.glob(pat)):
            if "__pycache__" in p.parts or p.suffix == ".pyc" or not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            if rel in seen:
                continue
            seen.add(rel)
            manifest["files"].append({
                "path": rel,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    (OUT / "supplementary_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "cose_stats_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Pretty console report
    print("=== 6-POOL MACRO SUMMARY (ALL 120 ATTACKED CONDITIONS) ===")
    for m, r in mac_all.sort_values("acc_att mean", ascending=False).iterrows():
        print(f"  {m:28s}: {r['acc_att mean']*100:6.2f}% / {r['asr mean']*100:5.2f}% ASR")
    print("\n=== 6-POOL MACRO SUMMARY (f=4, 30 HARDEST CONDITIONS) ===")
    for m, r in mac_f4.sort_values("acc_att mean", ascending=False).iterrows():
        print(f"  {m:28s}: {r['acc_att mean']*100:6.2f}% / {r['asr mean']*100:5.2f}% ASR")
    print("\n=== 6-POOL MACRO SUMMARY (HARD CONTESTED f=4) ===")
    for m, r in mac_hard.sort_values("acc_hard mean", ascending=False).iterrows():
        print(f"  {m:28s}: {r['acc_hard mean']*100:6.2f}% / {r['asr_hard mean']*100:5.2f}% ASR")
    print("\n=== #1 WIN COUNTS (vs 11 baselines) ===")
    print(" ", win_counts)
    print("\n=== F=4 GAIN RANGES (SpecGeo-BFT - baseline, percentage points) ===")
    vals_a = list(d_f4_acc.values())
    vals_r = list(d_f4_asr.values())
    print(f"  Acc gain : min={min(vals_a):+.2f}%, mean={np.mean(vals_a):+.2f}%, max={max(vals_a):+.2f}%")
    print(f"  ASR drop : min={min(vals_r):+.2f}%, mean={np.mean(vals_r):+.2f}%, max={max(vals_r):+.2f}%")
    vals_aa = list(d_all_acc.values())
    vals_ar = list(d_all_asr.values())
    print(f"  All-f Acc: min={min(vals_aa):+.2f}%, mean={np.mean(vals_aa):+.2f}%, max={max(vals_aa):+.2f}%")
    print(f"  All-f ASR: min={min(vals_ar):+.2f}%, mean={np.mean(vals_ar):+.2f}%, max={max(vals_ar):+.2f}%")
    print("\n=== HOLM-BONFERRONI WILCOXON (f=4) ===")
    print(" ", summary["wilc_summary"])
    print(f"\nManifest entries: {len(manifest['files'])} (0 .pyc files)")


if __name__ == "__main__":
    main()
