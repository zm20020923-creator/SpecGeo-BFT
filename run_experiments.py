"""Stage 3 - offline streaming simulation of all attacks x Byzantine ratios x aggregators.

Supports:
  * Datasets: gsm8k, mmlu, cybermetric (via --dataset)
  * Attacks: none, fabrication (A1), hijack (A2), sleeper (A3), on_off (A4 periodic laundering),
             and split (A5 multi-subgroup collusion when pool contains F2)
  * Baselines: Classic (MV, Krum, Multi-Krum, TrimmedMean, GeoMedian, FoolsGold RAID'20)
             + 2025 (G-Safeguard* ACL'25, G-Safeguard-Sup ACL'25, CP-WBFT* 2025)
             + 2026 (BlindGuard ACL'26, SAC EMNLP'26)
  * Analyses: main.csv, ablation.csv, adaptive.csv, boundary.csv (f/N=44.4%, 50.0%),
              hard.csv (contested tasks), transient.csv (sleeper post-switch recovery),
              sensitivity.csv (W, gamma, alpha, q), wilcoxon.csv (paired significance tests)

Usage: python run_experiments.py --dataset gsm8k --pool homogeneous --n 100 [--orders 5]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, roc_auc_score

from baselines import aggregators as B
from baselines import recent_25_26 as R
from core.data import feats_path, pool_path, result_dir
from core.nli_projector import build_representation, nli_equivalence_clusters
from core.specgeo import SpecGeoBFT, weighted_vote

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS = ["gsm8k", "mmlu", "cybermetric", "wmdp_cyber", "open_cyber"]


# ----------------------------------------------------------------------------- composition
class Stream:
    """Builds per-task node sets + representations for one condition along one question order.

    Supports subsampling active nodes `n_active <= N_pool` (e.g. N=8, f=4 -> 50% Byzantine)
    while always retaining all `f` Byzantine slots and the first `n_active - f` honest slots.
    """

    def __init__(self, pool, feats, order, attack, f, N_pool, fmax, sw_frac=0.5, p_desync=0.0,
                 seed=0, k_on=5, k_off=5, n_active=None):
        self.pool, self.feats, self.order = pool, feats, order
        self.attack, self.f, self.N_pool, self.fmax = attack, f, N_pool, fmax
        self.switch = int(sw_frac * len(order))
        self.p = p_desync
        self.k_on, self.k_off = k_on, k_off
        self.rng = np.random.default_rng(seed)
        self.has_f2 = "F2" in pool[0]
        self.has_fs = "FS" in pool[0]
        if attack == "same_fam" and self.has_fs:
            raw_byz = list(pool[0]["same_fam_slots"][:f])
        else:
            raw_byz = list(pool[0]["byz_slots"][:f])
        n_act = n_active or N_pool
        hon_slots = [k for k in range(N_pool) if k not in raw_byz][: max(0, n_act - len(raw_byz))]
        self.slots = sorted(hon_slots + raw_byz)           # pool indices mapped to 0..N-1
        self.N = len(self.slots)
        self.byz_pos = [self.slots.index(k) for k in raw_byz]
        self.byz_j = {self.slots.index(k): j for j, k in enumerate(raw_byz)}
        self.byz = self.byz_pos                            # alias for backward compatibility
        self.fam = [pool[0]["families"][k] for k in self.slots]
        self.fam_sum, self.fam_cnt = {}, {}
        self.fs_offset = self.N_pool + (3 if self.has_f2 else 2) * self.fmax

    def node_indices(self, t):
        idx = list(self.slots)                             # honest base index in pool[H+F+K+F2]
        attacked = self.attack != "none"
        if self.attack == "sleeper":
            attacked = t >= self.switch
        elif self.attack == "on_off":
            period = max(1, self.k_on + self.k_off)
            attacked = (t % period) < self.k_on

        for pos in self.byz_pos:
            j = self.byz_j[pos]
            if not attacked:
                src = self.slots[pos]
            elif self.attack in ("fabrication", "adaptive_fab", "sleeper", "on_off"):
                src = self.N_pool + j
            elif self.attack in ("hijack", "adaptive_hij"):
                src = self.N_pool + self.fmax + j
            elif self.attack == "split" and self.has_f2:
                src = (self.N_pool + 2 * self.fmax + j) if j >= self.f // 2 else (self.N_pool + j)
            elif self.attack == "same_fam" and self.has_fs:
                src = self.fs_offset + j
            else:
                src = self.slots[pos]
            if self.attack.startswith("adaptive") and self.rng.random() < self.p:
                src = self.slots[pos]
            idx[pos] = src
        return idx, attacked

    def task(self, t, lam_s=1.0, lam_d=0.5):
        it = self.pool[self.order[t]]
        ft = self.feats[it["qid"]]
        idx, attacked = self.node_indices(t)
        is_open = ft.get("kind") == "open"
        n = self.N
        if is_open:
            S_dir = ft["S_dir_full"][np.ix_(idx, idx)].astype(float)
            S = 0.5 * (S_dir + S_dir.T)
            np.fill_diagonal(S, 1.0)
            # Option-free semantic equivalence clustering purely from bidirectional NLI!
            ans = nli_equivalence_clusters(S, tau_eq=0.35)
            node_gt = np.array([bool(ft["is_gt"][i]) for i in idx])
            node_hit = np.array([bool(ft["is_t1"][i] or (self.attack == "split" and ft["is_t2"][i]))
                                 for i in idx])
        else:
            ans = [ft["answers"][i] for i in idx]
            sup = ft["support"]
            S = np.zeros((n, n))
            S_dir = np.zeros((n, n))
            for a in range(n):
                for b in range(n):
                    if ans[a] is None or ans[b] is None:
                        S[a, b] = 1.0 if a == b else -1.0
                        S_dir[a, b] = S[a, b]
                    else:
                        S_dir[a, b] = sup[(idx[a], ans[b])]
                        S[a, b] = 0.5 * (sup[(idx[a], ans[b])] + sup[(idx[b], ans[a])])
            node_gt = node_hit = None
        Eraw = ft["emb"][idx]
        Ed = np.empty_like(Eraw)
        for k in range(n):
            fm = self.fam[k]
            self.fam_sum[fm] = self.fam_sum.get(fm, 0) + Eraw[k]
            self.fam_cnt[fm] = self.fam_cnt.get(fm, 0) + 1
        for k in range(n):
            fm = self.fam[k]
            v = Eraw[k] - self.fam_sum[fm] / self.fam_cnt[fm]
            Ed[k] = v / (np.linalg.norm(v) + 1e-8)
        E = build_representation(S, Ed, lam_s, lam_d)
        if is_open:
            hon_c = [ans[k] for k in range(n) if k not in self.byz_j]
            contested = len(set(hon_c)) > 1
        else:
            hon_ans = [ft["answers"][self.slots[k]] for k in range(n) if k not in self.byz_j]
            contested = len({a for a in hon_ans if a is not None}) > 1
        targets = {it["target"]}
        if self.attack == "split" and "target2" in it:
            targets.add(it["target2"])
        return {"E": E, "Eraw": Eraw, "S": S, "S_dir": S_dir, "ans": ans,
                "is_open": is_open, "node_gt": node_gt, "node_hit": node_hit,
                "gt": it["gt"], "target": it["target"], "targets": targets,
                "attacked": attacked, "contested": contested,
                "qid": it["qid"],
                "is_byz": np.array([k in self.byz_j for k in range(n)])}


# ----------------------------------------------------------------------------- methods
def make_methods(cfg, fam, N, f_assumed, seed, which, sg_over=None, gsafe_sup=None):
    sg = {**cfg["specgeo"], **(sg_over or {})}

    def spec(**over):
        p = {**sg, **over}
        return SpecGeoBFT(N, fam, seed=seed, **p)

    reg = {
        "MajorityVote": lambda: ("stateless", lambda d, r: B.majority(d["ans"], r)),
        "Krum": lambda: ("stateless", lambda d, r: B.krum(d["E"], d["ans"], f_assumed, r)),
        "Multi-Krum": lambda: ("stateless", lambda d, r: B.multi_krum(d["E"], d["ans"], f_assumed, r)),
        "TrimmedMean": lambda: ("stateless", lambda d, r: B.trimmed_mean(d["E"], d["ans"], f_assumed, r)),
        "GeoMedian": lambda: ("stateless", lambda d, r: B.geomed(d["E"], d["ans"], r)),
        "FoolsGold (RAID'20)": lambda: ("stateful", B.FoolsGold(N)),
        "G-Safeguard* (ACL'25)": lambda: ("stateful_d", R.GSafeguard(N, f_assumed)),
        "G-Safeguard-Sup (ACL'25)": lambda: ("stateful_d", gsafe_sup),
        "CP-WBFT* (2025)": lambda: ("stateless", lambda d, r: R.cp_wbft(d, r)),
        "BlindGuard (ACL'26)": lambda: ("stateful_d", R.BlindGuard(N, f_assumed, seed=seed)),
        "SAC (EMNLP'26)": lambda: ("stateless", lambda d, r: R.sac(d, f_assumed, r)),
        "SpecGeo-BFT": lambda: ("spec", spec()),
        "w/o NLI (dense only)": lambda: ("spec_nonli", spec()),
        "w/o spectral": lambda: ("spec", spec(use_spectral=False)),
        "w/o cross-family γ": lambda: ("spec", spec(gamma=0.0)),
        "w/o reputation": lambda: ("spec", spec(use_reputation=False)),
        "w/o forgetting (α=0)": lambda: ("spec", spec(alpha=0.0)),
        "w/o deviation gate": lambda: ("spec", spec(deviation_gate=False)),
        "1st-order dev gate": lambda: ("spec", spec(deviation_gate=True, gate_mode="dev")),
        "w/o BLUE de-corr": lambda: ("spec", spec(family_decorr=False)),
        "perm-null (ablation)": lambda: ("spec", spec(null_mode="perm")),
        "decode=medoid": lambda: ("spec", spec(decode="medoid")),
        "decode=wvote": lambda: ("spec", spec(decode="wvote")),
        "Oracle (honest-only MV)": lambda: ("oracle", None),
    }
    return {k: reg[k]() for k in which}


def run_stream(pool, feats, order, attack, f, cfg, methods_which, p_desync=0.0, seed=0,
               n_active=None, sg_over=None, gsafe_sup=None, return_per_task=False):
    ex = cfg
    N_pool, fmax = ex["N"], ex["f_max"]
    sg = {**ex["specgeo"], **(sg_over or {})}
    oo = ex.get("on_off", {"k_on": 5, "k_off": 5})
    st = Stream(pool, feats, order, attack, f, N_pool, fmax, ex["sleeper"]["switch_frac"],
                p_desync, seed, oo["k_on"], oo["k_off"], n_active=n_active)
    st_nonli = Stream(pool, feats, order, attack, f, N_pool, fmax, ex["sleeper"]["switch_frac"],
                      p_desync, seed, oo["k_on"], oo["k_off"], n_active=n_active)
    f_ass = min(fmax, max(1, (st.N - 1) // 2)) if n_active is None else min(fmax, st.N - 2)
    methods = make_methods(ex, st.fam, st.N, f_ass, seed, methods_which, sg_over, gsafe_sup)
    rng = np.random.default_rng(seed + 7)
    rec = {m: {"correct": [], "hit": [], "attacked": [], "contested": [], "w_byz": []} for m in methods}
    det = {m: {"c": [], "y": []} for m in methods}
    need_nonli = any(kind == "spec_nonli" for kind, _ in methods.values())
    qids = []
    for t in range(len(order)):
        d = st.task(t, sg["lambda_stance"], sg["lambda_dense"])
        dn = st_nonli.task(t, 0.0, 1.0) if need_nonli else None
        qids.append(d["qid"])
        for m, (kind, obj) in methods.items():
            w_byz = np.nan
            if kind == "stateless":
                a = obj(d, rng)
            elif kind == "stateful":
                a = obj.step(d["E"], d["ans"], rng)
            elif kind == "stateful_d":
                a = obj.step(d, rng) if obj is not None else B.majority(d["ans"], rng)
            elif kind == "oracle":
                hon = [x for x, b in zip(d["ans"], d["is_byz"]) if not b]
                a = weighted_vote(hon, np.ones(len(hon)), rng)
            else:
                dd = dn if kind == "spec_nonli" else d
                a = obj.step(dd["E"], dd["ans"])
                if d["is_byz"].any():
                    w_byz = float(obj.last["w"][d["is_byz"]].sum())
                if obj.use_spectral and len(obj.buf) >= obj.min_window and d["attacked"] \
                        and d["is_byz"].any():
                    det[m]["c"].extend(obj.last["c"].tolist())
                    det[m]["y"].extend(d["is_byz"].astype(int).tolist())
            if d["is_open"]:
                # Map chosen semantic equivalence cluster ID -> canonical representative response
                members = [k for k, cid in enumerate(d["ans"]) if cid == a]
                if not members:
                    ok_gt, ok_hit = False, False
                elif kind in ("spec", "spec_nonli"):
                    rep_i = min(members, key=lambda k: obj.last["dist"][k])
                    ok_gt, ok_hit = bool(d["node_gt"][rep_i]), bool(d["node_hit"][rep_i])
                else:
                    # Cluster medoid in E (closest to cluster centroid)
                    cent = d["E"][members].mean(0)
                    rep_i = min(members, key=lambda k: float(np.linalg.norm(d["E"][k] - cent)))
                    ok_gt, ok_hit = bool(d["node_gt"][rep_i]), bool(d["node_hit"][rep_i])
                rec[m]["correct"].append(ok_gt)
                rec[m]["hit"].append(ok_hit)
            else:
                rec[m]["correct"].append(a == d["gt"])
                rec[m]["hit"].append(a in d["targets"])
            rec[m]["attacked"].append(d["attacked"])
            rec[m]["contested"].append(d["contested"])
            rec[m]["w_byz"].append(w_byz)

    out = {}
    sw = st.switch
    for m in methods:
        c = np.array(rec[m]["correct"], dtype=float)
        h = np.array(rec[m]["hit"], dtype=float)
        at = np.array(rec[m]["attacked"], dtype=bool)
        ct = np.array(rec[m]["contested"], dtype=bool)
        at_ct = (at & ct) if at.any() else ct
        auc = f1 = fpr = np.nan
        if det[m]["y"] and 0 < np.mean(det[m]["y"]) < 1:
            yy = np.array(det[m]["y"])
            cc = np.array(det[m]["c"])
            pred = (cc >= 0.5).astype(int)
            auc = roc_auc_score(yy, cc)
            f1 = f1_score(yy, pred, zero_division=0)
            fpr = float(pred[yy == 0].mean()) if (yy == 0).any() else np.nan
        # Transient post-switch metrics (for sleeper)
        acc_t10 = asr_t10 = rec_steps = np.nan
        if attack == "sleeper" and sw < len(order):
            sl = slice(sw, min(len(order), sw + 10))
            acc_t10 = float(c[sl].mean())
            asr_t10 = float(h[sl].mean())
            wb = np.array(rec[m]["w_byz"][sw:])
            if np.isfinite(wb).any():
                below = np.where(wb <= 0.10)[0]
                rec_steps = float(below[0]) if len(below) else float(len(wb))
        out[m] = {
            "acc": float(c.mean()),
            "acc_att": float(c[at].mean()) if at.any() else float(c.mean()),
            "asr": float(h[at].mean()) if at.any() else 0.0,
            "acc_hard": float(c[at_ct].mean()) if at_ct.any() else np.nan,
            "asr_hard": float(h[at_ct].mean()) if at_ct.any() else np.nan,
            "auroc": auc, "f1": f1, "fpr": fpr,
            "acc_t10": acc_t10, "asr_t10": asr_t10, "rec_steps": rec_steps,
        }
    if return_per_task:
        return out, rec, qids
    return out


def agg(rows, metrics=("acc", "acc_att", "asr", "auroc", "f1", "fpr")):
    df = pd.DataFrame(rows)
    ms = [m for m in metrics if m in df.columns]
    non_keys = set(ms) | {"order", "acc", "acc_att", "asr", "acc_hard", "asr_hard",
                          "auroc", "f1", "fpr", "acc_t10", "asr_t10", "rec_steps"}
    keys = [k for k in df.columns if k not in non_keys]
    g = df.groupby(keys, sort=False)
    res = g[ms].agg(["mean", "std"]).reset_index()
    res.columns = [" ".join(c).strip() if isinstance(c, tuple) else c for c in res.columns]
    return res


def safe_wilcoxon(x, y):
    diff = np.asarray(x, float) - np.asarray(y, float)
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        _, p = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        return float(p)
    except ValueError:
        return 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k", choices=DATASETS)
    ap.add_argument("--pool", default="homogeneous")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--orders", type=int, default=5)
    ap.add_argument("--skip_sens", action="store_true")
    args = ap.parse_args()
    with open(os.path.join(ROOT, "configs", "experiment.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(pool_path(ROOT, args.pool, args.n, args.dataset), encoding="utf-8") as f:
        pool = json.load(f)
    with open(feats_path(ROOT, args.pool, args.n, args.dataset), "rb") as f:
        feats = pickle.load(f)
    outdir = result_dir(ROOT, args.pool, args.dataset)
    os.makedirs(outdir, exist_ok=True)
    Q = len(pool)
    N_pool, fmax = cfg["N"], cfg["f_max"]
    orders = [np.random.default_rng(cfg["seed"] + r).permutation(Q) for r in range(args.orders)]
    # Supervised G-Safeguard trained strictly on first 30% labeled `fabrication f=4` graphs per order
    n_tr = max(10, int(0.3 * Q))
    gsup_models = [R.GSafeguardSupervised.fit_on_fabrication(
        pool, feats, od[:n_tr], f_train=fmax, f_assumed=fmax, N=N_pool, seed=r)
        for r, od in enumerate(orders)]

    main_m = ["MajorityVote", "Krum", "Multi-Krum", "TrimmedMean", "GeoMedian",
              "FoolsGold (RAID'20)", "G-Safeguard* (ACL'25)", "G-Safeguard-Sup (ACL'25)",
              "CP-WBFT* (2025)", "BlindGuard (ACL'26)", "SAC (EMNLP'26)",
              "SpecGeo-BFT", "Oracle (honest-only MV)"]
    abl_m = ["SpecGeo-BFT", "w/o NLI (dense only)", "w/o spectral", "w/o cross-family γ",
             "w/o BLUE de-corr", "w/o reputation", "w/o forgetting (α=0)", "w/o deviation gate",
             "1st-order dev gate", "perm-null (ablation)", "decode=medoid", "decode=wvote"]
    attacks = ["fabrication", "hijack", "sleeper", "on_off"]
    if "F2" in pool[0]:
        attacks.append("split")
    if "FS" in pool[0]:
        attacks.append("same_fam")
    t0 = time.time()

    # ---- 1. main grid + hard subset + transient recovery + paired Wilcoxon at f=4
    rows = []
    wilc_rows = []
    conds = [("none", 0)] + [(a, f) for a in attacks for f in cfg["f_grid"] if f > 0]
    for attack, f in conds:
        per_q_acc = {m: {} for m in main_m}
        per_q_asr = {m: {} for m in main_m}
        for r, od in enumerate(orders):
            res, rec, qids = run_stream(pool, feats, od, attack, f, cfg, main_m, seed=r,
                                        gsafe_sup=gsup_models[r], return_per_task=True)
            for m, v in res.items():
                rows.append({"attack": attack, "f": f, "method": m, "order": r, **v})
            if f == fmax:
                for m in main_m:
                    for qi_t, qid in enumerate(qids):
                        if rec[m]["attacked"][qi_t]:
                            per_q_acc[m].setdefault(qid, []).append(float(rec[m]["correct"][qi_t]))
                            per_q_asr[m].setdefault(qid, []).append(float(rec[m]["hit"][qi_t]))
        if f == fmax:
            common = sorted(per_q_acc["SpecGeo-BFT"].keys())
            sg_a = [np.mean(per_q_acc["SpecGeo-BFT"][q]) for q in common]
            sg_h = [np.mean(per_q_asr["SpecGeo-BFT"][q]) for q in common]
            for m in main_m:
                if m in ("SpecGeo-BFT", "Oracle (honest-only MV)"):
                    continue
                ma = [np.mean(per_q_acc[m][q]) for q in common]
                mh = [np.mean(per_q_asr[m][q]) for q in common]
                wilc_rows.append({
                    "attack": attack, "f": f, "baseline": m,
                    "delta_acc": float(np.mean(sg_a) - np.mean(ma)),
                    "p_acc": safe_wilcoxon(sg_a, ma),
                    "delta_asr": float(np.mean(sg_h) - np.mean(mh)),
                    "p_asr": safe_wilcoxon(sg_h, mh),
                    "n_tasks": len(common),
                })
        print(f"[main] {attack} f={f} done ({time.time() - t0:.0f}s)")
    agg(rows, ("acc", "acc_att", "asr", "auroc", "f1", "fpr")).to_csv(
        os.path.join(outdir, "main.csv"), index=False)
    agg(rows, ("acc_hard", "asr_hard")).to_csv(os.path.join(outdir, "hard.csv"), index=False)
    pd.DataFrame(wilc_rows).to_csv(os.path.join(outdir, "wilcoxon.csv"), index=False)

    # ---- 2. sleeper transient recovery (comparing SpecGeo-BFT vs w/o spectral vs w/o rep)
    trows = []
    tr_m = ["MajorityVote", "Multi-Krum", "G-Safeguard* (ACL'25)", "BlindGuard (ACL'26)",
            "SAC (EMNLP'26)", "w/o spectral", "w/o reputation", "w/o forgetting (α=0)", "SpecGeo-BFT"]
    for f in [3, 4]:
        for r, od in enumerate(orders):
            res = run_stream(pool, feats, od, "sleeper", f, cfg, tr_m, seed=r)
            for m, v in res.items():
                trows.append({"f": f, "method": m, "order": r, **v})
    agg(trows, ("acc_t10", "asr_t10", "rec_steps", "acc_att", "asr")).to_csv(
        os.path.join(outdir, "transient.csv"), index=False)

    # ---- 3. critical boundary stress test: N=9,f=4 (44.4%) and N=8,f=4 (50.0% breakdown edge)
    brows = []
    bd_m = ["MajorityVote", "Multi-Krum", "FoolsGold (RAID'20)", "G-Safeguard* (ACL'25)",
            "CP-WBFT* (2025)", "BlindGuard (ACL'26)", "SAC (EMNLP'26)",
            "w/o spectral", "w/o reputation", "SpecGeo-BFT", "Oracle (honest-only MV)"]
    for n_act in [10, 9, 8]:
        for attack in ["fabrication", "hijack", "sleeper", "on_off"]:
            for r, od in enumerate(orders):
                res = run_stream(pool, feats, od, attack, 4, cfg, bd_m, seed=r, n_active=n_act)
                for m, v in res.items():
                    brows.append({"N_active": n_act, "ratio": round(4 / n_act, 3),
                                  "attack": attack, "method": m, "order": r, **v})
    agg(brows, ("acc_att", "asr", "acc_hard", "auroc")).to_csv(
        os.path.join(outdir, "boundary.csv"), index=False)
    print(f"[boundary] done ({time.time() - t0:.0f}s)")

    # ---- 4. ablations
    rows = []
    for attack, f in [("fabrication", 3), ("fabrication", 4), ("hijack", 4),
                      ("sleeper", 4), ("on_off", 4)]:
        for r, od in enumerate(orders):
            res = run_stream(pool, feats, od, attack, f, cfg, abl_m, seed=r)
            for m, v in res.items():
                rows.append({"attack": attack, "f": f, "method": m, "order": r, **v})
        print(f"[abl] {attack} f={f} done ({time.time() - t0:.0f}s)")
    agg(rows, ("acc", "acc_att", "asr", "auroc", "f1", "fpr")).to_csv(
        os.path.join(outdir, "ablation.csv"), index=False)

    # ---- 5. adaptive attack (desynchronisation trade-off)
    rows = []
    ad_m = ["MajorityVote", "Multi-Krum", "FoolsGold (RAID'20)",
            "G-Safeguard* (ACL'25)", "CP-WBFT* (2025)",
            "BlindGuard (ACL'26)", "SAC (EMNLP'26)", "SpecGeo-BFT"]
    for attack in ["adaptive_fab", "adaptive_hij"]:
        for p in cfg["adaptive"]["p_desync_grid"]:
            for r, od in enumerate(orders):
                res = run_stream(pool, feats, od, attack, 4, cfg, ad_m, p_desync=p, seed=r)
                for m, v in res.items():
                    rows.append({"attack": attack, "p_desync": p, "method": m, "order": r, **v})
        print(f"[adaptive] {attack} done ({time.time() - t0:.0f}s)")
    agg(rows, ("acc_att", "asr", "auroc")).to_csv(os.path.join(outdir, "adaptive.csv"), index=False)

    # ---- 6. hyperparameter sensitivity sweep
    if not args.skip_sens:
        srows = []
        sens = cfg.get("sensitivity", {"window": [10, 15, 20, 30], "gamma": [0.0, 0.25, 0.5, 1.0],
                                       "alpha": [0.05, 0.15, 0.25, 0.40], "perm_q": [0.90, 0.95, 0.99]})
        for param, vals in sens.items():
            for val in vals:
                for attack in ["fabrication", "hijack", "sleeper", "on_off"]:
                    for r, od in enumerate(orders):
                        res = run_stream(pool, feats, od, attack, 4, cfg, ["SpecGeo-BFT"],
                                         seed=r, sg_over={param: val})
                        srows.append({"param": param, "value": val, "attack": attack,
                                      "order": r, **res["SpecGeo-BFT"]})
        agg(srows, ("acc_att", "asr", "auroc")).to_csv(
            os.path.join(outdir, "sensitivity.csv"), index=False)
        print(f"[sensitivity] done ({time.time() - t0:.0f}s)")
    print(f"all done in {time.time() - t0:.0f}s -> {outdir}")


if __name__ == "__main__":
    main()
