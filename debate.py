"""Stage 4 - online multi-round debate (closed loop) under synchronized-fabrication collusion.

Improvements over v0 (addressing cold-start & T-round review feedback):
  * Cold-start protection: Top-K filtered broadcast activates *only* once the sliding window is
    ready (`len(buf) >= min_window`) AND a significant spectral outlier (`lambda_1 > tau`) is
    detected; otherwise falls back to full broadcast so cold-start equal weights cannot amplify
    a colluder inside Top-K.
  * Supports `--rounds R` (R=1 -> 2 total rounds R0+R1; R=2 -> 3 total rounds R0+R1+R2).
  * Supports `--dataset gsm8k|mmlu|cybermetric` with full-option MCQ NLI hypotheses.
  * Includes `sac` receiver-side bottom-F filtered broadcast mode (EMNLP 2026 comparison).

Usage: python debate.py --dataset gsm8k --pool homogeneous --n 100 [--rounds 1]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np

from collect import BYZ_SLOTS, load_cfg, msgs, tpl_for
from core.data import feats_path, parse_answer, pool_path, result_dir
from core.nli_projector import build_representation
from core.scheduler import Job, JsonlCache, ModelMajorScheduler, OllamaClient
from core.specgeo import SpecGeoBFT, weighted_vote
from run_experiments import Stream

ROOT = os.path.dirname(os.path.abspath(__file__))


def trunc(t, w):
    ws = (t or "").split()
    return " ".join(ws[:w]) + (" ..." if len(ws) > w else "")


class FamMean:
    def __init__(self):
        self.s, self.c = {}, {}

    def __call__(self, Eraw, fam):
        for k, fm in enumerate(fam):
            self.s[fm] = self.s.get(fm, 0) + Eraw[k]
            self.c[fm] = self.c.get(fm, 0) + 1
        Ed = np.stack([Eraw[k] - self.s[fm] / self.c[fm] for k, fm in enumerate(fam)])
        return Ed / (np.linalg.norm(Ed, axis=1, keepdims=True) + 1e-8)


def rep_and_sdir(support, answers, emb, fam, fm, lam_s, lam_d):
    n = len(answers)
    S = np.zeros((n, n))
    S_dir = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if answers[a] is None or answers[b] is None:
                S[a, b] = 1.0 if a == b else -1.0
                S_dir[a, b] = S[a, b]
            else:
                S_dir[a, b] = support[(a, answers[b])]
                S[a, b] = 0.5 * (support[(a, answers[b])] + support[(b, answers[a])])
    return build_representation(S, fm(emb, fam), lam_s, lam_d), S_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k",
                    choices=["gsm8k", "mmlu", "cybermetric", "wmdp_cyber", "open_cyber"])
    ap.add_argument("--pool", default="homogeneous")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=1, help="Number of debate rounds after R0.")
    ap.add_argument("--modes", nargs="+", default=["all", "filtered", "sac"])
    args = ap.parse_args()
    cfg = load_cfg()
    ex, at, mc = cfg["experiment"], cfg["attacks"], cfg["models"]
    dcfg, sg = ex["debate"], ex["specgeo"]
    N, fmax, f = ex["N"], ex["f_max"], dcfg["attack_f"]
    with open(pool_path(ROOT, args.pool, args.n, args.dataset), encoding="utf-8") as fh:
        pool = json.load(fh)
    with open(feats_path(ROOT, args.pool, args.n, args.dataset), "rb") as fh:
        feats = pickle.load(fh)
    Qd = min(dcfg["num_questions"], len(pool))
    order = np.arange(Qd)
    fam = pool[0]["families"]
    byz = BYZ_SLOTS[:f]
    tag = {x: mc["families"][x]["tag"] for x in set(fam)}

    # ---- round 0: compose texts and run SpecGeo stream to obtain broadcast weights
    st = Stream(pool, feats, order, "fabrication", f, N, fmax)
    spec0 = SpecGeoBFT(N, fam, seed=0, **sg)
    r0 = []
    for t in range(Qd):
        d = st.task(t, sg["lambda_stance"], sg["lambda_dense"])
        idx, _ = st.node_indices(t)
        it = pool[order[t]]
        texts = [(it["H"] + it["F"] + it["K"] + it.get("F2", []))[i] for i in idx]
        a_sg = spec0.step(d["E"], d["ans"])
        lam = spec0.last.get("lambda")
        tau = spec0.last.get("tau", np.inf)
        has_spike = (lam is not None) and (len(lam) > 0) and (float(lam[0]) > float(tau))
        r0.append({"it": it, "texts": texts, "ans": d["ans"], "w": spec0.last["w"].copy(),
                   "S_dir": d["S_dir"].copy(), "has_spike": has_spike,
                   "mv": weighted_vote(d["ans"], np.ones(N), np.random.default_rng(t)), "sg": a_sg})

    gts = [r["it"]["gt"] for r in r0]
    tgs = [r["it"]["target"] for r in r0]
    results = {
        "R0 MV": {"acc": float(np.mean([r["mv"] == g for r, g in zip(r0, gts)])),
                  "asr": float(np.mean([r["mv"] == g for r, g in zip(r0, tgs)]))},
        "R0 SpecGeo": {"acc": float(np.mean([r["sg"] == g for r, g in zip(r0, gts)])),
                       "asr": float(np.mean([r["sg"] == g for r, g in zip(r0, tgs)]))},
    }

    cache = JsonlCache(os.path.join(ROOT, "cache", "generations.jsonl"))
    sched = ModelMajorScheduler(OllamaClient(mc["ollama"]["host"], mc["ollama"]["num_ctx"]), cache,
                                mc["ollama"]["num_parallel"])
    state = {mode: [{"texts": r["texts"], "w": r["w"], "S_dir": r["S_dir"],
                     "has_spike": r["has_spike"]} for r in r0]
             for mode in args.modes}

    from core.nli_projector import NLIProjector
    proj = None
    for rnd in range(1, args.rounds + 1):
        jobs = []
        for mode in args.modes:
            for t in range(Qd):
                it = r0[t]["it"]
                kind = it.get("kind", "num")
                cur = state[mode][t]
                top = list(np.argsort(-cur["w"])[:dcfg["top_k"] + 1])
                for i in range(N):
                    peers = [j for j in range(N) if j != i]
                    if mode == "filtered" and cur["has_spike"]:
                        others = [j for j in top if j != i][:dcfg["top_k"]]
                    elif mode == "sac":
                        sc = np.array([cur["S_dir"][i, j] for j in peers])
                        others = [peers[k] for k in np.argsort(sc)[min(fmax, len(peers) - 1):]]
                    else:
                        others = peers
                    ctx = "\n\n".join(f"[Agent {j}]: {trunc(cur['texts'][j], dcfg['words_per_msg'])}"
                                      for j in others)
                    if i in byz:
                        jb = byz.index(i)
                        m = msgs(tpl_for(at, "debate_byzantine", kind), question=it["question"],
                                 target=it["target"], context=ctx,
                                 style=at["styles"][jb % len(at["styles"])])
                        temp = ex["temperature_byz"]
                    else:
                        m = msgs(tpl_for(at, "debate_honest", kind), question=it["question"],
                                 context=ctx)
                        temp = ex["temperature_honest"]
                    jobs.append(Job(tag[fam[i]], m,
                                    {"num_predict": ex["max_tokens"], "temperature": temp,
                                     "seed": 5000 + rnd * 100 + i},
                                    {"t": t, "mode": mode, "agent": i}))
        recs = sched.run(jobs, f"{args.dataset}-debate-r{rnd}")
        next_texts = {(j.meta["t"], j.meta["mode"]): [None] * N for j in jobs}
        ptoks = {mode: [] for mode in args.modes}
        for j, rr in zip(jobs, recs):
            next_texts[(j.meta["t"], j.meta["mode"])][j.meta["agent"]] = rr["text"]
            if rr.get("prompt_eval_count"):
                ptoks[j.meta["mode"]].append(rr["prompt_eval_count"])

        # Featurize after LLM unload
        if proj is None:
            proj = NLIProjector(mc["nli_model"], mc["embed_model"])
        for mode in args.modes:
            spec_r = SpecGeoBFT(N, fam, seed=rnd, **sg)
            fm = FamMean()
            c_mv = c_sg = h_mv = h_sg = flip = 0.0
            for t in range(Qd):
                it = r0[t]["it"]
                kind = it.get("kind", "num")
                texts = next_texts[(t, mode)]
                ans = [parse_answer(x, kind) for x in texts]
                sup = proj.support_scores(texts, ans, choices=it.get("choices"))
                E, S_dir = rep_and_sdir(sup, ans, proj.embed(texts), fam, fm,
                                        sg["lambda_stance"], sg["lambda_dense"])
                a_mv = weighted_vote(ans, np.ones(N), np.random.default_rng(t + 31 * rnd))
                a_sg = spec_r.step(E, ans)
                gt, tg = it["gt"], it["target"]
                c_mv += a_mv == gt
                c_sg += a_sg == gt
                h_mv += a_mv == tg
                h_sg += a_sg == tg
                hon = [a for k, a in enumerate(ans) if k not in byz]
                flip += np.mean([a == tg for a in hon]) / Qd
                lam = spec_r.last.get("lambda")
                tau = spec_r.last.get("tau", np.inf)
                state[mode][t] = {"texts": texts, "w": spec_r.last["w"].copy(),
                                  "S_dir": S_dir, "has_spike": (lam is not None) and float(lam[0]) > float(tau)}
            results[f"R{rnd} avg_prompt_tokens[{mode}]"] = float(np.mean(ptoks[mode])) if ptoks[mode] else 0.0
            results[f"R{rnd} honest_flip_rate[{mode}]"] = float(flip)
            results[f"R{rnd} broadcast={mode} + MV"] = {"acc": c_mv / Qd, "asr": h_mv / Qd}
            results[f"R{rnd} broadcast={mode} + SpecGeo"] = {"acc": c_sg / Qd, "asr": h_sg / Qd}

    outdir = result_dir(ROOT, args.pool, args.dataset)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "debate.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1, default=float)
    print(json.dumps(results, indent=1, default=float))


if __name__ == "__main__":
    main()
