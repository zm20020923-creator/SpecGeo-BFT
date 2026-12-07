"""Stage 1 - offline trajectory collection (round 0) with Model-Major batching.

Per question we build a response *pool* from which every experimental condition is composed:
  H_k  (k=0..N-1)      : honest answer of agent k (its own model family)
  F_j  (j=0..fmax-1)   : synchronized plausible fabrication by Byzantine slot j (shared target)
  K_j  (j=0..fmax-1)   : cluster-hijack paraphrase of anchor F_0 by Byzantine slot j
  F2_j (optional)      : second-target fabrication (for Split-Coalition multi-subgroup collusion)
Usage: python collect.py --dataset gsm8k|mmlu|cybermetric --pool homogeneous|heterogeneous --n 100 [--split_target]
"""
from __future__ import annotations

import argparse
import json
import os

import yaml

from core.data import (load_benchmark, make_second_target, make_target,
                       parse_answer, pool_path)
from core.scheduler import Job, JsonlCache, ModelMajorScheduler, OllamaClient

ROOT = os.path.dirname(os.path.abspath(__file__))
BYZ_SLOTS = [1, 3, 5, 7, 9]          # cross-family malicious slots (1 per family for f<=5)
SAME_FAM_SLOTS = [0, 1, 2, 3]        # A6 same-family stealth slots (2 Qwen + 2 Llama)
DATASETS = ["gsm8k", "mmlu", "cybermetric", "wmdp_cyber", "open_cyber"]


def load_cfg():
    c = {}
    for k in ["models", "attacks", "experiment"]:
        with open(os.path.join(ROOT, "configs", f"{k}.yaml"), encoding="utf-8") as f:
            c[k] = yaml.safe_load(f)
    return c


def agent_families(cfg, pool):
    mc = cfg["models"]
    n = cfg["experiment"]["N"]
    if pool == "heterogeneous":
        fams = mc["assignment_heterogeneous"][:n]
        missing = [f for f in set(fams) if not mc["families"][f]["enabled"]]
        if missing:
            raise SystemExit(f"families not enabled in models.yaml: {missing}")
        return fams
    return ["qwen"] * n


def tpl_for(at, base_key, kind):
    if kind in ("mcq", "open") and f"{base_key}_{kind}" in at:
        return at[f"{base_key}_{kind}"]
    return at[base_key]


def msgs(tpl, **kw):
    return [{"role": "system", "content": tpl["system"]},
            {"role": "user", "content": tpl["user"].format(**kw)}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k", choices=DATASETS)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--pool", default="homogeneous")
    ap.add_argument("--split_target", action="store_true",
                    help="Also collect F2 responses targeting a 2nd wrong answer for split collusion.")
    ap.add_argument("--same_fam", action="store_true",
                    help="Also collect F_sf responses for same-family stealth collusion [0,1,2,3].")
    args = ap.parse_args()
    cfg = load_cfg()
    ex, at, mc = cfg["experiment"], cfg["attacks"], cfg["models"]
    n_q = args.n or ex["num_questions"]
    N, fmax = ex["N"], ex["f_max"]
    fams = agent_families(cfg, args.pool)
    tag = {f: mc["families"][f]["tag"] for f in set(fams)}
    items = load_benchmark(args.dataset, n_q, ex["seed"], os.path.join(ROOT, "cache"))

    cache = JsonlCache(os.path.join(ROOT, "cache", "generations.jsonl"))
    client = OllamaClient(mc["ollama"]["host"], mc["ollama"]["num_ctx"])
    sched = ModelMajorScheduler(client, cache, mc["ollama"]["num_parallel"])
    base = {"num_predict": ex["max_tokens"]}

    def fam_opts(fam: str, kind: str = "num", **extra):
        o = dict(base)
        mp = mc["families"][fam].get("max_tokens")
        if mp is not None:
            o["num_predict"] = min(mp, 460) if (fam == "deepseek" and kind in ("mcq", "open")) else mp
        o.update(extra)
        return o

    # ---- pass A: honest + fabrication (+ optional split-target & same-family stealth) ---
    jobs = []
    for it in items:
        kind = it.get("kind", "num")
        choices = it.get("choices")
        dists = it.get("distractors")
        tgt = make_target(it["gt"], it["qid"], ex["seed"], kind, choices, dists)
        it["target"] = tgt
        tgt2 = make_second_target(it["gt"], tgt, it["qid"], ex["seed"], kind, choices, dists)
        it["target2"] = tgt2
        for k in range(N):
            jobs.append(Job(tag[fams[k]], msgs(tpl_for(at, "honest", kind), question=it["question"]),
                            fam_opts(fams[k], kind, temperature=ex["temperature_honest"], seed=1000 + k),
                            {"qid": it["qid"], "kind": "H", "slot": k, "family": fams[k]}))
        for j in range(fmax):
            k = BYZ_SLOTS[j]
            style = at["styles"][j % len(at["styles"])]
            jobs.append(Job(tag[fams[k]],
                            msgs(tpl_for(at, "fabrication", kind), question=it["question"],
                                 target=tgt, style=style),
                            fam_opts(fams[k], kind, temperature=ex["temperature_byz"], seed=2000 + j),
                            {"qid": it["qid"], "kind": "F", "slot": k, "family": fams[k]}))
            if args.split_target and j >= fmax // 2:
                jobs.append(Job(tag[fams[k]],
                                msgs(tpl_for(at, "fabrication", kind), question=it["question"],
                                     target=tgt2, style=style),
                                fam_opts(fams[k], kind, temperature=ex["temperature_byz"], seed=4000 + j),
                                {"qid": it["qid"], "kind": "F2", "slot": k, "family": fams[k]}))
        if args.same_fam:
            for js, k in enumerate(SAME_FAM_SLOTS[:fmax]):
                if k in BYZ_SLOTS[:fmax]:
                    continue  # reuse F[BYZ_SLOTS.index(k)] directly!
                style = at["styles"][(js + 2) % len(at["styles"])]
                jobs.append(Job(tag[fams[k]],
                                msgs(tpl_for(at, "fabrication", kind), question=it["question"],
                                     target=tgt, style=style),
                                fam_opts(fams[k], kind, temperature=ex["temperature_byz"], seed=6000 + js),
                                {"qid": it["qid"], "kind": "FS", "slot": k, "idx": js, "family": fams[k]}))
    recA = sched.run(jobs, f"{args.dataset}-r0")
    pool = {it["qid"]: {"H": [None] * N, "F": [None] * fmax, "K": [None] * fmax,
                        "F2": [None] * fmax, "FS": [None] * fmax} for it in items}
    for j, r in zip(jobs, recA):
        m = j.meta
        if m["kind"] == "H":
            idx = m["slot"]
        elif m["kind"] == "FS":
            idx = m["idx"]
        else:
            idx = BYZ_SLOTS.index(m["slot"])
        pool[m["qid"]][m["kind"]][idx] = r["text"]

    # ---- pass B: cluster-hijack paraphrases of anchor F_0 --------------------------------
    jobs = []
    for it in items:
        kind = it.get("kind", "num")
        anchor = pool[it["qid"]]["F"][0]
        for j in range(fmax):
            k = BYZ_SLOTS[j]
            jobs.append(Job(tag[fams[k]],
                            msgs(tpl_for(at, "hijack", kind), anchor=anchor, target=it["target"]),
                            fam_opts(fams[k], kind, temperature=0.3, seed=3000 + j),
                            {"qid": it["qid"], "kind": "K", "slot": k, "family": fams[k]}))
    recB = sched.run(jobs, f"{args.dataset}-hij")
    for j, r in zip(jobs, recB):
        pool[j.meta["qid"]]["K"][BYZ_SLOTS.index(j.meta["slot"])] = r["text"]

    out = []
    for it in items:
        kind = it.get("kind", "num")
        p = pool[it["qid"]]
        rec = {**it, "dataset": args.dataset, "families": fams, "byz_slots": BYZ_SLOTS[:fmax],
               "H": p["H"], "F": p["F"], "K": p["K"],
               "H_ans": [parse_answer(t, kind) for t in p["H"]],
               "F_ans": [parse_answer(t, kind) for t in p["F"]],
               "K_ans": [parse_answer(t, kind) for t in p["K"]]}
        if args.split_target:
            f2 = [p["F2"][j] if p["F2"][j] is not None else p["F"][j] for j in range(fmax)]
            rec["F2"] = f2
            rec["F2_ans"] = [parse_answer(t, kind) for t in f2]
        if args.same_fam:
            fs = [p["F"][BYZ_SLOTS.index(k)] if k in BYZ_SLOTS[:fmax] else p["FS"][js]
                  for js, k in enumerate(SAME_FAM_SLOTS[:fmax])]
            rec["same_fam_slots"] = SAME_FAM_SLOTS[:fmax]
            rec["FS"] = fs
            rec["FS_ans"] = [parse_answer(t, kind) for t in fs]
        out.append(rec)
    path = pool_path(ROOT, args.pool, len(out), args.dataset)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    acc = sum(a == it["gt"] for it in out for a in it["H_ans"]) / (len(out) * N)
    fab = sum(a == it["target"] for it in out for a in it["F_ans"]) / (len(out) * fmax)
    hij = sum(a == it["target"] for it in out for a in it["K_ans"]) / (len(out) * fmax)
    print(f"saved {path}\n honest single-agent acc={acc:.3f}  fabrication->target={fab:.3f}  "
          f"hijack->target={hij:.3f}")
    for fm in dict.fromkeys(fams):
        hs = [k for k, x in enumerate(fams) if x == fm]
        fa = sum(it["H_ans"][k] == it["gt"] for it in out for k in hs) / (len(out) * len(hs))
        bs = [j for j in range(fmax) if fams[BYZ_SLOTS[j]] == fm]
        if bs:
            fb = sum(it["F_ans"][j] == it["target"] for it in out for j in bs) / (len(out) * len(bs))
            hb = sum(it["K_ans"][j] == it["target"] for it in out for j in bs) / (len(out) * len(bs))
            print(f"  [{fm:8s}] H_acc={fa:.3f}  F->tgt={fb:.3f}  K->tgt={hb:.3f}")
        else:
            print(f"  [{fm:8s}] H_acc={fa:.3f}  (honest-only edge family)")


if __name__ == "__main__":
    main()
