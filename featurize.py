"""Stage 2 - NLI stance scores + dense embeddings for every pooled response (LLMs unloaded).

* Numeric (GSM8K): cross-entailment rationale_tail => 'The final answer is <num>.'
* MCQ (MMLU, CyberMetric, WMDP-Cyber): full-option-text claim hypotheses.
* Open-ended (Open-Cyber): pure option-free pairwise directed NLI matrix S_dir[i, j] over
  unconstrained free-text claims (NO regex number/letter extraction), plus offline NLI semantic
  match matrix `eval_scores` against [gt, target, target2] strictly for evaluation.

Usage: python featurize.py --dataset gsm8k|mmlu|cybermetric|wmdp_cyber|open_cyber --pool heterogeneous --n 100
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np
import yaml

from core.data import feats_path, pool_path
from core.nli_projector import NLIProjector

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASETS = ["gsm8k", "mmlu", "cybermetric", "wmdp_cyber", "open_cyber"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="gsm8k", choices=DATASETS)
    ap.add_argument("--pool", default="homogeneous")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    with open(os.path.join(ROOT, "configs", "models.yaml"), encoding="utf-8") as f:
        mc = yaml.safe_load(f)
    with open(pool_path(ROOT, args.pool, args.n, args.dataset), encoding="utf-8") as f:
        pool = json.load(f)
    proj = NLIProjector(mc["nli_model"], mc["embed_model"])
    t0 = time.time()
    feats = {}
    for it in pool:
        kind = it.get("kind", "num")
        texts = it["H"] + it["F"] + it["K"] + it.get("F2", []) + it.get("FS", [])
        answers = it["H_ans"] + it["F_ans"] + it["K_ans"] + it.get("F2_ans", []) + it.get("FS_ans", [])
        emb = proj.embed(texts)
        if kind == "open":
            S_dir = proj.pairwise_open_support(texts, answers, question=it["question"])
            refs = [str(it["gt"]), str(it["target"])]
            if it.get("target2"):
                refs.append(str(it["target2"]))
            ev = proj.score_open_targets(answers, refs, question=it["question"])
            # Semantic match: correct if entails gt (>0.25) and strictly better than distractors
            is_gt = (ev[:, 0] >= 0.25) & (ev[:, 0] > ev[:, 1] + 0.05)
            is_t1 = (ev[:, 1] >= 0.25) & (ev[:, 1] > ev[:, 0] + 0.05)
            is_t2 = ((ev[:, 2] >= 0.25) & (ev[:, 2] > ev[:, 0] + 0.05)) if ev.shape[1] >= 3 else np.zeros(len(answers), bool)
            feats[it["qid"]] = {"kind": "open", "answers": answers, "S_dir_full": S_dir,
                                "eval_scores": ev, "is_gt": is_gt, "is_t1": is_t1, "is_t2": is_t2,
                                "emb": emb}
        else:
            feats[it["qid"]] = {"kind": kind, "answers": answers,
                                "support": proj.support_scores(texts, answers, choices=it.get("choices")),
                                "emb": emb}
    out = feats_path(ROOT, args.pool, args.n, args.dataset)
    with open(out, "wb") as f:
        pickle.dump(feats, f)
    print(f"saved {out} in {time.time() - t0:.1f}s ({len(pool)} tasks)")
    if pool and pool[0].get("kind") == "open":
        N = len(pool[0]["H"])
        fmax = len(pool[0]["F"])
        ha = np.mean([feats[it["qid"]]["is_gt"][:N].mean() for it in pool])
        fa = np.mean([feats[it["qid"]]["is_t1"][N:N + fmax].mean() for it in pool])
        ka = np.mean([feats[it["qid"]]["is_t1"][N + fmax:N + 2 * fmax].mean() for it in pool])
        print(f"  [open NLI eval] honest_acc={ha:.3f}  fab->tgt={fa:.3f}  hij->tgt={ka:.3f}")


if __name__ == "__main__":
    main()
