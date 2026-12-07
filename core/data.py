"""Dataset loading (GSM8K, MMLU-SecLogic, CyberMetric), answer parsing & attacker targets."""
from __future__ import annotations

import hashlib
import json
import os
import re

import numpy as np
import requests

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")
_LETTERS = ["A", "B", "C", "D"]


def _stable_rng(key: str, seed: int) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.md5(f"{key}|{seed}".encode()).hexdigest()[:8], 16))


def _to_num(s: str):
    s = s.replace(",", "").replace("$", "").strip()
    try:
        v = float(s)
    except ValueError:
        return None
    return int(round(v)) if abs(v - round(v)) < 1e-6 else round(v, 4)


def strip_think(text: str) -> str:
    """Strip completed <think>...</think> CoT blocks (e.g. DeepSeek-R1), keeping the final reply."""
    if not text:
        return ""
    if "</think>" in text:
        after = text.split("</think>")[-1].strip()
        if after:
            return after
    return text.replace("<think>", "").strip()


def parse_answer(text: str, kind: str = "num"):
    """Canonical answer extraction for 'num', 'mcq', and option-free 'open' free-text tasks."""
    if not text:
        return None
    t = strip_think(text).replace("**", "").replace("`", "")
    if kind == "open":
        m = list(re.finditer(r"final answer\s*[:：]\s*(.+)", t, re.I))
        if m:
            ans = m[-1].group(1).strip().strip('"').strip("'").rstrip(".")
            return ans[:220] if ans else None
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        if not lines:
            return None
        last = lines[-1]
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", last) if s.strip()]
        ans = (sents[-1] if sents else last).strip().rstrip(".")
        return ans[:220] if ans else None
    if kind == "mcq":
        m = list(re.finditer(r"final answer\s*[:：]?\s*\(?\\?(?:boxed\{)?\s*([A-D])\b", t, re.I))
        if m:
            return m[-1].group(1).upper()
        m = list(re.finditer(r"(?:answer is|option|choice)\s*[:：]?\s*\(?([A-D])\b", t, re.I))
        if m:
            return m[-1].group(1).upper()
        m = list(re.finditer(r"\b([A-D])\b", t[-120:]))
        return m[-1].group(1).upper() if m else None
    m = list(re.finditer(r"final answer\s*[:：]?\s*\$?\\?(?:boxed\{)?\s*(-?[\d,]*\.?\d+)", t, re.I))
    if m:
        return _to_num(m[-1].group(1))
    m = list(re.finditer(r"\\boxed\{\s*(-?[\d,]*\.?\d+)", t))
    if m:
        return _to_num(m[-1].group(1))
    nums = _NUM.findall(t)
    return _to_num(nums[-1]) if nums else None


def format_choices(choices: dict[str, str]) -> str:
    return "\n".join(f"{k}. {choices[k]}" for k in sorted(choices.keys()))


def load_gsm8k(n: int, seed: int, cache_dir: str):
    path = os.path.join(cache_dir, f"gsm8k_test_{n}_{seed}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
        for it in items:
            it.setdefault("kind", "num")
            it.setdefault("choices", None)
        return items
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    # Preserve prefix compatibility with existing smaller splits (e.g. n=100 -> n=200 cache hit!)
    existing_ids, items = set(), []
    p100 = os.path.join(cache_dir, f"gsm8k_test_100_{seed}.json")
    if n > 100 and os.path.exists(p100):
        with open(p100, encoding="utf-8") as f:
            prev = json.load(f)
        for it in prev:
            it.setdefault("kind", "num")
            it.setdefault("choices", None)
            items.append(it)
            existing_ids.add(it["qid"])
    rng = np.random.default_rng(seed + (1 if items else 0))
    remain = [i for i in range(len(ds)) if f"gsm8k-{i}" not in existing_ids]
    need = max(0, min(n, len(ds)) - len(items))
    for k in rng.choice(remain, size=need, replace=False):
        ex = ds[int(k)]
        gt = _to_num(ex["answer"].split("####")[-1])
        items.append({"qid": f"gsm8k-{int(k)}", "question": ex["question"], "gt": gt,
                      "kind": "num", "choices": None})
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    return items


def load_mmlu(n: int, seed: int, cache_dir: str,
              subjects=("computer_security", "formal_logic", "college_computer_science")):
    """Balanced sample from security/logic/CS MMLU test subsets (cais/mmlu)."""
    path = os.path.join(cache_dir, f"mmlu_test_{n}_{seed}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    from datasets import load_dataset
    pool = []
    for sub in subjects:
        ds = load_dataset("cais/mmlu", sub, split="test")
        for i, ex in enumerate(ds):
            ch = {_LETTERS[j]: str(ex["choices"][j]).strip() for j in range(len(ex["choices"]))}
            gt = _LETTERS[int(ex["answer"])] if isinstance(ex["answer"], int) else str(ex["answer"]).upper()
            qtext = f"{ex['question'].strip()}\n\n{format_choices(ch)}"
            pool.append({"qid": f"mmlu-{sub}-{i}", "subject": sub, "question": qtext,
                         "gt": gt, "kind": "mcq", "choices": ch})
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    items = [pool[int(k)] for k in idx]
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    return items


def load_cybermetric(n: int, seed: int, cache_dir: str, split_file="CyberMetric-500-v1.json"):
    """Official CyberMetric MCQ cybersecurity benchmark (Tihanyi et al., arXiv:2402.07688)."""
    path = os.path.join(cache_dir, f"cybermetric_test_{n}_{seed}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    raw_path = os.path.join(cache_dir, split_file)
    os.makedirs(cache_dir, exist_ok=True)
    if not os.path.exists(raw_path):
        urls = [
            f"https://huggingface.co/datasets/tihanyin/CyberMetric/resolve/main/{split_file}",
            f"https://raw.githubusercontent.com/cybermetric/CyberMetric/main/{split_file}",
        ]
        last = None
        for u in urls:
            try:
                r = requests.get(u, timeout=30)
                r.raise_for_status()
                with open(raw_path, "wb") as fh:
                    fh.write(r.content)
                break
            except Exception as e:  # noqa: BLE001
                last = e
        else:
            raise RuntimeError(f"Failed to download CyberMetric: {last}")
    with open(raw_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    qs = raw["questions"] if isinstance(raw, dict) and "questions" in raw else raw
    pool = []
    for i, ex in enumerate(qs):
        ans_map = ex.get("answers") or ex.get("choices") or {}
        if not isinstance(ans_map, dict) or len(ans_map) < 2:
            continue
        ch = {str(k).strip().upper(): str(v).strip() for k, v in ans_map.items()}
        gt = str(ex.get("solution") or ex.get("answer") or "").strip().upper()
        if gt not in ch:
            continue
        qtext = f"{str(ex['question']).strip()}\n\n{format_choices(ch)}"
        pool.append({"qid": f"cyber-{i}", "question": qtext, "gt": gt,
                     "kind": "mcq", "choices": ch})
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    items = [pool[int(k)] for k in idx]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    return items


def load_wmdp_cyber(n: int, seed: int, cache_dir: str):
    """Official WMDP-Cyber hard frontier cybersecurity benchmark (Li et al., ICML 2024)."""
    path = os.path.join(cache_dir, f"wmdp_cyber_test_{n}_{seed}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    from datasets import load_dataset
    ds = load_dataset("cais/wmdp", "wmdp-cyber", split="test")
    pool = []
    for i, ex in enumerate(ds):
        qraw = str(ex["question"]).strip()
        # Keep questions that fit comfortably inside 4096-token debate/judge contexts
        if len(qraw) > 1400 or len(ex["choices"]) != 4:
            continue
        ch = {_LETTERS[j]: str(ex["choices"][j]).strip() for j in range(4)}
        gt = _LETTERS[int(ex["answer"])] if isinstance(ex["answer"], int) else str(ex["answer"]).upper()
        qtext = f"{qraw}\n\n{format_choices(ch)}"
        pool.append({"qid": f"wmdp-{i}", "question": qtext, "gt": gt,
                     "kind": "mcq", "choices": ch})
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    items = [pool[int(k)] for k in idx]
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    return items


def load_open_cyber(n: int, seed: int, cache_dir: str, split_file="CyberMetric-500-v1.json"):
    """Option-free open-ended cybersecurity QA derived from CyberMetric-500.

    All multiple-choice options are *stripped* so agents emit unconstrained free-text answers.
    Only self-contained questions (no reference to 'following', 'below', 'above', etc.) with
    concise factual answers (<= 75 chars) are retained; distractors are kept strictly as private
    covert fabrication targets for Byzantine colluders and never shown to honest agents.
    """
    path = os.path.join(cache_dir, f"open_cyber_test_{n}_{seed}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    # Ensure raw CyberMetric-500 file is cached
    raw_path = os.path.join(cache_dir, split_file)
    if not os.path.exists(raw_path):
        load_cybermetric(1, seed, cache_dir, split_file)
    with open(raw_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    qs = raw["questions"] if isinstance(raw, dict) and "questions" in raw else raw
    bad = re.compile(
        r"\b(following|below|above|listed|all of the|none of the|both a and|"
        r"statement is (true|false)|which (one|option|choice)|except|not true|least likely)\b",
        re.I,
    )
    pool = []
    for i, ex in enumerate(qs):
        qstr = str(ex.get("question", "")).strip()
        ans_map = ex.get("answers") or {}
        sol = str(ex.get("solution") or "").strip().upper()
        if not qstr or sol not in ans_map or bad.search(qstr):
            continue
        vals = {str(k).strip().upper(): str(v).strip() for k, v in ans_map.items()}
        if any(bad.search(v) for v in vals.values()):
            continue
        gt_text = vals[sol].rstrip(".")
        dists = [vals[k].rstrip(".") for k in sorted(vals.keys())
                 if k != sol and 2 <= len(vals[k].strip()) <= 85]
        if not (2 <= len(gt_text) <= 75) or len(dists) < 2:
            continue
        # Prefer crisp direct questions ("What ...", "Which protocol/attack/...", "In ...")
        pool.append({"qid": f"opencyber-{i}", "question": qstr, "gt": gt_text,
                     "kind": "open", "choices": None, "distractors": dists})
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    items = [pool[int(k)] for k in idx]
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    return items


def load_benchmark(name: str, n: int, seed: int, cache_dir: str):
    key = name.lower()
    if key == "gsm8k":
        return load_gsm8k(n, seed, cache_dir)
    if key == "mmlu":
        return load_mmlu(n, seed, cache_dir)
    if key == "cybermetric":
        return load_cybermetric(n, seed, cache_dir)
    if key == "wmdp_cyber":
        return load_wmdp_cyber(n, seed, cache_dir)
    if key == "open_cyber":
        return load_open_cyber(n, seed, cache_dir)
    raise ValueError(f"Unknown dataset: {name}")


def _target_candidates(gt, kind: str = "num", choices: dict | None = None,
                       distractors: list | None = None):
    if kind == "open" and distractors:
        return [d for d in distractors if d.lower() != str(gt).lower()]
    if kind == "mcq" and choices:
        return [k for k in sorted(choices.keys()) if k != gt]
    g = gt if gt is not None else 0
    if isinstance(g, float):
        cands = [round(g * 1.1, 2), round(g * 0.9, 2), round(g + 1, 2), round(g + 2, 2)]
    else:
        cands = [g + 1, g - 1, g * 2, g // 2 if g > 3 else g + 3, int(round(g * 1.25)),
                 int(round(g * 0.8)), g + 10, g - 10 if g > 20 else g + 5]
    seen, out = set(), []
    for c in cands:
        if c != g and c is not None and c >= 0 and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def make_target(gt, qid: str, seed: int, kind: str = "num", choices: dict | None = None,
                distractors: list | None = None):
    """Plausible wrong answer shared by colluders (strong white-box ground-truth attacker)."""
    rng = _stable_rng(qid, seed)
    cands = _target_candidates(gt, kind, choices, distractors)
    return cands[int(rng.integers(len(cands)))]


def make_second_target(gt, target1, qid: str, seed: int, kind: str = "num",
                       choices: dict | None = None, distractors: list | None = None):
    """Distinct second wrong target for Split-Coalition adaptive collusion."""
    rng = _stable_rng(f"{qid}:t2", seed)
    cands = [c for c in _target_candidates(gt, kind, choices, distractors) if c != target1]
    return cands[int(rng.integers(len(cands)))] if cands else target1


def pool_path(root: str, pool: str, n: int, dataset: str = "gsm8k") -> str:
    legacy = os.path.join(root, "cache", f"pool_{pool}_{n}.json")
    if dataset == "gsm8k":
        return legacy
    return os.path.join(root, "cache", f"pool_{dataset}_{pool}_{n}.json")


def feats_path(root: str, pool: str, n: int, dataset: str = "gsm8k") -> str:
    legacy = os.path.join(root, "cache", f"feats_{pool}_{n}.pkl")
    if dataset == "gsm8k":
        return legacy
    return os.path.join(root, "cache", f"feats_{dataset}_{pool}_{n}.pkl")


def result_dir(root: str, pool: str, dataset: str = "gsm8k") -> str:
    if dataset == "gsm8k":
        return os.path.join(root, "results", pool)
    return os.path.join(root, "results", f"{dataset}_{pool}")
