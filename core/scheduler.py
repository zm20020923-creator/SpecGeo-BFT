"""Model-Major batching scheduler for a single 8GB GPU.

All generation jobs of one round are grouped by model family; one model is loaded at a time,
all its jobs are executed with bounded concurrency (Ollama NUM_PARALLEL), results are written to a
JSONL cache, then the model is explicitly unloaded (keep_alive=0) before the next family is loaded.
Jobs are content-addressed (hash of model+messages+options), so re-runs are free.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import requests
from tqdm import tqdm


@dataclass
class Job:
    model: str                       # ollama tag
    messages: list                   # chat messages
    options: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)  # free-form bookkeeping (qid, role, slot...)

    @property
    def key(self) -> str:
        blob = json.dumps({"m": self.model, "msg": self.messages, "o": self.options}, sort_keys=True,
                          ensure_ascii=False)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()


class JsonlCache:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        self.data: dict[str, dict] = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        self.data[rec["key"]] = rec

    def get(self, key):
        return self.data.get(key)

    def put(self, rec: dict):
        with self.lock:
            self.data[rec["key"]] = rec
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class OllamaClient:
    def __init__(self, host="http://127.0.0.1:11434", num_ctx=4096, timeout=600):
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        self.timeout = timeout

    def chat(self, model, messages, options=None, retries=3):
        opts = {"num_ctx": self.num_ctx}
        opts.update(options or {})
        payload = {"model": model, "messages": messages, "stream": False, "options": opts,
                   "keep_alive": "30m"}
        last = None
        for a in range(retries):
            try:
                r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
                r.raise_for_status()
                j = r.json()
                msg = j["message"]
                txt = msg.get("content") or ""
                if not txt.strip() and msg.get("thinking"):
                    txt = msg["thinking"]
                return {"text": txt, "eval_count": j.get("eval_count"),
                        "prompt_eval_count": j.get("prompt_eval_count"),
                        "eval_duration": j.get("eval_duration")}
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2 * (a + 1))
        raise RuntimeError(f"ollama chat failed: {last}")

    def unload(self, model):
        try:
            requests.post(f"{self.host}/api/generate", json={"model": model, "keep_alive": 0},
                          timeout=60)
        except Exception:  # noqa: BLE001
            pass


class ModelMajorScheduler:
    def __init__(self, client: OllamaClient, cache: JsonlCache, num_parallel=4, unload=True):
        self.client = client
        self.cache = cache
        self.num_parallel = num_parallel
        self.unload = unload

    def run(self, jobs: list[Job], desc="gen") -> list[dict]:
        """Returns one record per job (same order). Cached jobs are not re-executed."""
        by_model = defaultdict(list)
        for idx, j in enumerate(jobs):
            by_model[j.model].append(idx)
        out: list[dict | None] = [None] * len(jobs)
        for model, idxs in by_model.items():
            todo = []
            for i in idxs:
                rec = self.cache.get(jobs[i].key)
                if rec is not None:
                    out[i] = rec
                else:
                    todo.append(i)
            if todo:
                with ThreadPoolExecutor(self.num_parallel) as ex:
                    futs = {ex.submit(self.client.chat, model, jobs[i].messages, jobs[i].options): i
                            for i in todo}
                    for fu in tqdm(as_completed(futs), total=len(futs), desc=f"{desc}[{model}]"):
                        i = futs[fu]
                        res = fu.result()
                        rec = {"key": jobs[i].key, "model": model, "meta": jobs[i].meta, **res}
                        self.cache.put(rec)
                        out[i] = rec
                if self.unload:
                    self.client.unload(model)   # free VRAM before the next family
        return out  # type: ignore[return-value]
