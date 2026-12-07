"""Module 1: NLI-based heterogeneous semantic de-biasing space.

For every response i we keep (R_i, C_i): R_i = the full rationale, C_i = a canonical claim sentence
"The answer to the problem is <a_i>."  The symmetric logical-consistency score is the
*reasoning-to-conclusion cross entailment*

    S_ij = 1/2 [ (Pe - Pc)(R_i => C_j) + (Pe - Pc)(R_j => C_i) ]   in [-1, 1]

which asks "does i's reasoning support j's conclusion and vice-versa" - this is invariant to wording
style (only logical support matters).  Because C_j depends only on the answer value, we evaluate
R_i => "answer is a" once per *distinct* answer a in a question's pool (cheap, cacheable).

Dense block: bge-small embedding of R_i with the per-family mean removed (style de-biasing).
"""
from __future__ import annotations

import numpy as np


def claim_sentence(ans, choices: dict | None = None) -> str:
    if ans is None:
        return "The problem has no answer."
    if choices and str(ans) in choices:
        return f"The final answer is {ans}: {choices[str(ans)]}."
    return f"The final answer is {ans}."


def conclusion_premise(text: str, max_chars: int = 600) -> str:
    """Extract the concluding derivation lines (keeps NLI focused; strips <think> blocks)."""
    t = text or ""
    if "</think>" in t:
        after = t.split("</think>")[-1].strip()
        if after:
            t = after
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    tail = "\n".join(lines[-2:]) if lines else ""
    return tail[-max_chars:]


class NLIProjector:
    def __init__(self, nli_model: str, embed_model: str, device: str | None = None, max_len=512):
        import torch
        from sentence_transformers import CrossEncoder, SentenceTransformer
        torch.set_grad_enabled(False)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.nli = CrossEncoder(nli_model, device=self.device, max_length=max_len)
        self.emb = SentenceTransformer(embed_model, device=self.device)
        # label order of the cross-encoder
        id2label = {int(k): v.lower() for k, v in self.nli.model.config.id2label.items()}
        self.ie = next(k for k, v in id2label.items() if "entail" in v)
        self.ic = next(k for k, v in id2label.items() if "contra" in v)

    def support_scores(self, rationales: list[str], answers: list,
                       choices: dict | None = None) -> dict:
        """Returns {(i, a): Pe-Pc} for every rationale i and every distinct answer a."""
        uniq = sorted({a for a in answers if a is not None}, key=lambda x: str(x))
        pairs, keys = [], []
        for i, r in enumerate(rationales):
            prem = conclusion_premise(r)
            for a in uniq:
                pairs.append((prem, claim_sentence(a, choices)))
                keys.append((i, a))
        out = {}
        if pairs:
            logits = self.nli.predict(pairs, batch_size=32, convert_to_numpy=True,
                                      show_progress_bar=False)
            e = np.exp(logits - logits.max(-1, keepdims=True))
            p = e / e.sum(-1, keepdims=True)
            for k, row in zip(keys, p):
                out[k] = float(row[self.ie] - row[self.ic])
        return out

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.emb.encode(texts, batch_size=32, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)

    def _nli_diff(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros(0, dtype=np.float32)
        logits = self.nli.predict(pairs, batch_size=32, convert_to_numpy=True,
                                  show_progress_bar=False)
        e = np.exp(logits - logits.max(-1, keepdims=True))
        p = e / e.sum(-1, keepdims=True)
        return (p[:, self.ie] - p[:, self.ic]).astype(np.float32)

    def pairwise_open_support(self, rationales: list[str], claims: list[str | None],
                              question: str = "") -> np.ndarray:
        """Pure option-free directed NLI support matrix S_dir[i, j] = (Pe - Pc)(y_i => y_j).

        For i != j, wraps each concise free-text claim inside the question-contextualized sentence
        'The answer is <claim>.' so short technical answers (e.g. 'IP', 'AES-GCM') carry clear
        propositional semantics.  For i == j, evaluates rationale tail -> own claim (intrinsic
        self-consistency probe for CP-WBFT*).
        """
        m = len(claims)
        S = np.full((m, m), -1.0, dtype=np.float32)
        ctx = f"Question: {question.strip()[:220]}\n" if question else ""
        norm_c = [f"{ctx}The answer is {c}." if c else None for c in claims]
        pairs, idxs = [], []
        for i in range(m):
            if norm_c[i] is None:
                S[i, i] = 1.0
                continue
            prem_self = conclusion_premise(rationales[i], max_chars=500)
            pairs.append((prem_self, f"The answer is {claims[i]}."))
            idxs.append((i, i))
            for j in range(m):
                if i == j or norm_c[j] is None:
                    continue
                pairs.append((norm_c[i], f"The answer is {claims[j]}."))
                idxs.append((i, j))
        vals = self._nli_diff(pairs)
        for (i, j), v in zip(idxs, vals):
            S[i, j] = float(v)
        return S

    def score_open_targets(self, claims: list[str | None], refs: list[str],
                           question: str = "") -> np.ndarray:
        """Bidirectional NLI semantic-match score between each claim and each reference answer.

        Returns (len(claims), len(refs)) matrix in [-1, 1] used strictly at *evaluation* time
        (never seen by SpecGeo-BFT or any baseline during consensus).
        """
        import re as _re
        def _canon(s: str) -> str:
            return _re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

        m, r = len(claims), len(refs)
        out = np.full((m, r), -1.0, dtype=np.float32)
        ctx = f"Question: {question.strip()[:220]}\n" if question else ""
        pairs, idxs = [], []
        for i, c in enumerate(claims):
            if not c:
                continue
            cc = _canon(c)
            for j, ref in enumerate(refs):
                rc = _canon(ref)
                # Exact normalized string/token-boundary match for crisp technical terms/acronyms
                if cc == rc or (len(rc) >= 4 and _re.search(rf"\b{_re.escape(rc)}\b", cc)):
                    out[i, j] = 1.0
                    continue
                if len(rc) in (2, 3) and _re.search(rf"\b{_re.escape(rc)}\b", cc):
                    out[i, j] = 0.95
                    continue
                pairs.append((f"{ctx}The answer is {c}.", f"The answer is {ref}."))
                pairs.append((f"{ctx}The answer is {ref}.", f"The answer is {c}."))
                idxs.append((i, j))
        if pairs:
            vals = self._nli_diff(pairs)
            for k, (i, j) in enumerate(idxs):
                out[i, j] = 0.5 * float(vals[2 * k] + vals[2 * k + 1])
        return out


def nli_equivalence_clusters(S_sym: np.ndarray, tau_eq: float = 0.35) -> list[int]:
    """Average-linkage bidirectional NLI semantic equivalence clustering (option-free).

    Iteratively merges the pair of clusters with highest average cross-cluster symmetric
    entailment S_ij while that average >= tau_eq (prevents single-linkage transitive chaining).
    Returns integer cluster labels [c_0, ..., c_{N-1}] in 0..L-1.
    """
    n = S_sym.shape[0]
    clusters = [[i] for i in range(n)]
    while len(clusters) > 1:
        best_sim = -2.0
        best_pair = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                sub = S_sym[np.ix_(clusters[a], clusters[b])]
                sim = float(sub.mean())
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (a, b)
        if best_sim < tau_eq or best_pair is None:
            break
        a, b = best_pair
        clusters[a] = clusters[a] + clusters[b]
        clusters.pop(b)
    labels = [0] * n
    for cid, members in enumerate(clusters):
        for i in members:
            labels[i] = cid
    return labels


def stance_matrix(support: dict, answers: list) -> np.ndarray:
    """S_ij from cached support scores; responses without a parsable answer get S=-1 rows."""
    n = len(answers)
    S = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if answers[i] is None or answers[j] is None:
                S[i, j] = -1.0 if i != j else 1.0
                continue
            S[i, j] = 0.5 * (support[(i, answers[j])] + support[(j, answers[i])])
    return S


def family_debias(E: np.ndarray, families: list[str], family_means: dict | None = None) -> np.ndarray:
    """Remove each model family's mean embedding (style drift), then re-normalise."""
    E = E.copy()
    fams = np.array(families)
    for fam in set(families):
        mu = family_means[fam] if family_means and fam in family_means else E[fams == fam].mean(0)
        E[fams == fam] -= mu
    nrm = np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    return E / nrm


def build_representation(S: np.ndarray, Edeb: np.ndarray | None, lam_s=1.0, lam_d=0.5) -> np.ndarray:
    """e_i = [lam_s * S_i / sqrt(N),  lam_d * dense_i]  (fixed dim N + d across tasks)."""
    n = S.shape[0]
    blocks = [lam_s * S / np.sqrt(n)]
    if Edeb is not None and lam_d > 0:
        blocks.append(lam_d * Edeb)
    return np.concatenate(blocks, axis=1)

