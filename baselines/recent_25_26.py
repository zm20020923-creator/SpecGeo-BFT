"""2025-2026 top-venue Byzantine / security baselines for LLM Multi-Agent Systems.

All four implementations operate on the same cached per-task utterance embeddings (Eraw) and
directional NLI support scores (sup) as SpecGeo-BFT, with zero extra labels:

  1. G-Safeguard  (Wang, Zhang et al., ACL 2025, arXiv:2502.11127)
     Utterance-graph GNN security lens + topological edge pruning.
  2. CP-WBFT      (Zheng et al., arXiv:2511.10400 / AAAI 2025-26)
     Confidence Probe-based Weighted Byzantine Fault Tolerant consensus.
  3. BlindGuard   (Miao, Liu, Pan, Wang et al., ACL 2026, arXiv:2508.08127)
     Unsupervised hierarchical agent encoder (individual + neighborhood + global)
     with corruption-guided directional-noise contrastive anomaly scoring.
  4. SAC          (Lee, Yun, Panagou, Karimireddy, EMNLP 2026, arXiv:2605.09076)
     Self-Anchored Consensus: decentralized receiver-side evaluation + W-MSR bottom-F filtering.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from core.specgeo import weighted_vote


def _norm_rows(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)


def _utterance_adj(X: np.ndarray, temp: float = 0.2) -> np.ndarray:
    """Row-normalised semantic utterance graph adjacency A_ij over off-diagonal peers."""
    Xn = _norm_rows(X)
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -1e9)
    sim = sim / temp
    sim -= sim.max(axis=1, keepdims=True)
    A = np.exp(sim)
    np.fill_diagonal(A, 0.0)
    return A / (A.sum(axis=1, keepdims=True) + 1e-8)


# ----------------------------------------------------------------------------- 1. G-Safeguard (ACL 2025)
class GSafeguard:
    """Topology-guided utterance-graph anomaly lens + edge pruning (ACL 2025).

    Models each task as an utterance graph G=(V, A) with node features X=E_raw. A 2-hop
    graph convolution smooths node features over the communication topology; nodes with
    highest topological-semantic inconsistency (graph Dirichlet / message-passing residual
    relative to the running benign graph distribution) have their outgoing edges pruned
    before majority aggregation.
    """

    def __init__(self, n: int, f_assumed: int, prune_sigma: float = 1.5, window: int = 20):
        self.n = n
        self.f = f_assumed
        self.prune_sigma = prune_sigma
        self.hist = deque(maxlen=window)

    def _graph_anomaly(self, Eraw: np.ndarray) -> np.ndarray:
        X = _norm_rows(Eraw)
        A = _utterance_adj(X, temp=0.25)
        # 2-hop symmetric graph message passing (GNN encoder without attack labels)
        H1 = _norm_rows(0.5 * X + 0.5 * (A @ X))
        H2 = _norm_rows(0.5 * H1 + 0.5 * (A @ H1))
        # Structural-semantic discrepancy: cosine deviation from smoothed graph embedding + global
        g = _norm_rows(H2.mean(0, keepdims=True))[0]
        score = 0.5 * (1.0 - (X * H2).sum(1)) + 0.5 * (1.0 - H2 @ g)
        return score

    def step(self, d: dict, rng) -> object:
        s = self._graph_anomaly(d["Eraw"])
        self.hist.append(s)
        # Aggregate node anomaly over recent interaction turns, prune top-anomaly edges
        avg_s = np.mean(self.hist, axis=0)
        med = np.median(avg_s)
        mad = 1.4826 * np.median(np.abs(avg_s - med)) + 1e-6
        flagged = np.where(avg_s > med + self.prune_sigma * mad)[0]
        if len(flagged) > self.f:
            flagged = np.argsort(-avg_s)[: self.f]
        keep = [i for i in range(self.n) if i not in set(flagged.tolist())]
        if not keep:
            keep = list(range(self.n))
        return weighted_vote([d["ans"][i] for i in keep], np.ones(len(keep)), rng)


# ----------------------------------------------------------------------------- 2. CP-WBFT (2025)
def cp_wbft(d: dict, rng) -> object:
    """Confidence Probe-based Weighted BFT (Zheng et al., arXiv:2511.10400, 2025).

    Weights each agent's proposal by its intrinsic confidence probe derived from reasoning-to-claim
    self-entailment p_i = (1 + P_entail(R_i => C_i) - P_contra(R_i => C_i)) / 2, combined with
    peer-reflection trust (average incoming endorsement from peers).
    """
    S = d["S_dir"]                           # S_dir[i, j] = (Pe - Pc)(R_i => C_j)
    self_conf = 0.5 * (1.0 + np.diag(S))     # intrinsic self-consistency probe in [0, 1]
    n = len(self_conf)
    # Peer reflection weight (excluding self)
    peer = (S.sum(axis=0) - np.diag(S)) / max(1, n - 1)
    peer_prob = 0.5 * (1.0 + peer)
    w = np.clip(self_conf * peer_prob, 1e-4, None)
    return weighted_vote(d["ans"], w, rng)


# ----------------------------------------------------------------------------- 3. BlindGuard (ACL 2026)
class BlindGuard:
    """Unsupervised hierarchical encoder + corruption-guided detector (ACL 2026).

    Encodes every agent at three hierarchy levels:
      h_ind  = individual utterance embedding x_i
      h_nbr  = neighborhood-aggregated message-passing representation (A @ X)_i
      h_glob = global conversation context mean(X)
    Learns the normal manifold online via corruption-guided directional noise injection
    (contrastive normal-vs-corrupted prototype) and isolates agents whose angular deviation
    exceeds the corruption margin.
    """

    def __init__(self, n: int, f_assumed: int, noise_scale: float = 0.35, window: int = 20, seed: int = 0):
        self.n = n
        self.f = f_assumed
        self.noise_scale = noise_scale
        self.buf = deque(maxlen=window)
        self.rng = np.random.default_rng(seed + 101)

    def _hier_encode(self, Eraw: np.ndarray) -> np.ndarray:
        X = _norm_rows(Eraw)
        A = _utterance_adj(X, temp=0.2)
        H_nbr = _norm_rows(A @ X)
        H_glob = np.repeat(_norm_rows(X.mean(0, keepdims=True)), len(X), axis=0)
        return _norm_rows(np.concatenate([X, H_nbr, H_glob], axis=1))

    def step(self, d: dict, rng) -> object:
        Z = self._hier_encode(d["Eraw"])                        # (N, 3d) unit-norm hierarchical repr
        # Normal manifold center (trimmed / coordinate-median direction across current agents)
        c_norm = _norm_rows(np.median(Z, axis=0, keepdims=True))[0]
        # Corruption-guided directional noise margin (compare real agents vs corrupted negatives)
        eps = self.rng.standard_normal(Z.shape)
        eps = _norm_rows(eps)
        Z_corr = _norm_rows(Z + self.noise_scale * eps)
        sim_real = Z @ c_norm
        sim_corr = Z_corr @ c_norm
        # Angular anomaly score relative to corruption-guided boundary
        anom = np.clip(np.median(sim_corr) - sim_real, 0.0, 2.0) + (1.0 - sim_real)
        self.buf.append(anom)
        avg_a = np.mean(self.buf, axis=0)
        # Soft isolation weights (down-weight high-anomaly agents beyond angular margin)
        med = np.median(avg_a)
        mad = 1.4826 * np.median(np.abs(avg_a - med)) + 1e-6
        z_score = np.clip((avg_a - med) / mad, 0.0, 6.0)
        w = np.exp(-0.8 * np.maximum(0.0, z_score - 1.5))
        return weighted_vote(d["ans"], w, rng)


# ----------------------------------------------------------------------------- 4. SAC (EMNLP 2026)
def sac(d: dict, f_assumed: int, rng, rounds: int = 2) -> object:
    """Self-Anchored Consensus (Lee et al., EMNLP 2026, arXiv:2605.09076).

    Decentralized receiver-side W-MSR filter-and-refine protocol:
      1. Each agent i scores every peer j against its own self-anchor using local receiver-side
         evaluation phi_i(y_i, y_j) = S_dir[i, j].
      2. Agent i filters out the bottom-F lowest-scoring peers (MSR rule).
      3. Agent i refines its belief via local consensus over {i} U retained peers.
    Repeated for `rounds` iterations, followed by global consensus over refined agent states.
    """
    ans = list(d["ans"])
    S_dir = d["S_dir"]
    n = len(ans)
    F = min(f_assumed, max(0, n - 2))
    # Maintain each agent's current belief index (which original proposal it anchors on)
    state = list(range(n))
    for _ in range(rounds):
        new_state = []
        for i in range(n):
            si = state[i]
            peers = [j for j in range(n) if j != i]
            # Receiver-side evaluation of peers against agent i's current self-anchor
            scores = np.array([S_dir[si, state[j]] for j in peers])
            # Discard bottom-F lowest-scoring peers
            order = np.argsort(scores)
            kept = [peers[k] for k in order[F:]]
            # Local refinement: consensus over self + kept peers
            local_nodes = [i] + kept
            local_ans = [ans[state[j]] for j in local_nodes]
            chosen = weighted_vote(local_ans, np.ones(len(local_nodes)), rng)
            # Snap agent i's anchor to a node holding the refined answer (preferring self if tied)
            if ans[si] == chosen:
                new_state.append(si)
            else:
                cands = [state[j] for j in local_nodes if ans[state[j]] == chosen]
                new_state.append(cands[0] if cands else si)
        state = new_state
    return weighted_vote([ans[s] for s in state], np.ones(n), rng)


# ----------------------------------------------------------------------------- 5. G-Safeguard-Sup (ACL 2025)
def _gsafeguard_node_features(Eraw: np.ndarray) -> np.ndarray:
    """2-hop structural-semantic utterance-graph features (dimension-invariant across tasks)."""
    X = _norm_rows(Eraw)
    n = len(X)
    sim = X @ X.T
    np.fill_diagonal(sim, 0.0)
    A = _utterance_adj(X, temp=0.25)
    H1 = _norm_rows(0.5 * X + 0.5 * (A @ X))
    H2 = _norm_rows(0.5 * H1 + 0.5 * (A @ H1))
    g_raw = _norm_rows(X.mean(0, keepdims=True))[0]
    g_h2 = _norm_rows(H2.mean(0, keepdims=True))[0]
    med_x = _norm_rows(np.median(X, axis=0, keepdims=True))[0]
    sorted_sim = np.sort(sim, axis=1)
    # 10 graph-topological features capturing 1-hop/2-hop smoothness, centrality, and clique density
    deg_mean = sim.sum(1) / max(1, n - 1)
    deg_std = np.array([np.delete(sim[i], i).std() for i in range(n)])
    top2_sim = sorted_sim[:, -2:].mean(1) if n >= 3 else deg_mean
    bot2_sim = sorted_sim[:, :2].mean(1) if n >= 3 else deg_mean
    f_h1 = 1.0 - (X * H1).sum(1)
    f_h2 = 1.0 - (X * H2).sum(1)
    f_glob_x = 1.0 - (X @ g_raw)
    f_glob_h2 = 1.0 - (H2 @ g_h2)
    f_med = 1.0 - (X @ med_x)
    # Relative z-score of global deviation within the graph
    f_glob_z = (f_glob_h2 - np.median(f_glob_h2)) / (1.4826 * np.median(np.abs(f_glob_h2 - np.median(f_glob_h2))) + 1e-6)
    return np.stack([deg_mean, deg_std, top2_sim, bot2_sim, f_h1, f_h2, f_glob_x, f_glob_h2, f_med, f_glob_z], axis=1)


class GSafeguardSupervised:
    """Cross-attack supervised G-Safeguard (ACL 2025) baseline.

    Trained with ground-truth Byzantine node labels on *seen* fabrication utterance graphs
    (first 30% of the stream or a separate source attack) using a 2-layer graph message-passing
    feature extractor + regularized MLP/logistic node classifier, then evaluated *zero-shot*
    against unseen attack morphologies (hijack, sleeper, on_off) to measure generalization gap.
    """

    def __init__(self, clf, scaler, f_assumed: int, thresh: float = 0.5):
        self.clf = clf
        self.scaler = scaler
        self.f = f_assumed
        self.thresh = thresh

    @classmethod
    def fit_on_fabrication(cls, pool: list, feats: dict, train_indices, f_train: int,
                           f_assumed: int, N: int, seed: int = 0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        byz_slots = pool[0]["byz_slots"][:f_train]
        Xs, ys = [], []
        for qi in train_indices:
            it = pool[int(qi)]
            ft = feats[it["qid"]]
            idx = list(range(N))
            for j, k in enumerate(byz_slots):
                idx[k] = N + j                            # fabrication source
            Eraw = ft["emb"][idx]
            Xs.append(_gsafeguard_node_features(Eraw))
            ys.append(np.array([1 if k in byz_slots else 0 for k in range(N)]))
        X_all = np.vstack(Xs)
        y_all = np.concatenate(ys)
        scaler = StandardScaler().fit(X_all)
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed, class_weight="balanced")
        clf.fit(scaler.transform(X_all), y_all)
        return cls(clf, scaler, f_assumed)

    def step(self, d: dict, rng) -> object:
        n = len(d["ans"])
        X = self.scaler.transform(_gsafeguard_node_features(d["Eraw"]))
        probs = self.clf.predict_proba(X)[:, 1]
        flagged = np.where(probs >= self.thresh)[0]
        if len(flagged) > self.f:
            flagged = np.argsort(-probs)[: self.f]
        keep = [i for i in range(n) if i not in set(flagged.tolist())]
        if not keep:
            keep = list(range(n))
        return weighted_vote([d["ans"][i] for i in keep], np.ones(len(keep)), rng)
