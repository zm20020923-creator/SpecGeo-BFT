# SpecGeo-BFT: Unified Theoretical Framing & Manuscript Blueprint

> **Unifying Title Candidate (HCC / CCF-B–A):**
> *SpecGeo-BFT: Covariance-Aware Semantic Byzantine Fault-Tolerant Consensus for Heterogeneous Open-Source Multi-Agent LLMs*

---

## 1. The Single First-Principles Idea (Avoiding the "Module Stacking" Critique)

Prior Byzantine defenses for LLM Multi-Agent Systems fail against **semantic collusion** because they look only at **first-order statistics** (single-agent deviation, local graph smoothness, or self-consistency probes) — or, like FoolsGold (RAID 2020), penalize **raw pairwise similarity** without separating *agreement on truth* from *synchronization on error*.

**Our Core Structural Duality (2nd-Order Residual Covariance):**
When $N$ agents drawn from $M$ open-source model families solve a sequence of tasks, let $\mathbf{e}_i^{(t)} \in \mathbb{R}^D$ be agent $i$'s **style-invariant logical embedding** and $\mathbf{u}_i^{(t)} := \mathbf{e}_i^{(t)} - \mathbf{z}_0^{(t)}$ its residual around a robust consensus center. Across tasks, the population **residual covariance / correlation matrix** $\Sigma_{\text{res}} \in \mathbb{R}^{N\times N}$ decomposes into three structurally distinct regimes:

$$\Sigma_{\text{res}} \;=\; \underbrace{\Sigma_{\text{byz}}}_{\text{cross-family low-rank spike }\rho_{\mathcal{B}}\uparrow} \;+\; \underbrace{\Sigma_{\text{fam}}}_{\text{intra-family block }\rho_{\text{same}} > \rho_{\text{diff}}} \;+\; \underbrace{\Sigma_{\text{noise}}}_{\text{cross-family honest }\rho_{\text{diff}} \approx 0}$$

**Every single component of SpecGeo-BFT is derived directly from one aspect of $\Sigma_{\text{res}}$** — NOT ad-hoc heuristics:

| Dimension of $\Sigma_{\text{res}}$ | Physical Meaning | Exact Algorithmic Mechanism | Formal Guarantee (`docs/PROOFS.md`) |
| --- | --- | --- | --- |
| **Representation Geometry** | Strip phrasing style so inner products measure *logic*, not model dialect | Bidirectional NLI cross-entailment kernel $S_{ij}$ + online family-mean removal + **option-free NLI equivalence clustering** $\{\mathcal{G}_c\}$ | Works uniformly on numeric, MCQ, **and open-ended free text** |
| **Cross-Family Off-Diagonals** ($m(i)\neq m(j)$) | Honest heterogeneous models have near-zero error correlation ($\rho_{\text{diff}} \approx 0$); cross-family colluders spike ($\rho_{\mathcal{B}} \gg 0$) | **Positive-only** cross-family gain $\gamma$ + median/MAD centered finite-$N$ GOE spike test + excess deviation gate $\kappa_i$ | **Theorem 3** (finite-sample non-asymptotic detectability; proves heterogeneity widens spectral gap) & **Corollary 3.1** (closed-loop $W_{\mathcal{B}} \le \frac12 - \delta$) |
| **Intra-Family Diagonal Blocks** ($m(i)=m(j)$) | After isolating cross-family colluders, surviving honest families become unbalanced; same-family clones share monoculture errors ($\rho_{\text{same}} > 0$) | **Gauss–Markov BLUE** inverse-covariance de-correlation $w_i \propto \tilde w_i / r_i^{\text{fam}}$ (zero tunable parameters; exact identity when $M=1$) | **Proposition 5** (minimum-variance unbiased estimator under block-equicorrelated honest errors) |
| **Spatial Aggregation & Decoding** | Map continuous high-dimensional robust center back to discrete/open-ended natural-language consensus | Weighted geometric median $\mathbf{z}^*$ + **Huber-regularized KKT / IRLS equivalence-class projection** (`geo_vote`) over $\{\mathcal{G}_c\}$ | **Theorem 1** ($\frac{1+2\delta}{2\delta}\bar\sigma_{\mathcal{H}}$ breakdown bound) & **Corollary 1.1** (exact equivalence-class recovery) |
| **Temporal Evolution** ($t = 1,\dots,T$) | Adaptive sleepers hoard trust before flipping; periodic On-Off attackers launder reputation via forgetting | **Decoupled unweighted** preliminary center $\mathbf{z}_0^{(t)}$ + **penalty-only** MWU with forgetting $\alpha \in [1/W, 3/W]$ | **Proposition 2** (unconditional non-inversion for $f<N/2$; exact $f=N/2$ tie remark) & **Theorem 4** ($O(\ln T)$ sleeper bound + On-Off waiting lower bound) |

---

## 2. Generalizing from Discrete Answers to Open-Ended Free Text (Zero Regex)

To prove **SpecGeo-BFT** is genuinely *semantic* (not tied to numeric/MCQ answer parsing), we formalize the **Unified NLI Equivalence-Class Pipeline**:

1. **Pure Textual NLI Matrix (Option-Free):** Given arbitrary free-text claims/conclusions $\{y_1^{(t)}, \dots, y_N^{(t)}\}$ (no answer key or regex extraction), compute all $\binom{N}{2}$ symmetric pairwise entailment scores directly:
   $$S_{ij}^{(t)} = \tfrac{1}{2}\Big[(P_e - P_c)(y_i^{(t)} \Rightarrow y_j^{(t)}) + (P_e - P_c)(y_j^{(t)} \Rightarrow y_i^{(t)})\Big] \in [-1, 1], \qquad S_{ii}^{(t)} = 1.$$
   *(For discrete numeric/MCQ tasks with $K \ll N$ distinct canonical conclusions, evaluating $R_i \Rightarrow C_a$ is an exact fast factorization reducing $O(N^2)$ to $O(NK)$.)*
2. **Bidirectional NLI Equivalence Clustering** (generalizing Kuhn et al., *Nature* 2024): Construct the mutual-entailment graph $G_{\text{eq}}^{(t)} = (\mathcal{V}, \mathcal{E}_{\text{eq}})$ with edge $(i,j) \in \mathcal{E}_{\text{eq}}$ iff $S_{ij}^{(t)} \ge \tau_{\text{eq}}$ (default $\tau_{\text{eq}} = 0.5$, i.e., net entailment dominates contradiction and neutrality). Partition $\mathcal{V}$ into semantic equivalence clusters $\{\mathcal{G}_1, \dots, \mathcal{G}_L\}$ via connected components (or average-linkage agglomerative clustering when chaining is possible).
3. **KKT / IRLS Cluster Projection (`geo_vote`):** Compute $\mathbf{z}^{*(t)}$ and Huber-KKT weights $\tilde{\alpha}_i^{(t)} \propto w_i^{(t)} / \sqrt{\|\mathbf{e}_i^{(t)} - \mathbf{z}^{*(t)}\|_2^2 + \sigma_z^2}$. Select the winning semantic cluster
   $$c^* = \arg\max_{c \in \{1,\dots,L\}} \sum_{i \in \mathcal{G}_c} \tilde{\alpha}_i^{(t)},$$
   and return the cluster's **canonical representative text** $y_{i^*}^{(t)}$ where $i^* = \arg\min_{i \in \mathcal{G}_{c^*}} \|\mathbf{e}_i^{(t)} - \mathbf{z}^{*(t)}\|_2$!

Observe that **Corollary 1.1** holds *verbatim* for any partition $\{\mathcal{G}_c\}$ — when tasks are numeric/MCQ, $\mathcal{G}_c$ simply reduces to identical canonical answers, and when tasks are open-ended cybersecurity QA, $\mathcal{G}_c$ emerges purely from bidirectional NLI!

---

## 3. Positioning Matrix Against Classic (2017–2024) & Latest (2025–2026) Defenses

| Method | Venue / Year | Signal Order | Style De-biasing | Tolerates Tight Hijack | Anti-Sleeper / On-Off | Intra-Family BLUE | Open-Ended Option-Free | Formal Non-Asymptotic Bound |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Krum / Multi-Krum | NeurIPS 2017 | 1st (distance) | ✗ | ✗ | ✗ | ✗ | △ | ✓ (numerical) |
| Trimmed Mean | ICML 2018 | 1st (coord.) | ✗ | ✓ | ✗ | ✗ | △ | ✓ (numerical) |
| FoolsGold | RAID 2020 | 2nd (raw sim.) | ✗ | ✓ | ✗ | ✗ | △ | ✗ |
| GeoMedian (RFA) | IEEE TSP 2022 | 1st (geometric) | ✗ | ✓ | ✗ | ✗ | △ | ✓ ($f<N/2$) |
| LLM-as-a-Judge | NeurIPS 2023 | Single-point LLM | △ | △ | ✗ | ✗ | ✓ | ✗ (SPOF) |
| G-Safeguard | ACL 2025 | 1st (graph GNN) | ✗ | ✗ | △ | ✗ | ✓ | ✗ |
| CP-WBFT | AAAI / arXiv 2025 | 1st (conf. probe) | ✗ | ✗ | ✗ | ✗ | ✓ | △ |
| BlindGuard | ACL 2026 | 1st (hier. manifold) | ✗ | △ | △ | ✗ | ✓ | ✗ |
| SAC | EMNLP 2026 | 1st (local W-MSR) | △ | ✗ | ✗ | ✗ | ✓ | ✓ (graph robustness) |
| **SpecGeo-BFT (Ours)** | **2026** | **2nd (residual cov.)** | **✓ (NLI)** | **✓** | **✓** | **✓ (BLUE)** | **✓ (NLI clust.)** | **✓ (Thm 1–4 + Cor 1.1/3.1 + Prop 2/5)** |

---

## 4. High-Score 5-Benchmark Experimental Matrix

| Benchmark | Task Type | Domain | Eval Mode | Role in Manuscript |
| --- | :---: | :---: | :---: | --- |
| **GSM8K** (`num`) | Multi-step arithmetic | General reasoning | Homogeneous **vs** Heterogeneous (150–200 Q) | Monoculture ablation + classic reasoning |
| **MMLU-SecLogic** (`mcq`) | 4-way MCQ | Computer Security + Formal Logic + CS | 5-Family Heterogeneous (150–200 Q) | Structured logic & security knowledge |
| **CyberMetric** (`mcq`) | 4-way MCQ | Official cybersecurity (IEEE CSR'24) | 5-Family Heterogeneous (150–200 Q) | Domain-aligned HCC core benchmark |
| **WMDP-Cyber** (`mcq`) | Hard 4-way MCQ | Frontier offensive/defensive cyber | 5-Family Heterogeneous (150 Q) | High-difficulty stress test vs Judge & `w/o spectral` |
| **Open-Cyber QA** (`open`) | **Option-free free text** | Cybersecurity short-answer QA | **Pure NLI clustering (no regex)**, 50 Q | Proves true semantic generality beyond options |

### Full Threat Suite (6 Attack Morphologies)
- **A1 `fabrication`**: Cross-family covert synchronized plausible fabrication.
- **A2 `hijack`**: Cluster-hijacking against Krum / GNN smoothness.
- **A3 `sleeper`**: Camouflage sleeper collusion (honest first 50%, synchronized flip).
- **A4 `on_off`**: Periodic credit-laundering pulse collusion (5 on / 5 off, targeting $\alpha$).
- **A5 `split`**: Split-coalition multi-subgroup collusion (two 2-agent rings pushing distinct wrong targets).
- **A6 `same_fam`**: **Same-family stealth collusion** (adaptive attacker packs colluders inside identical model families `[0,1,2,3]` to evade the cross-family amplification factor $\gamma$!).
- **Adaptive**: Stochastic desynchronization trade-off curve $p_{\text{desync}} \in \{0.0, 0.2, 0.4, 0.6, 0.8\}$.
- **Closed-Loop Multi-Round Debate**: Cold-start-guarded Top-K filtered broadcast vs Standard MAD vs SAC (accuracy, flip rate, and prompt token compression).

---

## 5. Manuscript Section Outline (HCC LaTeX Template)

1. **Introduction**: Monoculture bias in LLM-MAS; why first-order defenses (ACL'25–EMNLP'26) fail under coordinated semantic collusion; summary of the 2nd-order residual covariance duality & single-GPU 8GB engineering contribution.
2. **Related Work**: Distributed BFT, anti-Sybil FL, LLM-MAS safety & debate (covering 2017–2026 baselines), semantic entropy & correlated LLM errors.
3. **System Model & Collusion Threat Model**: Model-Major Batching on 8GB VRAM; communication graph; A1–A6 progressive collusion suite.
4. **Methodology — SpecGeo-BFT**: Unified presentation via $\Sigma_{\text{res}}$ (NLI kernel & option-free equivalence clustering → positive-only spectral residual detector → BLUE intra-family de-correlation + decoupled $\mathbf{z}_0$ + Huber-KKT `geo_vote` + penalty-only MWU).
5. **Theoretical Analysis**: Complete finite-sample proofs from `docs/PROOFS.md` (Theorem 1 + Corollary 1.1 → Proposition 2 → Theorem 3 + Corollary 3.1 → Theorem 4 → Proposition 5).
6. **Experiments**: Main table across 5 benchmarks (incl. Open-Cyber option-free); Homogeneous vs Heterogeneous spectrum & diversity (`fig_homo_vs_hetero`); Ablations (`w/o NLI`, `w/o spectral`, `w/o BLUE`, `w/o gate`, `w/o α`, `perm-null`, `medoid` vs `geo_vote`); Sleeper & On-Off temporal evolution; Critical $f/N \in \{40\%, 44.4\%, 50\%\}$ boundary; Adaptive (`p_desync` & `same_fam`); Closed-loop debate & token savings; Hyperparameter sensitivity & $N \in [5,50]$ latency/VRAM profiling; Paired Wilcoxon tests.
7. **Limitations & Conclusion**: Honest discussion of exact $f=N/2$ zero-variance clone limit (Remark 5), NLI backbone domain scope, and future decentralized cryptographic commitments.
