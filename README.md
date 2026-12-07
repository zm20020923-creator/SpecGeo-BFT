# SpecGeo-BFT

**Covariance-Aware Semantic Byzantine Fault-Tolerant Consensus for Heterogeneous Open-Source Multi-Agent LLMs**

- **Author:** Meng Zhang (`zhangm023@gs.zzu.edu.cn`)
- **Affiliation:** School of Cyber Science and Engineering, Zhengzhou University, Zhengzhou, Henan, 450001, China
- **Target Journal:** *Computers & Security* (Elsevier, Full Length Article)
- **License:** MIT (`LICENSE`)

![SpecGeo-BFT Architecture](figures/fig1_architecture.png)

## Overview

**SpecGeo-BFT** is a label-free, covariance-aware semantic Byzantine fault-tolerant consensus protocol for heterogeneous open-source LLM multi-agent systems, reproducible on a **single 8 GB consumer GPU** (NVIDIA RTX 4060 Laptop GPU) via Model-Major Batching.

All mechanisms derive from the second-order residual covariance decomposition:

$$\Sigma_{\mathrm{res}} = \Sigma_{\mathrm{byz}} + \Sigma_{\mathrm{fam}} + \Sigma_{\mathrm{noise}}$$

organized into three macro-blocks:
1. **Block I (`-> C1`):** Tail-conclusion bidirectional NLI stance projection (`nli-deberta-v3-small`) with online family-mean debiasing (`bge-small-en-v1.5`) and option-free average-linkage semantic equivalence clustering (zero regex on open-ended QA).
2. **Block II (`-> C2`):** Decoupled unweighted geometric-median residual window, positive-only cross-family amplification ($+\gamma$), positive-shift finite-$N$ GOE null thresholding ($m_+ = \max(0, \mathrm{med}(R))$), and zero-parameter second-order signed-lobe coherence orientation (defeating first-order distance-gate inversion under $\mathbf{z}_0$-capture).
3. **Block III (`-> C3`):** Zero-parameter Gauss–Markov BLUE intra-family re-weighting, weighted geometric median with Huber-KKT equivalence-class decoding (`geo_vote`), and penalty-only multiplicative weights (MWU) reputation with forgetting ($\alpha = 0.15$).

## Headline Results (5 Benchmarks, 6 Pools, 800 Tasks, 26,553 Generations)

Evaluated across 5 random task permutations against 11 classic and 2025–2026 baselines (`Majority Vote`, `Krum`, `Multi-Krum`, `Trimmed Mean`, `GeoMedian`, `FoolsGold`, `G-Safeguard`, `G-Safeguard-Sup`, `CP-WBFT`, `BlindGuard`, `SAC`) plus single-point `LLM-as-a-Judge` (`Qwen2.5-7B`):

| Metric | SpecGeo-BFT | Oracle (Honest MV) | Gain vs. 11 Baselines (Min / Mean / Max) |
| :--- | :---: | :---: | :---: |
| **All 120 attacked conditions** ($f/N \in [0.1, 0.4]$) | **71.18%** / **7.47%** ASR | 71.54% / 6.24% | +3.34 / +8.32 / +30.23 pp Acc |
| **Severe collusion $f=4$** (30 conditions, 40% Byz.) | **71.57%** / **7.72%** ASR | 72.13% / 5.98% | +8.63 / +13.68 / +30.44 pp Acc (`-9.43` to `-28.22` pp ASR) |
| **Hard / contested subset ($f=4$)** | **62.23%** / **8.59%** ASR | 63.06% / 7.22% | +12.00 pp over #2 (`G-Safeguard`, 50.23%) |
| **Holm–Bonferroni paired Wilcoxon ($f=4$, 330 pairs)** | **244/330 Acc**, **289/330 ASR** wins | — | **0/330** significant losses ($p < 0.05$) |
| **CyberMetric 3-round debate ($f=4$ fab)** | **86.7%** / **6.7%** ASR | — | +16.7 pp vs. MAD, +26.7 pp vs. SAC, **−47.1%** R2 tokens |
| **CPU aggregation latency ($N=10$)** | **0.63–0.86 ms/task** | — | >4,200× faster than neural judge; peak VRAM **< 7.2 GB** |

## Repository Structure

```text
.
├── core/                         # NLI projector, spectral detector, BLUE & geo_vote, scheduler
├── baselines/                    # Classical/FL & 2025–2026 LLM-MAS baselines
├── configs/                      # Model pool, attack suite (A1–A6), and experiment YAML configs
├── docs/                         # Formal self-contained proofs (PROOFS.md), method notes
├── tests/                        # Numerical proof verification & synthetic stream tests
├── results/                      # Run-level CSV/JSON metrics & summaries for all 6 pools
├── analysis/                     # Holm–Bonferroni Wilcoxon CSV, summary JSON, plotting scripts
├── figures/                      # Publication-grade 320-DPI PNG figures (fig1–fig8)
├── collect.py / featurize.py / run_experiments.py / debate.py / judge.py / compare_all.py
├── run_top_tier_200.ps1          # Deterministic end-to-end pipeline script
├── requirements.txt              # Python dependencies
└── supplementary_manifest.json   # SHA-256 checksums (zero __pycache__ / .pyc)
```

## Quick Verification (No LLM Download Required)

```bash
pip install -r requirements.txt
python tests/verify_proofs.py      # Numerical verification of Theorems 1–3, Lemma 1, Corollaries 1–2, Propositions 1–2
python tests/test_synthetic.py     # Tight cluster-hijack & clean stream unit tests
python analysis/compute_cose_stats.py
```

## Local Open-Source Models & Single-GPU Setup

Executed sequentially under Ollama (`OLLAMA_MAX_LOADED_MODELS=1`, `num_ctx=4096`, Q4_K_M quantization):
- `qwen2.5:7b`, `llama3.1:8b`, `mistral:7b-instruct-v0.3-q4_K_M`, `deepseek-r1:7b`, `phi3.5:3.8b`
- Encoders (Hugging Face): `cross-encoder/nli-deberta-v3-small`, `BAAI/bge-small-en-v1.5`

> *Tip:* For multi-round debate with full multi-head attention `phi3.5:3.8b` on 8 GB VRAM, set `OLLAMA_NUM_PARALLEL=2`.

*Note on raw caches:* Large intermediate raw-generation caches (`cache/generations.jsonl`, feature `.pkl` files) are omitted from git tracking and can be regenerated deterministically via `collect.py` and `featurize.py` (or provided upon request).
