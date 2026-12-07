# SpecGeo-BFT — 改进后的方法与理论说明（v1）

本文件记录相对原始方案的**修正与改进**，及其对应的近期顶会/顶刊依据。全部改进均已在代码中实现，并通过消融实验验证。

## 0. 近期相关工作定位（写论文 Related Work 用）

| 方向 | 代表工作 | 与本方案关系 |
|---|---|---|
| 辩论 vs 投票 | *Debate or Vote: Which Yields Better Decisions in Multi-Agent LLMs?* (NeurIPS 2025) | 支持把防御放在**每轮聚合/广播过滤**上，而非指望辩论自我纠错 |
| MAS 拓扑安全 (2025) | **G-Safeguard** (Wang, Zhang et al., **ACL 2025**, arXiv:2502.11127) | **已纳入基线**：发言图 GNN 异常检测 + 边剪枝，属于单节点一阶异常检测，面对高密合谋簇易漏检 |
| MAS 无监督安全 (2026) | **BlindGuard** (Miao, Liu, Pan, Wang et al., **ACL 2026**, arXiv:2508.08127) | **已纳入基线**：无监督三层级编码器（个体+邻域+全局）+ 方向性噪声对比异常检测 |
| LLM-MAS 拜占庭容错 (2025) | **CP-WBFT** (Zheng et al., **arXiv:2511.10400 / AAAI**, 2025) | **已纳入基线**：基于置信度探针的加权 BFT；易受“逻辑自洽的高置信伪造”欺骗 |
| LLM-MAS 拜占庭容错 (2026) | **SAC** (Lee, Yun, Panagou, Karimireddy, **EMNLP 2026**, arXiv:2605.09076) | **已纳入基线**：去中心化接收端自锚定 + W-MSR 截尾过滤；无跨任务谱记忆，高比例合谋下易被拉偏 |
| 联邦学习抗女巫 (经典) | **FoolsGold** (Fung et al., **RAID 2020**) | **已纳入基线**：历史更新余弦相似度降权；直接惩罚相似性会误伤诚实共识 |
| 经典分布式 BFT | **Krum / Multi-Krum** (NeurIPS 2017)、**TrimmedMean** (ICML 2018)、**GeoMedian/RFA** (IEEE TSP 2022) | **已纳入基线** & 命题 1 理论基础 |
| 语义等价 & 相关错误 | Semantic Entropy (Nature 2024)；*Correlated Errors in LLMs* (ICML 2025) | 模块一 NLI 表示来源；说明诚实残差存在相关性，因此 $\tau_{\text{noise}}$ 必须数据自适应 |

## 1. 模块一修正：推理→结论交叉蕴含

原方案对两段完整文本做双向 NLI，长文本 × 长文本超出小 NLI 模型能力且 O(N²) 昂贵。改为：

$$S_{ij}=\tfrac12\big[(P_e-P_c)(R_i\Rightarrow C_j)+(P_e-P_c)(R_j\Rightarrow C_i)\big]$$

$R_i$ 为节点 $i$ 的尾部结论推导段（取最后两非空行，避免长 CoT 稀释小 NLI 模型的注意力；实测完整长文输入会导致 DeBERTa-v3-small 频繁输出 Neutral，而尾部推导段使正负蕴含清晰分离到 $+0.99$ / $-0.99$），$C_j$ 为规范化结论句：数值题为 `"The final answer is a_j."`，**多选题（MMLU / CyberMetric）为拼接完整选项语义的 `"The final answer is a_j: <option text>."`**（避免仅匹配裸字母）。含义：“$i$ 的推理是否支持 $j$ 的结论”。由于 $C_j$ 只依赖答案值，每题只需 $|\text{pool}|\times|\text{distinct answers}|$ 次 NLI。

**家族去偏**：原方案按题内家族均值去偏——当每个家族只有 2 个实例时，这会把两者变成对跖点（信息全毁）。改为**在线跨任务的家族滑动均值**。

表示维度固定为 $N + d$（立场行按节点索引），保证跨任务残差可比。

## 2. 模块二修正：残差谱检测

### 2.1 窗口池化相关 + 单侧正向跨家族放大
原式对每题余弦再平均：诚实节点残差近 0 时余弦是纯噪声（±1 随机）；且双向乘以 $(1+\gamma)$ 会连带放大负向反相关（节点分歧），虚高 MAD 噪声阈值。改为先算原始池化相关 $R^{\text{raw}}_{ij}\in[-1,1]$，**仅对正向跨家族同步项放大**：
$$R^{\text{raw}}_{ij}=\frac{\sum_q\langle u_{iq},u_{jq}\rangle}{\sqrt{\sum_q\|u_{iq}\|^2\sum_q\|u_{jq}\|^2}+\varepsilon},\qquad R_{ij}=R^{\text{raw}}_{ij}+\gamma\,\mathbb I[m(i)\neq m(j)]\,\max(0, R^{\text{raw}}_{ij}),\quad R_{ii}=0$$
小残差节点自动获得小权重，且负向分歧不被扭曲。

### 2.2 嫌疑度映射 bug 修正
原式 $c_i=\sigma(\cdot)$，无合谋时参数为 0 → $\sigma(0)=0.5$，**所有节点在干净场景下被打五折**。改为
$$c_i=1-\exp\!\Big(-\beta\,\kappa_i\sum_{k:\lambda_k>\tau}(\lambda_k-\tau)\,v_{k,i}^2\Big)$$
无尖峰时 $c_i=0$；多尖峰求和可处理多个合谋子群；$\kappa_i=\mathrm{clip}\big(\bar{\|u_i\|}/\mathrm{med}_j\bar{\|u_j\|}-1,\,0,\,1\big)$ 为**超中位数偏离门控**（合谋 = 同步 **且** 显著偏离稳健中心），在诚实占多数时几乎完全消除诚实节点误报。

### 2.3 阈值 $\tau_{\text{noise}}$：鲁棒随机矩阵零假设（无需标定集）
- 去除共模：减去非对角元中位数；
- 噪声尺度：非对角元 MAD（对小规模合谋块稳健，崩溃点 50%）；
- $\tau=\hat\sigma\cdot q_{0.95}\big(\lambda_{\max}(\mathrm{GOE}_N)\big)$，有限 $N$ 分位数由蒙特卡洛精确给出。

> [!IMPORTANT]
> 我们最初考虑了"任务置换零假设"（逐节点打乱窗口内任务顺序）。分析发现它**对任务不变的合谋方向失明**：合谋者每题的立场残差方向都是"支持 B、反对 H"，置换不会破坏这种相关。该版本保留为消融项 `perm-null`，用来实证说明这一点（可写成论文中的一个 insight）。

## 3. 模块三修正：解耦预中心 + BLUE 家族去冗余 + KKT 等价类解码 + 只罚声誉

1. **残差预中心与历史声誉解耦**：计算残差 $u_{i,q}=e_{i,q}-\bar z_q$ 时，$\bar z_q$ 使用**无权几何中位数**（而非历史 $\pi$-加权中位数）。只要 $f<N/2$，潜伏节点即使在诚实期积累了相对更高的历史声誉，也绝不可能劫持残差参考系导致谱检测反转。
2. **Gauss–Markov BLUE 同家族去冗余加权（零超参）**：隔离跨家族合谋者后，剩余诚实节点在不同模型家族间往往不再均衡（如 4 个家族各剩 1 个，第 5 个家族剩 2 个高度正相关的同源副本），直接等权会造成同源错误双倍计票。按块等相关协方差矩阵的精确逆方差行和（Kish 有效样本量，见 `PROOFS.md` Proposition 5）对 $\tilde w_i=\pi_i(1-c_i)$ 去冗余：
   $$w_i \propto \frac{\tilde w_i}{1 + \sum_{j\neq i,\,m(j)=m(i)} \min(1, \tilde w_j/\tilde w_i)\max(0, R^{\text{raw}}_{ij})}$$
   在同构池（$M=1$）下严格退化为恒等变换。
3. **KKT / IRLS 几何中位数等价类解码（`geo_vote`）**：利用 Huber 平滑几何中位数的一阶最优性条件 $\mathbf z^*=\sum_i \tilde\alpha_i \mathbf e_i$，以 $\tilde\alpha_i \propto w_i / \sqrt{\|\mathbf e_i-\mathbf z^*\|_2^2 + \sigma_z^2}$（$\sigma_z=\max(\mathrm{med}_j d_j, 0.25 B_e)$）对语义等价类累加投票，兼顾多家族诚实簇的**群体质量**与几何中位数的**单轮抗离群距离抑制**（消除单点 `medoid` 在异构风格方差下的抖动，见 Corollary 1.1）。
4. **只罚不奖（penalty-only）+ 有界原始距离**：
$$\log\pi_i^{(t+1)}=(1-\alpha)\log\pi_i^{(t)}-\eta_1 \|e_i^{(t)}-z^{*(t)}\|_2-\eta_2 c_i^{(t)}$$
由于嵌入表示 $e_i$ 范数已有界，直接使用原始欧氏距离避免 `dist / median(dist)` 除零放大；$\log\pi\le 0$ 恒成立使潜伏者无法囤积无限信用护盾；遗忘率 $\alpha$ 让偶发失误的诚实节点几何速率恢复。

## 4. 理论命题（完整非渐近证明见 `docs/PROOFS.md`）

为回应高置信期刊对有限样本严谨性的要求，完整推导已移至独立证明文档 **[PROOFS.md](./PROOFS.md)**，并通过 `tests/verify_proofs.py` 数值核验全部常数与边界：
- **Theorem 1（加权几何中位数容错偏差界）**：$W_{\mathcal B}\le \frac12-\delta \implies \|z^*-z_{\mathcal H}\|_2 \le \frac{1+2\delta}{2\delta}\bar\sigma_{\mathcal H}$（$\bar\sigma_{\mathcal H}$ 为诚实加权 MAD，对抗任意极端或紧聚簇恶意向量）。
- **Proposition 2（解耦预中心非反转保证）**：证明无权几何中位数 $\bar z_q$ 对历史声誉 $\pi^{(t)}$ 无条件免疫（消除潜伏者翻转残差参考系的反馈反转），并给出超中位数偏离门控 $\kappa_i=1$ 的精确激活条件。
- **Theorem 3（有限样本非渐近谱合谋可检测性）**：放弃 $N\to\infty$ 的渐近 BBP 与诚实独立假设，显式建模块微扰矩阵 $R = \mathrm{diag}(R_{\text{sig}}, R_{\mathcal H}) + E$（允许诚实同家族相关 $\rho_{\text{same}}$ 与跨家族相关 $\rho_{\text{diff}} < \rho_{\text{same}}$），用 **Perron–Frobenius + Weyl + 自包含 Davis–Kahan + Matrix Bernstein** 严格证明异构模型池与跨家族因子 $\gamma$ 如何扩大谱间隙 $g_0$。
- **Corollary 3.1（端到端闭环耦合界）**：将 Theorem 3 的特征向量集中度直接代入权重公式 $w_i \propto \pi_i(1-c_i)$，给出保证满足 Theorem 1 前置条件 $W_{\mathcal B} \le \frac12 - \delta$ 的显式 $\beta$ 下界。
- **Theorem 4（变色龙潜伏与周期性 On-Off 洗白动态破坏界）**：证明无信用囤积上界、单次切换潜伏的对数级累计破坏界 $O(\ln T)$，以及周期性 On-Off 攻击所需的最小诚实洗白轮数 $k_{\text{off}} = \Omega(\frac{1-\alpha}{\alpha}\ln\frac{\Delta p}{2\alpha\tau})$，给出 $\alpha \in [1/W, 3/W]$ 的显式安全配比。

## 5. 实验协议修正 & 基线透明声明
- 稳健基线（Krum / Multi-Krum / TrimmedMean / SAC）使用**设计容忍上限** $f_{\text{assumed}}$，而非真值 $f$。
- 为在零额外标签与黑盒量化推理下公平对比，`G-Safeguard* (ACL'25)` 与 `CP-WBFT* (2025)` 为忠实适配版本；同时增设**有标签跨攻击监督版 `G-Safeguard-Sup (ACL'25)`**（在 30% `fabrication` 发言图上监督训练，零样本评测未知的 `hijack` / `sleeper` / `on_off`）。
- 除主网格与消融外，新增：**A4 周期性 On-Off 潜伏攻击**、**临界 44.4% / 50.0% 占比压力测试**、**争议难题子集（Hard subset）**、**Sleeper 切换后前 10 轮恢复延迟**、**配对 Wilcoxon 显著性检验**、**单变量超参敏感性**与 **$N\in[5,50]$ 计算开销扩展测试**。
- 超参数全部在实验前固定（`configs/experiment.yaml`），每个条件跑 5 组随机题序，报告均值±标准差。


### Revision 5 — Pure 2nd-Order Signed-Lobe Orientation & Positive-Only Common-Mode Removal
- **Motivating observation**: On low-accuracy 4-way MCQ benchmarks (`WMDP-Cyber`, honest single-agent accuracy 34.9%; `MMLU-SecLogic`, 56.1%), 4 tight cluster-hijack clones plus accidental honest matches on the same 1-of-3 distractor can reach effective count `f + f_acc >= N/2`, transiently pulling the unweighted preliminary center `z_0` toward the clone cluster. Because the legacy 1st-order distance gate `clip(dev / med(dev) - 1, 0, 1)` relies on magnitude distance from `z_0`, it inverted under `z_0`-capture (`WMDP hijack f=4`: `1.7% / 98.0% ASR`, `AUROC = 0.178`). Simultaneously, for `f = 4, N = 10`, strictly more than half of off-diagonal pairs (`f(N-f) = 24 > 22.5`) lie in the negative cross-block `B x H`, making `median(off(R)) < 0`; subtracting a negative median injected a spurious positive rank-1 mode `+|med|(11^T - I)` producing an artificial second eigenvalue spike.
- **Zero-parameter mathematical fix** ([spectral_detector.py](file:///e:/拜占庭/SpecGeo-BFT/core/spectral_detector.py), proved in **Lemma 3.1** of [PROOFS.md](file:///e:/拜占庭/SpecGeo-BFT/docs/PROOFS.md)):
  1. Remove only **positive** common-mode drift: `R_c = R - max(0, median(off(R)))`.
  2. Resolve the eigenvector sign ambiguity `±v_k` strictly in 2nd-order covariance space via normalized pairwise internal lobe coherence `rho_bar(v_k^+)` vs `rho_bar(v_k^-)`, weighted by relative excess coherence margin `(hi - max(lo, 0)) / hi`.
- The legacy 1st-order distance gate is preserved as an explicit ablation row (`1st-order dev gate`) across all 6 benchmark pools.
