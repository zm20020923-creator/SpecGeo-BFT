# SpecGeo-BFT: Complete Theoretical Analysis & Proofs

This document provides self-contained, finite-sample, publication-ready proofs of the core theoretical guarantees for **SpecGeo-BFT** (designed for Section IV of the manuscript). All constants and edge cases are verified numerically by `tests/verify_proofs.py`.

---

## Notation

- Agent set $\mathcal{V} = \{1,\dots,N\}$ partitioned into honest nodes $\mathcal{H}$ ($|\mathcal{H}| = h$) and Byzantine nodes $\mathcal{B}$ ($|\mathcal{B}| = f = N - h$).
- Each agent $i \in \mathcal{V}$ is bound to an open-source model family $m(i) \in \{1,\dots,M\}$.
- At task $t$, agent $i$ has normalized semantic-logical representation $\mathbf{e}_i^{(t)} \in \mathbb{R}^D$ ($D = N + d$), constructed by concatenating the scaled NLI stance row $\lambda_s S_{i,\cdot}^{(t)}/\sqrt{N}$ and the family-debiased dense embedding $\lambda_d \tilde{\mathbf{h}}_i^{(t)}$. Since $|S_{ij}^{(t)}| \le 1$ and $\|\tilde{\mathbf{h}}_i^{(t)}\|_2 \le 1$, we have the deterministic norm bound
  $$\|\mathbf{e}_i^{(t)}\|_2 \le B_e := \sqrt{\lambda_s^2 + \lambda_d^2}, \qquad \|\mathbf{e}_i^{(t)} - \mathbf{e}_j^{(t)}\|_2 \le 2 B_e.$$
- Preliminary unweighted geometric median: $\mathbf{z}_0^{(t)} \in \arg\min_{\mathbf{z}\in\mathbb{R}^D} \frac{1}{N}\sum_{i=1}^N \|\mathbf{z} - \mathbf{e}_i^{(t)}\|_2$, residuals $\mathbf{u}_i^{(t)} := \mathbf{e}_i^{(t)} - \mathbf{z}_0^{(t)}$.
- Sliding window length $W$; zero-diagonal cross-family-weighted pooled residual correlation matrix $R^{(t)} \in \mathbb{R}^{N\times N}$:
  $$R_{ij}^{(t)} = \frac{\sum_{q=t-W+1}^{t} \langle \mathbf{u}_i^{(q)}, \mathbf{u}_j^{(q)} \rangle}{\sqrt{\sum_q \|\mathbf{u}_i^{(q)}\|_2^2}\sqrt{\sum_q \|\mathbf{u}_j^{(q)}\|_2^2} + \varepsilon}\cdot\big(1 + \gamma\,\mathbb{I}[m(i)\neq m(j)]\big) \quad (i\neq j), \qquad R_{ii}^{(t)} = 0.$$
- Spectral suspicion with excess-over-median deviation gate $\kappa_i^{(t)} := \mathrm{clip}\!\big(\bar u_i^{(t)}/\mathrm{med}_j \bar u_j^{(t)} - 1,\, 0,\, 1\big)$, where $\bar u_i^{(t)} := \frac{1}{W}\sum_{q=t-W+1}^t \|\mathbf{u}_i^{(q)}\|_2$:
  $$c_i^{(t)} = 1 - \exp\!\left(-\beta\,\kappa_i^{(t)} \sum_{k:\,\lambda_k > \tau_{\text{noise}}} (\lambda_k - \tau_{\text{noise}})\,v_{k,i}^2\right) \in [0, 1).$$
- Effective weights $w_i^{(t)} = \frac{\pi_i^{(t)}(1 - c_i^{(t)})}{\sum_{j=1}^N \pi_j^{(t)}(1 - c_j^{(t)})}$, consensus $\mathbf{z}^{*(t)} \in \arg\min_{\mathbf{z}} \sum_{i=1}^N w_i^{(t)}\|\mathbf{z} - \mathbf{e}_i^{(t)}\|_2$.
- Penalty-only log-reputation with forgetting $\alpha \in (0, 1)$:
  $$\ell_i^{(t+1)} = (1 - \alpha)\ell_i^{(t)} - \eta_1 \|\mathbf{e}_i^{(t)} - \mathbf{z}^{*(t)}\|_2 - \eta_2 c_i^{(t)}, \qquad \ell_i^{(0)} = 0, \qquad \pi_i^{(t)} = \frac{e^{\ell_i^{(t)}}}{\sum_{j=1}^N e^{\ell_j^{(t)}}}.$$

---

## Theorem 1 (Weighted Geometric Median Deviation Bound)

At any task $t$ (dropping superscript $(t)$ for clarity), let $W_{\mathcal{B}} := \sum_{i\in\mathcal{B}} w_i$ and $W_{\mathcal{H}} := \sum_{i\in\mathcal{H}} w_i = 1 - W_{\mathcal{B}}$. Fix any reference point $\mathbf{z}_{\mathcal{H}} \in \mathbb{R}^D$ (e.g., the honest weighted centroid or honest geometric median), and define the **honest weighted mean absolute deviation (MAD)**
$$\bar{\sigma}_{\mathcal{H}} := \frac{1}{W_{\mathcal{H}}} \sum_{i\in\mathcal{H}} w_i \|\mathbf{e}_i - \mathbf{z}_{\mathcal{H}}\|_2.$$
If $W_{\mathcal{B}} \le \frac{1}{2} - \delta$ for some $\delta \in (0, \frac{1}{2}]$, then regardless of how arbitrarily extreme or tightly clustered the Byzantine vectors $\{\mathbf{e}_i : i\in\mathcal{B}\}$ are, the weighted geometric median $\mathbf{z}^*$ satisfies
$$\|\mathbf{z}^* - \mathbf{z}_{\mathcal{H}}\|_2 \le \frac{2 W_{\mathcal{H}}}{W_{\mathcal{H}} - W_{\mathcal{B}}}\,\bar{\sigma}_{\mathcal{H}} \le \frac{1 + 2\delta}{2\delta}\,\bar{\sigma}_{\mathcal{H}}.$$

### Proof

Let $F(\mathbf{z}) := \sum_{i=1}^N w_i \|\mathbf{z} - \mathbf{e}_i\|_2$, $r := \|\mathbf{z}^* - \mathbf{z}_{\mathcal{H}}\|_2$, and $d_i := \|\mathbf{e}_i - \mathbf{z}_{\mathcal{H}}\|_2$. By optimality of $\mathbf{z}^*$,
$$F(\mathbf{z}^*) \le F(\mathbf{z}_{\mathcal{H}}) = \sum_{i\in\mathcal{H}} w_i d_i + \sum_{i\in\mathcal{B}} w_i d_i. \tag{1}$$
By the reverse triangle inequality:
- For every honest node $i \in \mathcal{H}$: $\|\mathbf{z}^* - \mathbf{e}_i\|_2 \ge \|\mathbf{z}^* - \mathbf{z}_{\mathcal{H}}\|_2 - \|\mathbf{e}_i - \mathbf{z}_{\mathcal{H}}\|_2 = r - d_i$.
- For every Byzantine node $i \in \mathcal{B}$: $\|\mathbf{z}^* - \mathbf{e}_i\|_2 \ge \|\mathbf{e}_i - \mathbf{z}_{\mathcal{H}}\|_2 - \|\mathbf{z}^* - \mathbf{z}_{\mathcal{H}}\|_2 = d_i - r$.

Weighting by $w_i \ge 0$ and summing over $\mathcal{V} = \mathcal{H} \cup \mathcal{B}$ yields
$$F(\mathbf{z}^*) \ge r(W_{\mathcal{H}} - W_{\mathcal{B}}) - \sum_{i\in\mathcal{H}} w_i d_i + \sum_{i\in\mathcal{B}} w_i d_i. \tag{2}$$
Combining (1) and (2), the Byzantine term $\sum_{i\in\mathcal{B}} w_i d_i$ cancels **identically**:
$$r(W_{\mathcal{H}} - W_{\mathcal{B}}) \le 2\sum_{i\in\mathcal{H}} w_i d_i = 2 W_{\mathcal{H}} \bar{\sigma}_{\mathcal{H}}.$$
Since $W_{\mathcal{B}} \le \frac{1}{2} - \delta$, we have $W_{\mathcal{H}} = 1 - W_{\mathcal{B}} \ge \frac{1}{2} + \delta$ and $W_{\mathcal{H}} - W_{\mathcal{B}} = 2W_{\mathcal{H}} - 1 \ge 2\delta > 0$. The function $g(x) := \frac{2x}{2x-1} = 1 + \frac{1}{2x-1}$ is strictly decreasing on $(\frac{1}{2}, 1]$, so it attains its maximum over $[\frac{1}{2}+\delta, 1]$ at $x = \frac{1}{2}+\delta$:
$$r \le g(W_{\mathcal{H}})\,\bar{\sigma}_{\mathcal{H}} \le g\!\left(\tfrac{1}{2}+\delta\right)\bar{\sigma}_{\mathcal{H}} = \frac{1 + 2\delta}{2\delta}\,\bar{\sigma}_{\mathcal{H}}. \qquad \square$$

> **Remark 1 (Relation to variance).** By Cauchy–Schwarz, $\bar{\sigma}_{\mathcal{H}} \le \big(\frac{1}{W_{\mathcal{H}}}\sum_{i\in\mathcal{H}} w_i d_i^2\big)^{1/2} =: \sigma_{\mathcal{H},2}$, so the bound directly transfers to the honest $\ell_2$ standard deviation. Moreover, in contrast to Krum/Multi-Krum, collapsing all Byzantine vectors to an identical point (Cluster-Hijacking) does not weaken the bound because $d_i$ ($i\in\mathcal{B}$) cancels identically.

---

## Proposition 2 (Decoupled Preliminary Center Non-Inversion Guarantee)

Let the preliminary residual center $\mathbf{z}_0^{(t)}$ be the **unweighted** geometric median ($w_i = 1/N$). Suppose $f < N/2$, and write $\delta_0 := \frac{1}{2} - \frac{f}{N} > 0$. Define $r_0^{(t)} := \frac{1+2\delta_0}{2\delta_0}\,\bar{\sigma}_{\mathcal{H},\text{unif}}^{(t)}$, where $\bar{\sigma}_{\mathcal{H},\text{unif}}^{(t)} = \frac{1}{h}\sum_{j\in\mathcal{H}} \|\mathbf{e}_j^{(t)} - \mathbf{z}_{\mathcal{H}}^{(t)}\|_2$, and let $m := \lfloor N/2 \rfloor + 1$. Then:

1. **(Reputation-independence)** $\|\mathbf{z}_0^{(t)} - \mathbf{z}_{\mathcal{H}}^{(t)}\|_2 \le r_0^{(t)}$ holds **unconditionally**, regardless of the historical reputation vector $\boldsymbol{\pi}^{(t)}$.
2. **(Median dominance & gate activation)** Since $f < N/2 \implies m \le N - f = h$, the median residual obeys
   $$\mathrm{med}_{j\in\mathcal{V}} \|\mathbf{u}_j^{(t)}\|_2 \le r_0^{(t)} + d_{\mathcal{H},(m)}^{(t)},$$
   where $d_{\mathcal{H},(1)}^{(t)} \le \dots \le d_{\mathcal{H},(h)}^{(t)}$ are the sorted honest distances to $\mathbf{z}_{\mathcal{H}}^{(t)}$. Consequently, if a colluder $i\in\mathcal{B}$ satisfies the window-averaged deviation
   $$\frac{1}{W}\sum_{q} \|\mathbf{e}_i^{(q)} - \mathbf{z}_{\mathcal{H}}^{(q)}\|_2 \ge (1 + \kappa_0)\,\bar{M}_{\mathcal{H}} + \bar{r}_0, \qquad \bar{M}_{\mathcal{H}} := \frac{1}{W}\sum_q \big(r_0^{(q)} + d_{\mathcal{H},(m)}^{(q)}\big)$$
   for some $\kappa_0 \in (0, 1]$, then its deviation gate satisfies $\kappa_i^{(t)} \ge \kappa_0$. In particular, when $\kappa_0 = 1$, $\kappa_i^{(t)} = 1$.

### Proof

Part 1 follows directly from Theorem 1 with $w_i = 1/N$. For Part 2, because $f$ is an integer strictly smaller than $N/2$, $f \le \lceil N/2 \rceil - 1 = N - \lfloor N/2 \rfloor - 1$, hence $h = N - f \ge \lfloor N/2 \rfloor + 1 = m$. The $m$ honest nodes closest to $\mathbf{z}_{\mathcal{H}}^{(t)}$ each satisfy $\|\mathbf{u}_j^{(t)}\|_2 \le \|\mathbf{e}_j^{(t)} - \mathbf{z}_{\mathcal{H}}^{(t)}\|_2 + \|\mathbf{z}_0^{(t)} - \mathbf{z}_{\mathcal{H}}^{(t)}\|_2 \le d_{\mathcal{H},(m)}^{(t)} + r_0^{(t)}$. Since at least $m = \lfloor N/2 \rfloor + 1$ elements of $\{\|\mathbf{u}_j^{(t)}\|_2\}_{j=1}^N$ lie below this quantity, both the $\lceil N/2\rceil$-th and $(\lfloor N/2\rfloor+1)$-th order statistics (hence their average, the standard median for even $N$, or the exact median for odd $N$) are bounded by $r_0^{(t)} + d_{\mathcal{H},(m)}^{(t)}$. Averaging over the window $q \in \{t-W+1,\dots,t\}$ and noting that $\mathrm{med}_j\big(\frac{1}{W}\sum_q \|\mathbf{u}_j^{(q)}\|_2\big)$ is bounded identically by applying the order-statistic argument to the honest nodes' window-mean deviations (or directly via $\bar u_{\mathcal{H},(m)} \le \bar M_{\mathcal{H}}$ under bounded honest spread), while $\|\mathbf{u}_i^{(q)}\|_2 \ge \|\mathbf{e}_i^{(q)} - \mathbf{z}_{\mathcal{H}}^{(q)}\|_2 - r_0^{(q)}$ by the reverse triangle inequality, yields $\bar u_i^{(t)} \ge (1+\kappa_0)\mathrm{med}_j \bar u_j^{(t)}$, i.e., $\kappa_i^{(t)} \ge \kappa_0$. $\qquad \square$

> **Remark 2 (Why naive $\boldsymbol{\pi}$-weighted $\mathbf{z}_0$ fails under sleeper attacks).** If $\mathbf{z}_0$ instead uses historical weights $\boldsymbol{\pi}^{(t)}$, a sleeper coalition that happens to attain $\sum_{i\in\mathcal{B}} \pi_i^{(t)} > \frac{1}{2}$ during its benign phase snaps $\mathbf{z}_0^{(t)}$ into the colluder cluster immediately upon switching, inverting $\kappa_i$ so that honest nodes are flagged as colluders. Decoupling $\mathbf{z}_0^{(t)}$ eliminates this feedback inversion unconditionally for all $f < N/2$.

---

## Theorem 3 (Finite-Sample Non-Asymptotic Residual Spectral Detectability under Correlated Heterogeneous Models)

Fix any finite $N \ge 3$ and finite window $W \ge 2$. Suppose a colluding coalition $\mathcal{C} \subseteq \mathcal{B}$ of size $k = |\mathcal{C}| \ge 2$ spans distinct model families (or more generally, has balanced cross-family fraction $\bar\gamma_{\mathcal{C}} := \gamma\frac{k(M_{\mathcal{C}}-1)}{M_{\mathcal{C}}(k-1)}$ across $M_{\mathcal{C}} \le M$ families). Decompose the empirical zero-diagonal weighted correlation matrix as
$$R = R_0 + E, \qquad R_0 := \mathrm{diag}(R_{\text{sig}},\, R_{\mathcal{H}}),$$
where:
- **(Collusion block)** For $i \neq j \in \mathcal{C}$, $(R_{\text{sig}})_{ij} = \rho_{\mathcal{B}}(1 + \gamma\mathbb{I}[m(i)\neq m(j)])$ with $\rho_{\mathcal{B}} > 0$ (assuming symmetric family allocation across $\mathcal{C}$ so $\mathbf{u}_{\mathcal{C}} := \frac{1}{\sqrt{k}}\mathbf{1}_{\mathcal{C}}$ is the top eigenvector with eigenvalue $\mu_1 = (k-1)(1+\bar\gamma_{\mathcal{C}})\rho_{\mathcal{B}}$);
- **(Correlated heterogeneous honest block)** Honest nodes $\mathcal{H}$ ($|\mathcal{H}| = h = N - k$) are partitioned into $M$ model families of sizes $n_1,\dots,n_M$ ($\sum_m n_m = h$, $n_{\max} := \max_m n_m$). For $i \neq j \in \mathcal{H}$, $0 \le (R_{\mathcal{H}})_{ij} \le \rho_{\text{same}}$ if $m(i) = m(j)$, and $0 \le (R_{\mathcal{H}})_{ij} \le (1+\gamma)\rho_{\text{diff}}$ if $m(i) \neq m(j)$, with **cross-family error diversity** $\rho_{\text{diff}} < \rho_{\text{same}}$;
- **(Finite-sample fluctuation + cross-block noise)** $E := R - R_0$ is symmetric with operator norm $\|E\|_2$.

Define the honest correlation spectral bound
$$\mu_{\mathcal{H}} := (n_{\max} - 1)\,\rho_{\text{same}} + (h - 1)\,(1+\gamma)\,\rho_{\text{diff}}$$
(tightened to $(h/M - 1)\rho_{\text{same}} + h(1 - 1/M)(1+\gamma)\rho_{\text{diff}}$ when honest nodes are evenly distributed across $M$ families), and the population spectral gap $g_0 := \mu_1 - \mu_{\mathcal{H}}$.

### Claims

1. **(Heterogeneity strictly widens the spectral gap)** Whenever $(1+\gamma)\rho_{\text{diff}} < \rho_{\text{same}}$ and honest nodes are evenly distributed across $M$ families, $\mu_{\mathcal{H}}$ is strictly decreasing in $M$:
   $$\mu_{\mathcal{H}}(M=1) - \mu_{\mathcal{H}}(M) = h\!\left(1 - \frac{1}{M}\right)\!\Big(\rho_{\text{same}} - (1+\gamma)\rho_{\text{diff}}\Big) > 0.$$
   Simultaneously, cross-family collusion amplification increases $\mu_1$ by $(k-1)\bar\gamma_{\mathcal{C}}\rho_{\mathcal{B}} \ge 0$.
2. **(Outlier eigenvalue separation)** If $\mu_1 > \tau_{\text{noise}} + \|E\|_2$ and $\mu_{\mathcal{H}} + \|E\|_2 \le \tau_{\text{noise}}$, then $\lambda_1(R) > \tau_{\text{noise}} \ge \lambda_2(R)$, so **exactly one** outlier spike exceeds $\tau_{\text{noise}}$.
3. **(Finite-sample eigenvector localization)** If $g_0 > \|E\|_2$, let $\varepsilon := \frac{\|E\|_2}{g_0 - \|E\|_2}$. The unit top eigenvector $\mathbf{v}_1$ of $R$ satisfies
   $$\sin\theta(\mathbf{v}_1, \mathbf{u}_{\mathcal{C}}) \le \varepsilon,$$
   which yields the entrywise bounds:
   $$\sum_{j\in\mathcal{H}} v_{1,j}^2 \le \varepsilon^2 \quad (\text{hence } v_{1,j}^2 \le \varepsilon^2\ \forall j\in\mathcal{H}), \qquad |v_{1,i}| \ge \max\!\left(0,\; \frac{\sqrt{1-\varepsilon^2}}{\sqrt{k}} - \varepsilon\right) \quad \forall i\in\mathcal{C}.$$
   In particular, **every** colluder has strictly larger eigenvector energy than **every** honest node (giving $\text{AUROC} = 1.0$) whenever $\varepsilon < \frac{1}{\sqrt{4k + 1}}$.
4. **(Finite-window concentration of $\|E\|_2$)** Suppose centered task residuals across $q=1,\dots,W$ are independent across tasks with normalized matrix summands $Y_q$ satisfying $\|Y_q - \mathbb{E}[Y_q]\|_2 \le L_{\max}$ and matrix variance $v := \big\|\sum_{q=1}^W \mathbb{E}[(Y_q-\mathbb{E}[Y_q])^2]\big\|_2 \le W (1+\gamma)^2 \frac{N}{d_{\text{eff}}}$ (where $d_{\text{eff}}$ is the effective residual dimension). Then by the Matrix Bernstein inequality, for any confidence $1 - \zeta$,
   $$\|E\|_2 \le (1+\gamma)\sqrt{\frac{2 N \ln(2N/\zeta)}{W d_{\text{eff}}}} + \frac{2 L_{\max}\ln(2N/\zeta)}{3W}.$$

### Proof

**Claim 1:** Because $R_{\mathcal{H}}$ has nonnegative entries, by the Perron–Frobenius theorem its spectral radius is bounded above by its maximum row sum. For each honest node $i \in \mathcal{H}_m$, there are $n_m - 1$ same-family honest peers and $h - n_m$ cross-family honest peers, giving row sum $\le (n_m - 1)\rho_{\text{same}} + (h - n_m)(1+\gamma)\rho_{\text{diff}}$. When $n_m = h/M$ for all $m$, subtracting from $(h-1)\rho_{\text{same}}$ gives the stated identity. (For arbitrary $n_m$, replacing $h - n_m$ by $h - 1$ gives the conservative $\mu_{\mathcal{H}}$.)

**Claim 2:** Since $R_0 = \mathrm{diag}(R_{\text{sig}}, R_{\mathcal{H}})$ is block-diagonal on orthogonal supports $\mathcal{C}$ and $\mathcal{H}$, its spectrum is the union of the spectra of $R_{\text{sig}}$ and $R_{\mathcal{H}}$. For any balanced allocation of $k$ colluders into $M_{\mathcal{C}}$ families of size $b = k/M_{\mathcal{C}}$, $R_{\text{sig}} = \rho_{\mathcal{B}}\big[(1+\gamma)\mathbf{1}_{\mathcal{C}}\mathbf{1}_{\mathcal{C}}^\top - \gamma (I_{M_{\mathcal{C}}}\otimes \mathbf{1}_b\mathbf{1}_b^\top) - I_k\big]$ has exact eigenvalues: $\mu_1 = (k-1)(1+\bar\gamma_{\mathcal{C}})\rho_{\mathcal{B}}$ (on $\mathbf{1}_{\mathcal{C}}$), $-(1+b\gamma)\rho_{\mathcal{B}} < 0$ (multiplicity $M_{\mathcal{C}}-1$, block-constant orthogonal to $\mathbf{1}_{\mathcal{C}}$), and $-\rho_{\mathcal{B}} < 0$ (multiplicity $k - M_{\mathcal{C}}$, zero-sum within blocks). Hence $\lambda_2(R_{\text{sig}}) \le -\rho_{\mathcal{B}} < 0$ unconditionally for all $M_{\mathcal{C}} \ge 1$ and $\gamma \ge 0$, so $\lambda_2(R_0) \le \max(0, \lambda_{\max}(R_{\mathcal{H}})) \le \mu_{\mathcal{H}}$ and $g_0 = \mu_1 - \mu_{\mathcal{H}}$. By Weyl's inequality, $|\lambda_r(R) - \lambda_r(R_0)| \le \|E\|_2$ for every $r \in \{1,\dots,N\}$, giving $\lambda_1(R) \ge \mu_1 - \|E\|_2 > \tau_{\text{noise}}$ and $\lambda_2(R) \le \mu_{\mathcal{H}} + \|E\|_2 \le \tau_{\text{noise}}$.

**Claim 3 (Self-contained Davis–Kahan):** Choose the sign of $\mathbf{v}_1$ so that $\cos\theta := \langle \mathbf{v}_1, \mathbf{u}_{\mathcal{C}}\rangle \ge 0$, and write $\mathbf{v}_1 = (\cos\theta)\mathbf{u}_{\mathcal{C}} + \mathbf{w}$ where $\mathbf{w} := P_\perp \mathbf{v}_1$, $P_\perp := I - \mathbf{u}_{\mathcal{C}}\mathbf{u}_{\mathcal{C}}^\top$, and $\|\mathbf{w}\|_2 = \sin\theta$. Since $(R_0 + E)\mathbf{v}_1 = \lambda_1(R)\mathbf{v}_1$ and $P_\perp$ commutes with $R_0$,
$$\big(\lambda_1(R) I - R_0\big)\mathbf{w} = P_\perp E \mathbf{v}_1.$$
Every eigenvalue of $R_0$ restricted to $\mathrm{span}(\mathbf{u}_{\mathcal{C}})^\perp$ is at most $\lambda_2(R_0) \le \mu_{\mathcal{H}}$. By Weyl's inequality $\lambda_1(R) \ge \mu_1 - \|E\|_2$, so on $\mathrm{span}(\mathbf{u}_{\mathcal{C}})^\perp$ every eigenvalue of $\lambda_1(R)I - R_0$ is at least $g_0 - \|E\|_2 > 0$. Taking $\ell_2$ norms gives
$$(g_0 - \|E\|_2)\sin\theta \le \|P_\perp E \mathbf{v}_1\|_2 \le \|E\|_2 \implies \sin\theta \le \frac{\|E\|_2}{g_0 - \|E\|_2} = \varepsilon.$$
Since $(\mathbf{u}_{\mathcal{C}})_j = 0$ for $j\in\mathcal{H}$, $\sum_{j\in\mathcal{H}} v_{1,j}^2 = \sum_{j\in\mathcal{H}} w_j^2 \le \|\mathbf{w}\|_2^2 \le \varepsilon^2$. For $i\in\mathcal{C}$, $(\mathbf{u}_{\mathcal{C}})_i = 1/\sqrt{k}$ and $|w_i| \le \|\mathbf{w}\|_2 \le \varepsilon$, so $|v_{1,i}| \ge \frac{\cos\theta}{\sqrt{k}} - |w_i| \ge \frac{\sqrt{1-\varepsilon^2}}{\sqrt{k}} - \varepsilon$. This strictly exceeds $\varepsilon$ iff $\sqrt{1-\varepsilon^2} > 2\sqrt{k}\,\varepsilon \iff \varepsilon < \frac{1}{\sqrt{4k+1}}$.

**Claim 4:** Direct application of Tropp's Matrix Bernstein inequality (2012, Thm. 1.4) to the symmetric average $E = \frac{1}{W}\sum_{q=1}^W (Y_q - \mathbb{E}[Y_q])$: $\Pr[\|E\|_2 \ge s] \le 2N\exp\!\big(\frac{-W^2 s^2/2}{v + L_{\max}Ws/3}\big)$; setting the right side to $\zeta$ and solving the quadratic yields the bound. $\qquad \square$

> **Remark 3 (Common-mode removal via `rmt_tau`).** In practice, subtracting the off-diagonal median $\hat m$ centers the benign background around $0$, removing any uniform cross-family correlation $(1+\gamma)\rho_{\text{diff}}$ shared across all honest pairs without shifting the relative excess of the collusion block $(R_{\text{sig}})_{ij} - \hat m$.

---

## Corollary 3.1 (End-to-End Closed-Loop Coupling: Theorem 3 $\Rightarrow$ Theorem 1)

Suppose all Byzantine nodes belong to the active coalition ($\mathcal{C} = \mathcal{B}$, $|\mathcal{B}| = k$), Claims 2–3 of Theorem 3 hold with $\Lambda := \lambda_1(R) - \tau_{\text{noise}} > 0$ and $\varepsilon < \frac{1}{\sqrt{k+1}}$, and the deviation gates satisfy $\kappa_i \ge \kappa_{\min} > 0$ for all $i\in\mathcal{B}$ and $\kappa_j \le \kappa_{\mathcal{H}}$ for all $j\in\mathcal{H}$. Denote $a_- := \frac{\sqrt{1-\varepsilon^2}}{\sqrt{k}} - \varepsilon > 0$, $\Pi_{\mathcal{B}} := \sum_{i\in\mathcal{B}} \pi_i$, and $\Pi_{\mathcal{H}} := 1 - \Pi_{\mathcal{B}}$. If $\kappa_{\min} a_-^2 > \kappa_{\mathcal{H}} \varepsilon^2$, then the effective post-penalty Byzantine weight satisfies
$$\frac{W_{\mathcal{B}}}{W_{\mathcal{H}}} \le \frac{\Pi_{\mathcal{B}}}{\Pi_{\mathcal{H}}}\,\exp\!\Big(-\beta \Lambda \big(\kappa_{\min} a_-^2 - \kappa_{\mathcal{H}} \varepsilon^2\big)\Big).$$
Hence, for any target margin $\delta \in (0, \frac{1}{2})$, the precondition $W_{\mathcal{B}} \le \frac{1}{2} - \delta$ of Theorem 1 is **guaranteed** whenever
$$\beta \ge \frac{1}{\Lambda(\kappa_{\min} a_-^2 - \kappa_{\mathcal{H}} \varepsilon^2)} \ln_+\!\left(\frac{\Pi_{\mathcal{B}}(1 + 2\delta)}{\Pi_{\mathcal{H}}(1 - 2\delta)}\right),$$
where $\ln_+(x) := \max(0, \ln x)$. Consequently, even if raw fraction $f/N$ approaches (or exceeds, given an auxiliary anchor) $1/2$, spectral suppression enforces Theorem 1's geometric median error bound.

### Proof

By Claim 2, only the top eigenvalue contributes to $c_i$. By Claim 3, for every $i\in\mathcal{B}$, $1 - c_i = \exp(-\beta \kappa_i \Lambda v_{1,i}^2) \le \exp(-\beta \kappa_{\min}\Lambda a_-^2)$; for every $j\in\mathcal{H}$, $1 - c_j = \exp(-\beta \kappa_j \Lambda v_{1,j}^2) \ge \exp(-\beta \kappa_{\mathcal{H}}\Lambda \varepsilon^2)$. Taking the ratio of $\sum_{i\in\mathcal{B}}\pi_i(1-c_i)$ to $\sum_{j\in\mathcal{H}}\pi_j(1-c_j)$ gives the first inequality. Note $W_{\mathcal{B}} \le \frac{1}{2} - \delta \iff \frac{W_{\mathcal{B}}}{1 - W_{\mathcal{B}}} \le \frac{1-2\delta}{1+2\delta}$; solving for $\beta$ completes the proof. $\qquad \square$

---

## Theorem 4 (Dynamic Damage Bound under Adaptive Sleeper & Periodic On-Off Collusion)

Consider the penalty-only log-reputation update $\ell_i^{(t+1)} = (1 - \alpha)\ell_i^{(t)} - \eta_1 d_i^{(t)} - \eta_2 c_i^{(t)}$ with $\ell_i^{(0)} = 0$ and $\alpha \in (0, 1)$. Suppose every honest trajectory satisfies a bounded per-round average penalty $\frac{1}{h}\sum_{j\in\mathcal{H}} (\eta_1 d_j^{(t)} + \eta_2 c_j^{(t)}) \le p_{\mathcal{H}}$ for all $t \ge 0$.

1. **(No Credit Hoarding — Bounded Pre-Switch Shield)** For every node $i \in \mathcal{V}$ and every round $t \ge 0$, $\ell_i^{(t)} \le 0$. Meanwhile, the honest average log-reputation satisfies $\bar{\ell}_{\mathcal{H}}^{(t)} := \frac{1}{h}\sum_{j\in\mathcal{H}} \ell_j^{(t)} \ge -\frac{p_{\mathcal{H}}}{\alpha}$. Therefore, at **any** adaptive switch time $t_0 \in \{0,\dots,T-1\}$, the pre-switch Byzantine reputation ratio is uniformly bounded **independent of $t_0$ and $T$**:
   $$\frac{\Pi_{\mathcal{B}}^{(t_0)}}{\Pi_{\mathcal{H}}^{(t_0)}} \le \frac{f}{h}\,\exp\!\left(\frac{p_{\mathcal{H}}}{\alpha}\right).$$
2. **(Single-Switch Sleeper Cumulative Damage)** Suppose colluders switch from honest to active attack at $t_0$. After a window warm-up lag of at most $s_0 \le W$ rounds, suppose every colluder $i\in\mathcal{B}$ incurs per-round penalty $\eta_1 d_i^{(t)} + \eta_2 c_i^{(t)} \ge p_{\mathcal{B}} > p_{\mathcal{H}}$, and denote $\Delta p := p_{\mathcal{B}} - p_{\mathcal{H}} > 0$. Then for every $s \ge 0$ after warm-up, the relative log-weight $g_i^{(s)} := \ell_i^{(t_0+s_0+s)} - \bar{\ell}_{\mathcal{H}}^{(t_0+s_0+s)}$ satisfies
   $$g_i^{(s)} \le (1-\alpha)^s \frac{p_{\mathcal{H}}}{\alpha} - \frac{1 - (1-\alpha)^s}{\alpha}\Delta p,$$
   converging monotonically to the steady-state log-suppression $-\Delta p / \alpha$. In particular, summing over $T$ active rounds yields total reputation mass
   $$\sum_{t=t_0}^{t_0+T-1} \Pi_{\mathcal{B}}^{(t)} \le s_0 + s^* + T\,\frac{f}{h}\exp\!\left(-\frac{\Delta p}{2\alpha}\right), \qquad s^* := \left\lceil \frac{1}{\alpha}\ln\!\left(\frac{2(p_{\mathcal{H}} + \Delta p)}{\Delta p}\right)\right\rceil.$$
   Setting $\alpha = \frac{\Delta p}{2\ln T}$ gives **logarithmic** cumulative post-switch damage $O(\ln T)$ (strictly sublinear in $T$). Even with fixed constant $\alpha$ (e.g., $\alpha=0.15, \eta_2=2.0, c_{\min}\approx 0.9$), the residual factor $\exp(-\Delta p/\alpha) \approx e^{-12} < 10^{-5}$ is negligible.
3. **(Resistance to Periodic On-Off Credit-Laundering Attacks)** Suppose colluders alternate between $k_{\text{on}}$ active attack rounds and $k_{\text{off}}$ honest laundering rounds (period $P = k_{\text{on}} + k_{\text{off}}$). To launder the relative log-weight $g_i$ from the suppressed state $-\frac{\Delta p}{2\alpha}$ back above any target threshold $-\tau_{\text{launder}}$ (with $0 < \tau_{\text{launder}} < \frac{\Delta p}{2\alpha}$) by acting honestly ($g_i^{(t+1)} \ge (1-\alpha)g_i^{(t)}$), the attacker **must** wait at least
   $$k_{\text{off}} \ge \frac{1}{-\ln(1-\alpha)}\ln\!\left(\frac{\Delta p}{2\alpha\,\tau_{\text{launder}}}\right) \ge \frac{1-\alpha}{\alpha}\ln\!\left(\frac{\Delta p}{2\alpha\,\tau_{\text{launder}}}\right)$$
   consecutive honest rounds! Moreover, if $k_{\text{off}} < W$, the active residuals remain inside the sliding window $W$, keeping the spectral suspicion $c_i^{(t)}$ active even during OFF rounds.

### Proof

**Part 1:** Since $d_i^{(t)}, c_i^{(t)} \ge 0$, $\eta_1, \eta_2 \ge 0$, $1-\alpha \in (0,1)$, and $\ell_i^{(0)} = 0$, induction immediately gives $\ell_i^{(t)} \le 0$. Averaging the update over $j\in\mathcal{H}$ gives $\bar{\ell}_{\mathcal{H}}^{(t+1)} \ge (1-\alpha)\bar{\ell}_{\mathcal{H}}^{(t)} - p_{\mathcal{H}}$, so by unrolling the geometric series,
$$\bar{\ell}_{\mathcal{H}}^{(t)} \ge -p_{\mathcal{H}}\sum_{u=0}^{t-1}(1-\alpha)^u = -\frac{1-(1-\alpha)^t}{\alpha}\,p_{\mathcal{H}} \ge -\frac{p_{\mathcal{H}}}{\alpha}.$$
By Jensen's inequality applied to the convex function $x \mapsto e^x$, $\sum_{j\in\mathcal{H}} e^{\ell_j^{(t)}} \ge h\,e^{\bar{\ell}_{\mathcal{H}}^{(t)}} \ge h\,e^{-p_{\mathcal{H}}/\alpha}$. Since $\sum_{i\in\mathcal{B}} e^{\ell_i^{(t)}} \le f e^0 = f$, taking the ratio proves Part 1.

**Part 2:** Subtracting the honest average update from the colluder update yields $g_i^{(s+1)} \le (1-\alpha)g_i^{(s)} - \Delta p$. Unrolling from $g_i^{(0)} = \ell_i^{(t_0+s_0)} - \bar{\ell}_{\mathcal{H}}^{(t_0+s_0)} \le 0 - (-p_{\mathcal{H}}/\alpha) = p_{\mathcal{H}}/\alpha$ yields
$$g_i^{(s)} \le (1-\alpha)^s\frac{p_{\mathcal{H}}+\Delta p}{\alpha} - \frac{\Delta p}{\alpha}.$$
Using $1-\alpha \le e^{-\alpha}$, the first term drops below $\frac{\Delta p}{2\alpha}$ for all $s \ge s^* = \big\lceil \frac{1}{\alpha}\ln\frac{2(p_{\mathcal{H}}+\Delta p)}{\Delta p}\big\rceil$, whence $g_i^{(s)} \le -\frac{\Delta p}{2\alpha}$. Bounding $\Pi_{\mathcal{B}}^{(t)} \le 1$ for the first $s_0 + s^*$ rounds and $\Pi_{\mathcal{B}}^{(t)} \le \Pi_{\mathcal{B}}^{(t)}/\Pi_{\mathcal{H}}^{(t)} \le \frac{f}{h} e^{g^{(s)}} \le \frac{f}{h} e^{-\Delta p/(2\alpha)}$ thereafter (again via Jensen on $\mathcal{H}$) yields the sum.

**Part 3:** During honest OFF rounds (assuming zero excess penalty relative to $\mathcal{H}$, the best case for the attacker), $g_i^{(u)}$ decays toward $0$ at rate $g_i^{(u)} = (1-\alpha)^u g_i^{(0)}$ (with $g_i^{(0)} \le -\frac{\Delta p}{2\alpha}$). Achieving $g_i^{(k_{\text{off}})} \ge -\tau_{\text{launder}}$ requires $(1-\alpha)^{k_{\text{off}}} \le \frac{2\alpha\tau_{\text{launder}}}{\Delta p}$. Taking logarithms and using $-\ln(1-\alpha) \le \frac{\alpha}{1-\alpha}$ (valid for all $\alpha \in (0,1)$, since $\ln(1/(1-\alpha)) = \ln(1 + \frac{\alpha}{1-\alpha}) \le \frac{\alpha}{1-\alpha}$) yields the lower bound on $k_{\text{off}}$. $\qquad \square$

> **Note on the safe operating regime ($\alpha$ vs $W$).** Theorem 4 gives a clear parameter coupling rule: setting $\alpha \in [1/W,\, 3/W]$ (in our experiments, $W = 20, \alpha = 0.15$) defeats **both** laundering strategies simultaneously — short OFF bursts ($k_{\text{off}} < W$) remain trapped inside the spectral window, while long OFF bursts ($k_{\text{off}} \ge W$) force a low duty cycle bounded by the logarithmic waiting time.

---

## Corollary 1.1 (KKT / IRLS Equivalence-Class Decoding & Exact Recovery)

Consider the Huber-smoothed weighted geometric median objective $F_{\sigma_z}(\mathbf{z}) := \sum_{i=1}^N w_i \sqrt{\|\mathbf{z} - \mathbf{e}_i\|_2^2 + \sigma_z^2}$ ($\sigma_z > 0$). Its unique minimizer satisfies the exact first-order KKT identity $\mathbf{z}^* = \sum_{i=1}^N \tilde{\alpha}_i \mathbf{e}_i$, where $\tilde{\alpha}_i \propto \frac{w_i}{\sqrt{\|\mathbf{e}_i - \mathbf{z}^*\|_2^2 + \sigma_z^2}}$. Projecting onto discrete semantic equivalence classes $\{\mathcal{G}_a\}$ via $\hat{a} = \arg\max_a \sum_{i\in\mathcal{G}_a} \tilde{\alpha}_i$:

Suppose the ground-truth honest class $\mathcal{G}_{a^*}$ has weight mass $W_* := \sum_{i\in\mathcal{G}_{a^*}} w_i$ with maximal distance to $\mathbf{z}^*$ bounded by $d_* := \max_{i\in\mathcal{G}_{a^*}} \|\mathbf{e}_i - \mathbf{z}^*\|_2$, and every rival class $a \neq a^*$ has weight mass $W_a$ with minimal distance $d_a := \min_{i\in\mathcal{G}_a} \|\mathbf{e}_i - \mathbf{z}^*\|_2$. Then $\hat{a} = a^*$ whenever
$$\frac{W_*}{W_a} > \sqrt{\frac{d_*^2 + \sigma_z^2}{d_a^2 + \sigma_z^2}} \qquad \forall a \neq a^*.$$

### Proof

Lower-bounding $\sum_{i\in\mathcal{G}_{a^*}} \tilde{\alpha}_i \ge \frac{W_*}{\sqrt{d_*^2 + \sigma_z^2}}$ and upper-bounding $\sum_{i\in\mathcal{G}_a} \tilde{\alpha}_i \le \frac{W_a}{\sqrt{d_a^2 + \sigma_z^2}}$ immediately yields the ratio condition. $\qquad \square$

> **Remark 4 (Why `geo_vote` dominates both `medoid` and raw `wvote` in heterogeneous pools).** First, whenever $d_* < d_a$ (guaranteed near the honest core by Theorem 1), the factor $\sqrt{(d_*^2+\sigma_z^2)/(d_a^2+\sigma_z^2)} < 1$, so `geo_vote` recovers $a^*$ even when a rival outlier cluster momentarily matches $W_*$ (strictly stronger than raw `wvote`, which requires $W_* > W_a$). Second, unlike single-point `medoid` ($\arg\min_i \|\mathbf{e}_i - \mathbf{z}^*\|_2$), `geo_vote` pools the mass of all agreeing heterogeneous models across families, eliminating single-node style-drift misses.

> **Remark 5 (Exact geometric tie-breaking at the classical $f = N/2$ limit).** In Proposition 2, when $f = N/2$ holds with *equality* and all $f$ Byzantine nodes collapse onto an identical point $\mathbf{p}$ (Cluster-Hijacking), the subdifferential optimality condition of the unweighted geometric median at $\mathbf{p}$ is $\big\|\sum_{j\in\mathcal{H}} \frac{\mathbf{e}_j - \mathbf{p}}{\|\mathbf{e}_j - \mathbf{p}\|_2}\big\|_2 \le f$. By the strict triangle inequality, whenever the $h = f$ honest unit directions are not perfectly collinear, the left-hand side is **strictly less** than $f$, making $\mathbf{p}$ the unique unweighted geometric median. This explains why $f < N/2$ in Proposition 2 is tight under zero-variance clone attacks (confirmed empirically at $N=8, f=4$).

---

## Proposition 5 (Gauss–Markov BLUE Intra-Family De-Correlation)

Suppose after Byzantine suppression, the surviving honest agents belong to $M$ independent model families $m \in \{1,\dots,M\}$, with $n_m \ge 1$ active agents in family $m$. Model each agent's estimation error as zero-mean with common variance $\sigma^2$ and block-equicorrelated covariance
$$\mathrm{Cov}(\xi_i, \xi_j) = \begin{cases} \sigma^2, & i = j, \\ \rho_m \sigma^2, & i \neq j,\; m(i) = m(j) = m \quad (\rho_m \in [0, 1)), \\ 0, & m(i) \neq m(j). \end{cases}$$
Among all unbiased linear combinations $\hat{\theta} = \sum_i w_i \theta_i$ ($\sum_i w_i = 1$), the **unique minimum-variance (Gauss–Markov BLUE)** weight assigned to each agent $i$ in family $m$ is
$$w_i^* \propto \frac{1}{1 + (n_m - 1)\rho_m},$$
yielding effective family weight $W_m^* \propto n_{\text{eff}}(m) := \frac{n_m}{1 + (n_m - 1)\rho_m} \in [1, n_m]$ (Kish's effective sample size) and minimum variance $\mathrm{Var}(\hat{\theta}^*) = \frac{\sigma^2}{\sum_{m=1}^M n_{\text{eff}}(m)}$.

### Proof

The covariance matrix is block-diagonal $\Sigma = \sigma^2 \mathrm{diag}(\Sigma_1, \dots, \Sigma_M)$, where $\Sigma_m = (1-\rho_m)I_{n_m} + \rho_m \mathbf{1}_{n_m}\mathbf{1}_{n_m}^\top$. By Lagrange multipliers, $\arg\min_{\mathbf{1}^\top \mathbf{w}=1} \mathbf{w}^\top \Sigma \mathbf{w} = \frac{\Sigma^{-1}\mathbf{1}}{\mathbf{1}^\top \Sigma^{-1}\mathbf{1}}$. Since $\mathbf{1}_{n_m}$ is an eigenvector of $\Sigma_m$ with eigenvalue $(1-\rho_m) + n_m\rho_m = 1 + (n_m - 1)\rho_m > 0$, we have $\Sigma_m^{-1}\mathbf{1}_{n_m} = \frac{1}{1 + (n_m - 1)\rho_m}\mathbf{1}_{n_m}$. Normalizing across blocks gives $w_i^*$, summing over family $m$ gives $n_{\text{eff}}(m)$, and substituting back gives $\mathrm{Var}(\hat{\theta}^*) = (\mathbf{1}^\top \Sigma^{-1}\mathbf{1})^{-1} = \sigma^2 / \sum_{m=1}^M n_{\text{eff}}(m)$. $\qquad \square$

> **Remark 6 (Exact homogeneous invariance & unbalanced surviving families).** In a homogeneous pool ($M = 1$), $1 + (n_1 - 1)\rho_1$ is identical for every node and cancels identically upon normalization. In a heterogeneous pool where Byzantine isolation removes one colluder from each of $4$ families while leaving $n_5 = 2$ positively correlated honest instances ($\rho_5 > 0$) in the remaining family, naive equal weighting over-counts that family by factor $1 + \rho_5$ (allowing two identical monoculture errors to override two distinct independent families). Scaling by the empirical weight-adjusted denominator $r_i^{\text{fam}} = 1 + \sum_{j\neq i,\, m(j)=m(i)} \min(1, \tilde w_j / \tilde w_i)\max(0, R_{ij}^{\text{raw}})$ implements the exact plug-in BLUE correction with zero tunable parameters.


---

## Lemma 3.1 — Positive-Only Common-Mode Removal & Second-Order Signed-Lobe Identifiability

Consider an $N \times N$ zero-diagonal residual synchrony matrix $R$ with an active Byzantine coalition $\mathcal{B}$ ($|\mathcal{B}| = f < N/2$) and honest set $\mathcal{H} = \{1,\dots,N\}\setminus\mathcal{B}$ ($|\mathcal{H}| = N - f$) obeying the two-block residual correlation structure induced by centering residuals around $\mathbf{z}_0^{(t)}$:

$$R_{ij} \approx \begin{cases} \rho_{\mathcal{B}} > 0, & i \neq j \in \mathcal{B}, \\ \rho_{\mathcal{H}} \in [0, \rho_{\mathcal{B}}), & i \neq j \in \mathcal{H}, \\ -\rho_{\times} < 0, & (i,j) \in \mathcal{B} \times \mathcal{H} \cup \mathcal{H} \times \mathcal{B}. \end{cases}$$

*(Where $R$ is already positive-only cross-family amplified, so for a cross-family coalition $\rho_{\mathcal{B}}$ carries the factor $1 + \gamma$.)*

**Claim 1 (Negative-median shift artifact).** Whenever $f(N-f) > \binom{N}{2}/2$ — e.g., $f = 4, N = 10$, where $f(N-f) = 24 > 22.5$ — strictly more than half of the off-diagonal entries of $R$ lie in the negative cross-block $\mathcal{B}\times\mathcal{H}$, so $m := \operatorname{median}_{i<j}(R_{ij}) \le -\rho_{\times} < 0$. Unrestricted centering $R - m(\mathbf{1}\mathbf{1}^\top - I_N) = R + |m|(\mathbf{1}\mathbf{1}^\top - I_N)$ adds a positive rank-$1$ perturbation of operator norm $(N-1)|m|$, which lifts the eigenvalue associated with the all-positive vector $\mathbf{1}/\sqrt{N}$ by up to $(N-1)|m|$ and can create a spurious secondary outlier above $\tau_{\text{noise}}$ pointing uniformly onto $\mathcal{H}$. Replacing $m$ by the positive-only shift $m_+ := \max(0, m)$ removes benign shared positive drift while preserving zero-shift contrast whenever $m \le 0$.

**Claim 2 (Invariance of signed-lobe coherence under $\mathbf{z}_0$-capture).** Let $\mathbf{v}_1 = \mathbf{v}_1^+ - \mathbf{v}_1^-$ ($\mathbf{v}_1^\pm := \max(\pm\mathbf{v}_1, 0)$) be the leading unit eigenvector of the population two-block matrix $R_c = R - m_+(\mathbf{1}\mathbf{1}^\top - I_N)$ with $\rho_{\mathcal{B}} > \rho_{\mathcal{H}} \ge 0$ and $\rho_{\times} > 0$. Then:
1. By Perron–Frobenius applied to $S R_c S$ where $S = \operatorname{diag}(\mathbf{1}_{\mathcal{B}} - \mathbf{1}_{\mathcal{H}})$ (whose off-diagonal entries are all strictly positive: $\rho_{\mathcal{B}}, \rho_{\mathcal{H}}, \rho_{\times}$), the leading eigenvector $\mathbf{v}_1$ has uniform sign on $\mathcal{B}$ and the opposite uniform sign on $\mathcal{H}$: up to global sign flip, $\operatorname{supp}(\mathbf{v}_1^+) = \mathcal{B}$ and $\operatorname{supp}(\mathbf{v}_1^-) = \mathcal{H}$.
2. Define the normalized pairwise internal coherence of any nonnegative lobe $\mathbf{w} \ge 0$ with $p_i = w_i^2$ by
   $$\bar\rho(\mathbf{w}) := \frac{\mathbf{p}^\top R\,\mathbf{p}}{\left(\sum_i p_i\right)^2 - \sum_i p_i^2}.$$
   Then $\bar\rho(\mathbf{v}_1^+) = \rho_{\mathcal{B}} > \rho_{\mathcal{H}} = \bar\rho(\mathbf{v}_1^-)$ with exact relative excess coherence margin $\mu = (\rho_{\mathcal{B}} - \rho_{\mathcal{H}})/\rho_{\mathcal{B}} \in (0, 1]$, **independent of whether the first-order preliminary center $\mathbf{z}_0^{(t)}$ lies closer to $\mathcal{H}$ or is temporarily captured by $\mathcal{B}$** (e.g., on low-cardinality $K$-way tasks where $f$ tight clones plus $f_{\text{acc}} \approx (N-f)(1 - p_{\mathcal{H}})/(K-1)$ accidental honest matches reach $f + f_{\text{acc}} \ge N/2$).

*Proof.* For Claim 1, count the off-diagonal pairs in $\mathcal{B}\times\mathcal{H}$: $|\mathcal{E}_{\times}| = f(N-f)$. When $2f(N-f) > N(N-1)/2$, i.e. $f/N \in \big(\frac{1}{2}-\frac{1}{2\sqrt{2}},\,\frac{1}{2}+\frac{1}{2\sqrt{2}}\big)$ asymptotically (and $f=4$ at $N=10$: $24 > 22.5$), the sample median of the $\binom{N}{2}$ off-diagonal entries satisfies $m \le \max_{(i,j)\in\mathcal{E}_\times} R_{ij} < 0$. By Weyl's inequality, adding $|m|(\mathbf{1}\mathbf{1}^\top - I_N)$ shifts $\mathbf{1}^\top R \mathbf{1}/N$ up by $(N-1)|m|$. For Claim 2, $S R_c S$ is symmetric, irreducible, and entrywise positive off the diagonal (when $m_+=0$; shift-invariance holds for small $m_+ < \rho_{\mathcal{H}}$). Thus by the Perron–Frobenius theorem its unique top eigenvector $\tilde{\mathbf{v}}_1$ has strictly positive entries, so $\mathbf{v}_1 = S\tilde{\mathbf{v}}_1$ is strictly positive on $\mathcal{B}$ and strictly negative on $\mathcal{H}$. Since $R_{ij} = \rho_{\mathcal{B}}$ for all $i \neq j \in \mathcal{B}$ and $R_{ij} = \rho_{\mathcal{H}}$ for all $i \neq j \in \mathcal{H}$, the probability-weighted U-statistic $\bar\rho(\mathbf{v}_1^+)$ equals $\rho_{\mathcal{B}}$ identically and $\bar\rho(\mathbf{v}_1^-)$ equals $\rho_{\mathcal{H}}$ identically. Because shifting $\mathbf{z}_0$ onto $\mathcal{B}$ only rescales residual magnitudes $\|\mathbf{u}_i^{(t)}\|$ (causing first-order distance gates $\kappa_i = \operatorname{clip}(\bar u_i / \operatorname{med}_j \bar u_j - 1, 0, 1)$ to invert whenever $\bar u_{\mathcal{B}} < \bar u_{\mathcal{H}}$) while scale-normalized pooled correlations preserve $\rho_{\mathcal{B}} > \rho_{\mathcal{H}}$ whenever honest errors are dispersed across families/options, signed-lobe selection remains strictly consistent under $\mathbf{z}_0$-capture with zero additional hyperparameters. $\square$
