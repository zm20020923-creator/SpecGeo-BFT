"""
Generate a sleek, visual-first, publication-grade Figure 2 (fig1_architecture.pdf/.png)
for SpecGeo-BFT targeting Elsevier Computers & Security (cas-dc two-column full width).

Design philosophy:
- Zero PowerPoint clutter, zero wall-of-text equation soup.
- Crisp light canvas, thin colored top accent bars, generous whitespace, legible fonts.
- Visual intuition inside each of the THREE core SpecGeo-BFT macro-blocks:
    * Block I  (-> C1): Verbose CoT -> Tail -> mini NLI matrix & equivalence clusters
    * Block II (-> C2, centerpiece): Residual covariance heatmap (Sigma_byz + Sigma_fam + Sigma_noise)
                        + mini isolated eigenvalue spike (lambda_1 > tau_GOE)
                        + mini signed-lobe coherence bar (v_1^+ vs v_1^-)
    * Block III (-> C3): Mini 2D BLUE-weighted geometric median + KKT geo_vote clusters
- Slim input rail (5 heterogeneous LLM families) + slim output pill + slim optional debate rail.
"""

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle
from matplotlib.colors import LinearSegmentedColormap

OUT_DIR = Path(r"e:\拜占庭\SpecGeo-BFT\submission_cose\figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Refined muted academic palette (IEEE S&P / CCS / COSE aesthetic)
INK      = "#0F172A"
SLATE    = "#334155"
MUTED    = "#64748B"
LINE     = "#CBD5E1"
CARD_BG  = "#FFFFFF"
SOFT_BG  = "#F8FAFC"

C_B1     = "#1D4ED8"   # Block I  - deep cobalt
C_B1_LT  = "#EFF6FF"
C_B1_BD  = "#BFDBFE"

C_B2     = "#B91C1C"   # Block II - crimson (signature centerpiece)
C_B2_LT  = "#FEF2F2"
C_B2_BD  = "#FECACA"

C_B3     = "#0F766E"   # Block III - deep teal
C_B3_LT  = "#F0FDFA"
C_B3_BD  = "#99F6E4"

C_HON    = "#0D9488"   # honest node dot
C_BYZ    = "#DC2626"   # colluder node dot
C_GOLD   = "#D97706"   # family / highlight accent


def rbox(ax, x, y, w, h, fc=CARD_BG, ec=LINE, lw=1.0, r=0.14, ls="-", zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        zorder=zorder, alpha=alpha,
    )
    ax.add_patch(p)
    return p


def top_bar(ax, x, y, w, h, bar_h, color, r=0.14, zorder=4):
    """Crisp colored accent bar sitting flush along the top of a rounded card."""
    p = FancyBboxPatch(
        (x, y + h - bar_h), w, bar_h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=color, edgecolor="none", zorder=zorder,
    )
    ax.add_patch(p)
    # Square off the bottom corners of the top accent strip
    rect = Rectangle(
        (x, y + h - bar_h), w, bar_h * 0.48,
        facecolor=color, edgecolor="none", zorder=zorder,
    )
    ax.add_patch(rect)


def arrow_h(ax, x0, x1, y, color=SLATE, lw=1.6, zorder=5):
    ax.annotate(
        "", xy=(x1, y), xytext=(x0, y),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.28",
            color=color, lw=lw, shrinkA=0, shrinkB=0,
        ),
        zorder=zorder,
    )


def build():
    # Clean wide aspect ratio for cas-dc full \textwidth (~17.6 cm x 6.4 cm)
    fig = plt.figure(figsize=(14.2, 5.15), dpi=320, facecolor="white")
    ax = fig.add_axes([0.008, 0.015, 0.984, 0.970])
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 5.15)
    ax.axis("off")

    # Subtle outer frame for the 3-block SpecGeo-BFT core
    rbox(ax, 2.02, 0.86, 10.60, 4.10, fc=SOFT_BG, ec="#CBD5E1", lw=1.05, r=0.18, zorder=0)

    # Top sleek equation ribbon with color-coded semantic pills
    rbox(ax, 2.26, 4.44, 10.12, 0.40, fc="#FFFFFF", ec="#CBD5E1", lw=0.9, r=0.10, zorder=2)
    ax.text(2.54, 4.64, "Unified Core:", ha="left", va="center",
            fontsize=8.2, fontweight="bold", color=SLATE, zorder=3)
    ax.text(3.72, 4.64, r"$\Sigma_{\mathrm{res}}$  =", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color=INK, zorder=3)
    # Pill 1: Sigma_byz
    rbox(ax, 4.58, 4.51, 2.22, 0.26, fc="#FEE2E2", ec="#FCA5A5", lw=0.8, r=0.07, zorder=3)
    ax.text(5.69, 4.64, r"$\Sigma_{\mathrm{byz}}$  (collusion spike)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C_B2, zorder=4)
    ax.text(6.98, 4.64, "+", ha="center", va="center", fontsize=10.0, fontweight="bold", color=SLATE, zorder=3)
    # Pill 2: Sigma_fam
    rbox(ax, 7.16, 4.51, 2.34, 0.26, fc="#CCFBF1", ec="#5EEAD4", lw=0.8, r=0.07, zorder=3)
    ax.text(8.33, 4.64, r"$\Sigma_{\mathrm{fam}}$  (same-family block)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C_B3, zorder=4)
    ax.text(9.68, 4.64, "+", ha="center", va="center", fontsize=10.0, fontweight="bold", color=SLATE, zorder=3)
    # Pill 3: Sigma_noise
    rbox(ax, 9.86, 4.51, 2.30, 0.26, fc="#F1F5F9", ec="#CBD5E1", lw=0.8, r=0.07, zorder=3)
    ax.text(11.01, 4.64, r"$\Sigma_{\mathrm{noise}}$  (honest dispersion)", ha="center", va="center",
            fontsize=7.3, fontweight="semibold", color=SLATE, zorder=4)

    # =========================================================================
    # LEFT RAIL: 5-Family Heterogeneous LLM Pool (Slim, crisp, minimal)
    # =========================================================================
    lx, ly, lw_box, lh = 0.14, 1.06, 1.56, 3.22
    rbox(ax, lx, ly, lw_box, lh, fc="#FFFFFF", ec="#CBD5E1", lw=1.0, r=0.14, zorder=2)
    top_bar(ax, lx, ly, lw_box, lh, 0.42, "#334155", r=0.14)
    ax.text(lx + lw_box / 2, ly + lh - 0.14, "Input Pool", ha="center", va="center",
            fontsize=9.0, fontweight="bold", color="white", zorder=5)
    ax.text(lx + lw_box / 2, ly + lh - 0.31, r"$N=10$ (5 fam. $\times$ 2)", ha="center", va="center",
            fontsize=6.8, color="#E2E8F0", zorder=5)

    fams = [
        ("Qwen2.5-7B",     [True, False]),
        ("Llama-3.1-8B",   [True, False]),
        ("Mistral-7B",     [True, False]),
        ("DeepSeek-R1",    [True, False]),
        ("Phi-3.5-3.8B",   [True, True]),
    ]
    row_top = ly + lh - 0.68
    row_step = 0.42
    for idx, (fname, states) in enumerate(fams):
        ry = row_top - idx * row_step
        rbox(ax, lx + 0.10, ry - 0.15, lw_box - 0.20, 0.31, fc=SOFT_BG, ec="#E2E8F0", lw=0.75, r=0.07, zorder=3)
        ax.text(lx + 0.18, ry, fname, ha="left", va="center", fontsize=6.9, fontweight="semibold", color=INK, zorder=4)
        for k, is_hon in enumerate(states):
            cx = lx + lw_box - 0.36 + k * 0.19
            col = C_HON if is_hon else C_BYZ
            circ = Circle((cx, ry), 0.068, facecolor=col, edgecolor="white", lw=0.6, zorder=4)
            ax.add_patch(circ)

    # Compact legend dots inside input card
    leg_y = ly + 0.48
    ax.add_patch(Circle((lx + 0.25, leg_y), 0.050, fc=C_HON, ec="none", zorder=4))
    ax.text(lx + 0.33, leg_y, "Honest", ha="left", va="center", fontsize=6.1, color=SLATE, zorder=4)
    ax.add_patch(Circle((lx + 0.85, leg_y), 0.050, fc=C_BYZ, ec="none", zorder=4))
    ax.text(lx + 0.93, leg_y, r"Byz. ($f{\leq}4$)", ha="left", va="center", fontsize=6.1, color=SLATE, zorder=4)

    # Subtle hardware tag
    rbox(ax, lx + 0.10, ly + 0.10, lw_box - 0.20, 0.25, fc="#FFFBEB", ec="#FDE68A", lw=0.75, r=0.06, zorder=3)
    ax.text(lx + lw_box / 2, ly + 0.225, "1 GPU · <7.2 GB VRAM", ha="center", va="center",
            fontsize=6.1, fontweight="semibold", color="#92400E", zorder=4)

    # Arrow: Input -> Block I
    arrow_h(ax, lx + lw_box + 0.03, 2.21, 2.67, color=SLATE, lw=1.7)
    ax.text(1.95, 2.86, r"$\{y_i^{(t)}\}$", ha="center", va="bottom", fontsize=7.6, color=INK, fontweight="bold")

    # =========================================================================
    # BLOCK I (-> C1): Style-Invariant NLI Projection
    # =========================================================================
    b1x, b1y, b1w, b1h = 2.24, 1.06, 2.86, 3.22
    rbox(ax, b1x, b1y, b1w, b1h, fc="#FFFFFF", ec=C_B1_BD, lw=1.35, r=0.14, zorder=2)
    top_bar(ax, b1x, b1y, b1w, b1h, 0.48, C_B1, r=0.14)
    ax.text(b1x + 0.14, b1y + b1h - 0.15, "Block I", ha="left", va="center",
            fontsize=9.3, fontweight="bold", color="white", zorder=5)
    rbox(ax, b1x + b1w - 0.72, b1y + b1h - 0.25, 0.58, 0.20, fc="#DBEAFE", ec="none", r=0.06, zorder=5)
    ax.text(b1x + b1w - 0.43, b1y + b1h - 0.15, r"$\rightarrow$ C1", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=C_B1, zorder=6)
    ax.text(b1x + 0.14, b1y + b1h - 0.35, "Style-Invariant NLI Projection", ha="left", va="center",
            fontsize=7.3, color="#DBEAFE", zorder=5)

    # Mini-Visual 1A: CoT trimming -> Tail conclusion
    ax.text(b1x + 0.14, b1y + 2.54, "1. Tail-Conclusion Extraction", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color=INK, zorder=4)
    # Stripped verbose CoT lines (struck / faded)
    rbox(ax, b1x + 0.14, b1y + 1.98, 1.24, 0.44, fc="#F1F5F9", ec="#CBD5E1", lw=0.75, r=0.06, zorder=3)
    for k, lw_seg in enumerate([0.96, 1.04, 0.80]):
        yy = b1y + 2.31 - k * 0.085
        ax.plot([b1x + 0.22, b1x + 0.22 + lw_seg], [yy, yy], color="#94A3B8", lw=2.2, solid_capstyle="round", zorder=4)
    # Red diagonal strike across preamble
    ax.plot([b1x + 0.20, b1x + 1.24], [b1y + 2.36, b1y + 2.11], color="#DC2626", lw=1.1, alpha=0.75, zorder=5)
    ax.text(b1x + 0.76, b1y + 2.04, r"strip <think> / CoT", ha="center", va="center", fontsize=5.6, color=MUTED, zorder=4)
    arrow_h(ax, b1x + 1.41, b1x + 1.63, b1y + 2.20, color=C_B1, lw=1.2)
    rbox(ax, b1x + 1.66, b1y + 1.98, 1.06, 0.44, fc=C_B1_LT, ec=C_B1, lw=0.95, r=0.06, zorder=3)
    ax.plot([b1x + 1.76, b1x + 2.58], [b1y + 2.27, b1y + 2.27], color=C_B1, lw=2.5, solid_capstyle="round", zorder=4)
    ax.plot([b1x + 1.76, b1x + 2.36], [b1y + 2.17, b1y + 2.17], color=C_B1, lw=2.5, solid_capstyle="round", zorder=4)
    ax.text(b1x + 2.19, b1y + 2.04, "last 2 lines", ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_B1, zorder=4)

    # Mini-Visual 1B: Bidirectional NLI matrix + Option-Free Clusters side by side
    ax.text(b1x + 0.14, b1y + 1.77, "2. Bidirectional NLI & Clustering", ha="left", va="center",
            fontsize=7.6, fontweight="bold", color=INK, zorder=4)

    # Embedded crisp 6x6 illustrative NLI mutual-entailment heatmap
    nli_mat = np.array([
        [ 1.0,  0.92,  0.88, -0.85, -0.88, -0.10],
        [ 0.92, 1.0,   0.90, -0.82, -0.86, -0.05],
        [ 0.88, 0.90,  1.0,  -0.84, -0.85, -0.12],
        [-0.85,-0.82, -0.84,  1.0,   0.96, -0.70],
        [-0.88,-0.86, -0.85,  0.96,  1.0,  -0.72],
        [-0.10,-0.05, -0.12, -0.70, -0.72,  1.0 ],
    ])
    cmap_b1 = LinearSegmentedColormap.from_list("nli", ["#DC2626", "#F8FAFC", "#1D4ED8"])
    mx0, my0, msz = b1x + 0.18, b1y + 0.72, 0.90
    ax.imshow(nli_mat, cmap=cmap_b1, vmin=-1, vmax=1, extent=[mx0, mx0 + msz, my0, my0 + msz],
              interpolation="nearest", zorder=3, aspect="auto")
    ax.add_patch(Rectangle((mx0, my0), msz, msz, fc="none", ec="#64748B", lw=0.7, zorder=4))
    ax.text(mx0 + msz / 2, my0 - 0.12, r"Stance $S_{ij}^{(t)}$", ha="center", va="center",
            fontsize=6.3, color=SLATE, fontweight="semibold")

    arrow_h(ax, mx0 + msz + 0.06, mx0 + msz + 0.27, my0 + msz / 2, color=C_B1, lw=1.2)

    # Option-free equivalence cluster bubbles (e.g., /etc/shadow vs /etc/security)
    cx0 = mx0 + msz + 0.31
    # Cluster G1 (honest paraphrases merged!)
    rbox(ax, cx0, b1y + 1.15, 1.24, 0.47, fc="#CCFBF1", ec=C_HON, lw=0.95, r=0.12, zorder=3)
    ax.text(cx0 + 0.62, b1y + 1.49, r"$\mathcal{G}_1$  (merged)", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color="#0F766E", zorder=4)
    ax.text(cx0 + 0.62, b1y + 1.29, "“shadow file”\n“/etc/shadow”", ha="center", va="center",
            fontsize=5.5, color=INK, linespacing=1.18, zorder=4)
    # Cluster G2 (colluders)
    rbox(ax, cx0, b1y + 0.72, 1.24, 0.34, fc="#FEE2E2", ec=C_BYZ, lw=0.95, r=0.10, zorder=3)
    ax.text(cx0 + 0.62, b1y + 0.89, r"$\mathcal{G}_2$: “/etc/security”", ha="center", va="center",
            fontsize=5.6, fontweight="bold", color="#991B1B", zorder=4)
    ax.text(cx0 + 0.62, my0 - 0.12, "Zero regex (open QA)", ha="center", va="center",
            fontsize=6.0, color=C_B1, fontweight="semibold")

    # Compact footer chip
    rbox(ax, b1x + 0.14, b1y + 0.12, b1w - 0.28, 0.34, fc=C_B1_LT, ec=C_B1_BD, lw=0.85, r=0.07, zorder=3)
    ax.text(b1x + b1w / 2, b1y + 0.29,
            r"Fused + family-debiased $\mathbf{e}_i^{(t)} = [\lambda_s \tilde{\mathbf{s}}_i;\, \lambda_d \tilde{\mathbf{h}}_i]$",
            ha="center", va="center", fontsize=6.6, fontweight="semibold", color=INK, zorder=4)

    # Arrow: Block I -> Block II
    arrow_h(ax, b1x + b1w + 0.03, 5.44, 2.67, color=SLATE, lw=1.7)
    ax.text(5.28, 2.86, r"$\mathbf{e}_i^{(t)}$", ha="center", va="bottom", fontsize=7.8, color=INK, fontweight="bold")

    # =========================================================================
    # BLOCK II (-> C2, CENTERPIECE): Residual Spectral Collusion Detection
    # =========================================================================
    b2x, b2y, b2w, b2h = 5.47, 1.06, 3.84, 3.22
    rbox(ax, b2x, b2y, b2w, b2h, fc="#FFFFFF", ec=C_B2_BD, lw=1.65, r=0.14, zorder=2)
    top_bar(ax, b2x, b2y, b2w, b2h, 0.48, C_B2, r=0.14)
    ax.text(b2x + 0.15, b2y + b2h - 0.15, "Block II", ha="left", va="center",
            fontsize=9.3, fontweight="bold", color="white", zorder=5)
    rbox(ax, b2x + 0.92, b2y + b2h - 0.24, 0.56, 0.18, fc="#991B1B", ec="#FCA5A5", lw=0.6, r=0.05, zorder=5)
    ax.text(b2x + 1.20, b2y + b2h - 0.15, "CORE", ha="center", va="center",
            fontsize=5.7, fontweight="bold", color="#FEF08A", zorder=6)
    rbox(ax, b2x + b2w - 0.72, b2y + b2h - 0.25, 0.58, 0.20, fc="#FEE2E2", ec="none", r=0.06, zorder=5)
    ax.text(b2x + b2w - 0.43, b2y + b2h - 0.15, r"$\rightarrow$ C2", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=C_B2, zorder=6)
    ax.text(b2x + 0.15, b2y + b2h - 0.35, "2nd-Order Residual Spectral Detector", ha="left", va="center",
            fontsize=7.3, color="#FEE2E2", zorder=5)

    # Step bar: Decoupled unweighted center -> Windowed residual u_i = e_i - z_0
    rbox(ax, b2x + 0.14, b2y + 2.26, b2w - 0.28, 0.36, fc=SOFT_BG, ec="#E2E8F0", lw=0.85, r=0.07, zorder=3)
    ax.text(b2x + b2w / 2, b2y + 2.44,
            r"1. Decoupled unweighted $\mathbf{z}_0^{(t)}$ (Prop. 1) $\rightarrow$ residuals $\mathbf{u}_i^{(q)} = \mathbf{e}_i^{(q)} - \mathbf{z}_0^{(q)}$ ($W\!=\!20$)",
            ha="center", va="center", fontsize=5.85, color=INK, fontweight="semibold", zorder=4)

    # THREE crisp side-by-side mini visual plots inside Block II!
    # (A) 10x10 Residual Correlation Matrix R (showing H0..H5 near-zero + 2x2 Phi block vs glowing 4x4 Byz block!)
    rng = np.random.default_rng(7)
    R = np.zeros((10, 10))
    # Honest cross-family ~ 0 noise
    noise = rng.normal(0.03, 0.10, (6, 6))
    noise = 0.5 * (noise + noise.T)
    R[:6, :6] = noise
    # Same-family Phi honest pair (indices 4,5) ~ 0.57
    R[4, 5] = R[5, 4] = 0.58
    # Cross-block H x B ~ -0.42
    cb = rng.normal(-0.42, 0.08, (6, 4))
    R[:6, 6:] = cb
    R[6:, :6] = cb.T
    # Colluding Byz block B0..B3 ~ +0.92 (amplified +gamma)
    bb = rng.normal(0.92, 0.04, (4, 4))
    bb = 0.5 * (bb + bb.T)
    R[6:, 6:] = np.clip(bb, 0.80, 1.0)
    np.fill_diagonal(R, 0.0)

    cmap_r = LinearSegmentedColormap.from_list("res", ["#2563EB", "#F8FAFC", "#B91C1C"])
    hx, hy, hsz = b2x + 0.16, b2y + 0.78, 1.12
    ax.text(hx + hsz / 2, hy + hsz + 0.15, "2. Amplified $R$", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=INK, zorder=4)
    ax.imshow(R, cmap=cmap_r, vmin=-1, vmax=1, extent=[hx, hx + hsz, hy, hy + hsz],
              interpolation="nearest", zorder=3, aspect="auto")
    ax.add_patch(Rectangle((hx, hy), hsz, hsz, fc="none", ec="#475569", lw=0.75, zorder=4))
    # Dashed box highlighting Sigma_byz 4x4 block (bottom-right in imshow upper origin)
    bx_sz = hsz * 0.4
    ax.add_patch(Rectangle((hx + hsz * 0.6, hy), bx_sz, bx_sz, fc="none", ec="#FEF08A", lw=1.35, ls="-", zorder=5))
    ax.text(hx + hsz * 0.80, hy + bx_sz * 0.50, r"$\Sigma_{\mathrm{byz}}$", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color="#FEF08A",
            bbox=dict(fc="#7F1D1D", ec="none", alpha=0.86, boxstyle="round,pad=0.14"), zorder=6)
    # Tiny box highlighting Phi same-family block (indices 4,5)
    ax.add_patch(Rectangle((hx + hsz * 0.4, hy + hsz * 0.4), hsz * 0.2, hsz * 0.2,
                           fc="none", ec=C_GOLD, lw=0.95, zorder=5))
    ax.text(hx + hsz * 0.3, hy + hsz * 0.78, "H0–H5", ha="center", va="center",
            fontsize=5.3, color=SLATE, fontweight="bold", zorder=5)
    ax.text(hx + hsz / 2, hy - 0.13, r"$+\gamma$ pos. cross-fam.", ha="center", va="center",
            fontsize=5.7, color=MUTED)

    arrow_h(ax, hx + hsz + 0.04, hx + hsz + 0.18, hy + hsz / 2, color=C_B2, lw=1.15)

    # (B) Mini Eigenvalue Spectrum (single isolated spike lambda_1 >> tau_GOE!)
    sx, sy, sw, sh = hx + hsz + 0.22, hy, 1.06, 1.12
    ax.text(sx + sw / 2, sy + sh + 0.15, r"3. Pos.-Shift GOE", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=INK, zorder=4)
    rbox(ax, sx, sy, sw, sh, fc="#FFFFFF", ec="#CBD5E1", lw=0.75, r=0.04, zorder=3)
    eigs = [4.95, 0.58, 0.30, 0.12, -0.05, -0.25, -0.45, -0.60]
    y_zero = sy + 0.26
    scale_y = 0.145
    ax.plot([sx + 0.06, sx + sw - 0.06], [y_zero, y_zero], color="#94A3B8", lw=0.65, zorder=4)
    for k, ev in enumerate(eigs):
        bx = sx + 0.10 + k * 0.112
        bh = ev * scale_y
        col = C_B2 if k == 0 else "#475569"
        if bh >= 0:
            ax.add_patch(Rectangle((bx, y_zero), 0.075, bh, fc=col, ec="none", zorder=4))
        else:
            ax.add_patch(Rectangle((bx, y_zero + bh), 0.075, -bh, fc=col, ec="none", zorder=4))
    # tau_GOE dashed line
    ytau = y_zero + 2.35 * scale_y
    ax.plot([sx + 0.06, sx + sw - 0.06], [ytau, ytau], color=C_B2, lw=1.0, ls="--", zorder=5)
    ax.text(sx + sw - 0.08, ytau + 0.05, r"$\tau_{\mathrm{GOE}}$", ha="right", va="bottom",
            fontsize=6.0, color=C_B2, fontweight="bold", zorder=5)
    ax.text(sx + 0.14, y_zero + 4.95 * scale_y + 0.03, r"$\lambda_1$", ha="center", va="bottom",
            fontsize=6.2, color=C_B2, fontweight="bold", zorder=5)
    ax.text(sx + sw / 2, sy - 0.13, r"$m_+\!=\!\max(0,\mathrm{med})$", ha="center", va="center",
            fontsize=5.7, color=MUTED)

    arrow_h(ax, sx + sw + 0.04, sx + sw + 0.18, sy + sh / 2, color=C_B2, lw=1.15)

    # (C) Mini Signed-Lobe Orientation (v_1^+ vs v_1^- -> picks high internal coherence!)
    vx, vy, vw, vh = sx + sw + 0.22, hy, 0.90, 1.12
    ax.text(vx + vw / 2, vy + vh + 0.15, "4. Signed Lobe", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=INK, zorder=4)
    rbox(ax, vx, vy, vw, vh, fc="#FFFFFF", ec="#CBD5E1", lw=0.75, r=0.04, zorder=3)
    vy_mid = vy + 0.44
    ax.plot([vx + 0.06, vx + vw - 0.06], [vy_mid, vy_mid], color="#94A3B8", lw=0.65, zorder=4)
    vvals = [-0.21, -0.20, -0.18, -0.22, -0.17, -0.19, 0.45, 0.47, 0.44, 0.46]
    for k, vv in enumerate(vvals):
        bx = vx + 0.075 + k * 0.076
        bh = vv * 0.78
        col = C_BYZ if vv > 0 else C_HON
        if bh >= 0:
            ax.add_patch(Rectangle((bx, vy_mid), 0.054, bh, fc=col, ec="none", zorder=4))
        else:
            ax.add_patch(Rectangle((bx, vy_mid + bh), 0.054, -bh, fc=col, ec="none", zorder=4))
    ax.text(vx + vw * 0.50, vy + vh - 0.14, r"$\mathbf{v}_1^+$ ($\bar\rho\!=\!0.92$)", ha="center", va="center",
            fontsize=5.55, fontweight="bold", color=C_BYZ, zorder=5)
    ax.text(vx + vw * 0.36, vy + 0.14, r"$\mathbf{v}_1^-$ ($\bar\rho\!\approx\!0$)", ha="center", va="center",
            fontsize=5.15, color=C_HON, fontweight="bold", zorder=5)
    ax.text(vx + vw / 2, vy - 0.13, "No gate inversion", ha="center", va="center",
            fontsize=5.7, color=C_B2, fontweight="semibold")

    # Compact footer chip
    rbox(ax, b2x + 0.14, b2y + 0.12, b2w - 0.28, 0.34, fc=C_B2_LT, ec=C_B2_BD, lw=0.85, r=0.07, zorder=3)
    ax.text(b2x + b2w / 2, b2y + 0.29,
            r"Zero-baseline suspicion $c_i^{(t)} = 1 - e^{-\beta s_i^{(t)}} \in [0,1]$   (Lemma 1 · Thm. 2)",
            ha="center", va="center", fontsize=6.6, fontweight="semibold", color=INK, zorder=4)

    # Arrow: Block II -> Block III
    arrow_h(ax, b2x + b2w + 0.03, 9.64, 2.67, color=C_B2, lw=1.7)
    ax.text(9.49, 2.86, r"$c_i^{(t)}$" + "\n" + r"$R^{\mathrm{raw}}$", ha="center", va="bottom",
            fontsize=6.4, color=C_B2, fontweight="bold", linespacing=1.15)

    # =========================================================================
    # BLOCK III (-> C3): BLUE Geometric Consensus & Temporal Reputation
    # =========================================================================
    b3x, b3y, b3w, b3h = 9.67, 1.06, 2.74, 3.22
    rbox(ax, b3x, b3y, b3w, b3h, fc="#FFFFFF", ec=C_B3_BD, lw=1.35, r=0.14, zorder=2)
    top_bar(ax, b3x, b3y, b3w, b3h, 0.48, C_B3, r=0.14)
    ax.text(b3x + 0.14, b3y + b3h - 0.15, "Block III", ha="left", va="center",
            fontsize=9.3, fontweight="bold", color="white", zorder=5)
    rbox(ax, b3x + b3w - 0.72, b3y + b3h - 0.25, 0.58, 0.20, fc="#CCFBF1", ec="none", r=0.06, zorder=5)
    ax.text(b3x + b3w - 0.43, b3y + b3h - 0.15, r"$\rightarrow$ C3", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=C_B3, zorder=6)
    ax.text(b3x + 0.14, b3y + b3h - 0.35, "BLUE Consensus & Reputation", ha="left", va="center",
            fontsize=7.3, color="#CCFBF1", zorder=5)

    # Step 1: Gauss-Markov BLUE balancing bar (visual before/after Phi weight!)
    ax.text(b3x + 0.14, b3y + 2.54, "1. BLUE Family Re-weighting", ha="left", va="center",
            fontsize=7.5, fontweight="bold", color=INK, zorder=4)
    rbox(ax, b3x + 0.14, b3y + 2.04, b3w - 0.28, 0.38, fc=SOFT_BG, ec="#E2E8F0", lw=0.75, r=0.06, zorder=3)
    # 5 mini bars (Q, L, M, D, Phi×2) showing balanced weights
    bar_labels = ["Q", "L", "M", "D", "Phi×2"]
    bar_naive  = [0.16, 0.16, 0.15, 0.14, 0.37]
    bar_blue   = [0.19, 0.18, 0.18, 0.14, 0.30]
    for k, (bl, vn, vb) in enumerate(zip(bar_labels, bar_naive, bar_blue)):
        bx = b3x + 0.28 + k * 0.46
        ax.add_patch(Rectangle((bx, b3y + 2.13), 0.13, vn * 0.62, fc="#CBD5E1", ec="none", zorder=4))
        ax.add_patch(Rectangle((bx + 0.14, b3y + 2.13), 0.13, vb * 0.62, fc=C_B3, ec="none", zorder=4))
        ax.text(bx + 0.135, b3y + 2.085, bl, ha="center", va="center", fontsize=5.1, color=SLATE, zorder=4)
    ax.text(b3x + b3w - 0.20, b3y + 2.365, "0 params (Prop. 2)", ha="right", va="center",
            fontsize=5.2, color=C_B3, fontweight="bold", zorder=4)

    # Step 2: Mini 2D Geometric Median + Huber-KKT geo_vote plot
    ax.text(b3x + 0.14, b3y + 1.84, r"2. GeoMedian $\mathbf{z}^*$ & KKT geo_vote", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color=INK, zorder=4)
    gx, gy, gw, gh = b3x + 0.14, b3y + 0.66, b3w - 0.28, 1.06
    rbox(ax, gx, gy, gw, gh, fc="#FFFFFF", ec="#CBD5E1", lw=0.8, r=0.08, zorder=3)

    # Soft halo around honest winning cluster G1
    hon_pts = [(gx + 0.56, gy + 0.66), (gx + 0.80, gy + 0.80), (gx + 0.96, gy + 0.52),
               (gx + 0.62, gy + 0.36), (gx + 0.84, gy + 0.42)]
    zx, zy = gx + 0.77, gy + 0.57
    halo = Circle((zx, zy), 0.36, fc="#CCFBF1", ec=C_B3, lw=0.8, ls="--", alpha=0.55, zorder=3)
    ax.add_patch(halo)
    # 1 honest outlier
    ax.scatter([gx + 1.32], [gy + 0.82], s=32, c=C_HON, edgecolors="white", lw=0.6, alpha=0.75, zorder=5)
    # Tight suppressed colluder cluster on the right (tiny faded red X's!)
    byz_pts = [(gx + 1.98, gy + 0.34), (gx + 2.08, gy + 0.40), (gx + 2.03, gy + 0.27), (gx + 2.12, gy + 0.32)]
    ax.add_patch(Circle((gx + 2.05, gy + 0.33), 0.20, fc="#FEE2E2", ec="#FCA5A5", lw=0.75, ls=":", alpha=0.75, zorder=3))
    for px, py in byz_pts:
        ax.scatter([px], [py], s=22, marker="x", c=C_BYZ, lw=1.1, alpha=0.65, zorder=5)
    ax.text(gx + 2.05, gy + 0.61, r"$\mathcal{B}$ ($w_j\!\approx\!0$)", ha="center", va="center",
            fontsize=5.6, color=C_BYZ, fontweight="bold", zorder=5)

    # Rays from honest points to z*
    for px, py in hon_pts:
        ax.plot([px, zx], [py, zy], color=C_B3, lw=0.7, alpha=0.55, zorder=4)
        ax.scatter([px], [py], s=42, c=C_HON, edgecolors="white", lw=0.7, zorder=5)
    # Geometric median star z*
    ax.scatter([zx], [zy], s=110, marker="*", c="#F59E0B", edgecolors=INK, lw=0.7, zorder=6)
    ax.text(zx - 0.02, zy - 0.16, r"$\mathbf{z}^*$", ha="center", va="top",
            fontsize=6.8, fontweight="bold", color=INK, zorder=6)
    ax.text(gx + 0.12, gy + 0.91, r"$\mathcal{G}_{c^*}$ wins", ha="left", va="center",
            fontsize=5.65, fontweight="bold", color=C_B3, zorder=5)
    ax.text(gx + gw - 0.10, gy + 0.90, "Thm. 1 · Cor. 1", ha="right", va="center",
            fontsize=5.2, color=MUTED, zorder=5)

    # Step 3: Penalty-only MWU footer chip + sleek feedback arrow on right edge
    rbox(ax, b3x + 0.14, b3y + 0.12, b3w - 0.28, 0.36, fc=C_B3_LT, ec=C_B3_BD, lw=0.85, r=0.07, zorder=3)
    ax.text(b3x + b3w / 2, b3y + 0.30,
            r"3. Penalty-only MWU ($\ell_i \leq 0$, Thm. 3)",
            ha="center", va="center", fontsize=6.6, fontweight="semibold", color=INK, zorder=4)

    # Clean orthogonal feedback loop inside Block III right gutter (MWU -> BLUE)
    fx = b3x + b3w - 0.06
    ax.plot([b3x + b3w - 0.14, fx, fx], [b3y + 0.30, b3y + 0.30, b3y + 2.23],
            color=C_B3, lw=1.05, zorder=5)
    ax.annotate("", xy=(b3x + b3w - 0.14, b3y + 2.23), xytext=(fx, b3y + 2.23),
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22",
                                color=C_B3, lw=1.05, shrinkA=0, shrinkB=0), zorder=5)
    ax.text(fx - 0.01, b3y + 1.25, r"$\boldsymbol{\pi}^{(t+1)}$", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=C_B3, rotation=90,
            bbox=dict(fc="white", ec="none", pad=0.8), zorder=6)

    # Subtle skip wire carrying clusters {G_c} from Block I -> Block III underneath Block II
    sy_skip = 0.96
    ax.plot([b1x + b1w / 2, b1x + b1w / 2, b3x + b3w / 2],
            [b1y, sy_skip, sy_skip], color=C_B1, lw=1.0, ls="--", zorder=1)
    ax.annotate("", xy=(b3x + b3w / 2, b3y), xytext=(b3x + b3w / 2, sy_skip),
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22",
                                color=C_B1, lw=1.0, shrinkA=0, shrinkB=0), zorder=2)
    ax.text(7.39, sy_skip, r"  clusters $\{\mathcal{G}_c^{(t)}\}$ & $\mathbf{e}_i^{(t)}$  ",
            ha="center", va="center", fontsize=6.1, color=C_B1, fontweight="semibold",
            bbox=dict(fc=SOFT_BG, ec="none", pad=0.4), zorder=3)

    # =========================================================================
    # RIGHT RAIL: Consensus Output Pill
    # =========================================================================
    arrow_h(ax, b3x + b3w + 0.03, 12.88, 2.67, color=INK, lw=1.7)
    ox, oy, ow, oh = 12.91, 1.94, 1.14, 1.46
    rbox(ax, ox, oy, ow, oh, fc=INK, ec=INK, lw=1.0, r=0.16, zorder=3)
    ax.text(ox + ow / 2, oy + 1.07, "Consensus\nOutput", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="white", linespacing=1.18, zorder=4)
    ax.text(ox + ow / 2, oy + 0.56, r"$\hat{y}^{(t)}$", ha="center", va="center",
            fontsize=14.0, fontweight="bold", color="#5EEAD4", zorder=4)
    ax.text(ox + ow / 2, oy + 0.22, "Discrete or\nFree-Text", ha="center", va="center",
            fontsize=6.1, color="#CBD5E1", linespacing=1.15, zorder=4)

    # =========================================================================
    # BOTTOM OPTIONAL DEBATE RIBBON (1 ultra-clean line)
    # =========================================================================
    dy = 0.20
    rbox(ax, 0.14, dy, 13.91, 0.42, fc="#FFFFFF", ec="#94A3B8", lw=0.9, ls="--", r=0.10, zorder=2)
    ax.text(
        7.10, dy + 0.21,
        r"Optional Multi-Round Debate:   cold-start guard ($\lambda_1 > \tau_{\mathrm{GOE}}$)   $\rightarrow$   broadcast only Top-$K$ messages by $w_i^{(t)}$   (halves prompt tokens, cuts flip rate $2.7\times$)",
        ha="center", va="center", fontsize=7.0, fontweight="semibold", color=SLATE, zorder=3,
    )
    # Dashed connectors up from Block III down to ribbon and back up to Input Pool
    ax.plot([b3x + b3w * 0.72, b3x + b3w * 0.72], [b3y, dy + 0.42], color="#64748B", lw=0.95, ls=":", zorder=1)
    ax.annotate("", xy=(lx + lw_box / 2, ly), xytext=(lx + lw_box / 2, dy + 0.42),
                arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.25",
                                color="#64748B", lw=1.0, ls=":", shrinkA=0, shrinkB=0), zorder=2)

    out_pdf = OUT_DIR / "fig1_architecture.pdf"
    out_png = OUT_DIR / "fig1_architecture.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_png, dpi=320, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved: {out_pdf} ({out_pdf.stat().st_size/1024:.1f} KB)")
    print(f"Saved: {out_png} ({out_png.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    build()
