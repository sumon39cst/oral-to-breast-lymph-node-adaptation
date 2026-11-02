"""Detailed architecture figure of TACT (Figure 2 of the paper)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import cfg

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, PANEL = "#1f1f1e", "#55554f", "#f5f6f8"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "mathtext.fontset": "dejavusans"})

fig, ax = plt.subplots(figsize=(7.5, 8.6))
ax.set_xlim(0, 150)
ax.set_ylim(0, 172)
ax.axis("off")


def panel(x, y, w, h, tag, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.5", fc=PANEL, ec="#c9ccd2",
                                lw=0.9))
    ax.text(x + 2, y + h - 2.2, f"({tag}) {title}", fontsize=8.6, fontweight="bold", color=INK, va="top")


def box(x, y, w, h, title, body="", ec=INK2, fc="white", lw=1.0, tfs=7.4, bfs=6.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fc, ec=ec, lw=lw))
    if body:
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=bfs, color=INK2, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=INK,
                linespacing=1.3)


def arrow(p0, p1, color=INK2, lw=1.1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0))


def line(xs, ys, color=INK2, lw=1.1):
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="miter")


# ============================================================ (a) inputs and frozen encoders
panel(2, 128, 146, 42, "a", "Inputs and frozen encoders")
box(5, 151, 30, 11, "Oral images", "23,290 (labels used)")
box(5, 138.5, 30, 11, "Lymph-node patches", "19,500 unlabelled pool")
box(5, 130, 30, 7.5, "Text prompts  $t^{-}$, $t^{+}$", tfs=6.8)
box(48, 149, 34, 13, "Phikon-v2", "ViT-L/16, frozen\n1,024-d embedding", ec=ORANGE, lw=1.4)
box(48, 135, 34, 12, "PLIP image encoder", "ViT-B/32, frozen\n512-d, L2-normalised", ec=BLUE, lw=1.4)
box(48, 130, 34, 4.2, "PLIP text encoder (frozen)", ec=BLUE, lw=1.4, tfs=6.4)
box(96, 152, 49, 10, "$f_{\\mathrm{P2}}(x) \\in \\mathbb{R}^{1024}$", "Phikon-v2 view (oral and lymph node)")
box(96, 139.5, 49, 10, "$g(x) \\in \\mathbb{R}^{512}$", "PLIP view (oral and lymph node)")
box(96, 130, 49, 7.8, "$w_0 = t^{+} - t^{-}$,  $u = w_0/\\|w_0\\|$", tfs=7)
line([35, 41], [156.5, 156.5])
line([35, 41], [144, 144])
line([41, 41], [141, 156.5])                       # both image sets feed both image encoders
arrow((41, 155.5), (48, 155.5))
arrow((41, 141), (48, 141))
arrow((35, 133.7), (48, 132.1))
arrow((82, 155.5), (96, 157))
arrow((82, 141), (96, 144.5))
arrow((82, 132.1), (96, 133.9))

# ============================================================ (b) teacher 1
panel(2, 82, 72, 43, "b", "Teacher 1: oral-refined text anchor")
ax.add_patch(FancyBboxPatch((6, 102), 64, 17, boxstyle="round,pad=0,rounding_size=1.4", fc="white", ec=BLUE,
                            lw=1.3))
ax.text(38, 117.2, "Refinement on oral PLIP embeddings", ha="center", va="top", fontsize=7.4, fontweight="bold",
        color=INK)
ax.text(38, 110.2, "$\\min_{\\delta,a,b}\\ \\sum_i \\ell_w\\left(y_i,\\ a\\,g(x_i)^{\\top}(u+\\delta)+b\\right)"
        "+\\lambda\\|\\delta\\|^2$", ha="center", va="center", fontsize=6.9, color=INK2)
ax.text(38, 104.4, "$\\ell_w$: class-weighted logistic loss; solved with L-BFGS", ha="center", va="center",
        fontsize=6.2, color=INK2)
box(6, 86, 30, 13, "Selected", "prompts: lymphocytes /\ntumor cells; $\\lambda = 1$", bfs=6.3)
box(40, 86, 30, 13, "Anchor score", "$s_1(x) = g(x)^{\\top}(u+\\delta)$", ec=BLUE, lw=1.3)
arrow((55, 102), (55, 99))

# ============================================================ (c) teacher 2
panel(77, 82, 71, 43, "c", "Teacher 2: domain-adversarial oral teacher")
box(80, 104, 21, 14, "Feature MLP $F$", "1024 → 256 → 128\nReLU, dropout 0.2", ec=ORANGE, lw=1.3, bfs=6.0)
box(110, 110, 35, 8.5, "Head $C$: 128 → 1", "BCE on oral labels", ec=ORANGE, lw=1.3, bfs=6.2)
box(110, 96, 35, 11, "Discriminator $D$", "128 → 64 → 1\noral vs lymph node", bfs=6.2)
box(80, 85, 21, 15, "Inputs", "oral (labelled) +\nunlabelled pool\n(3 seeds)", bfs=6.0)
box(110, 85, 35, 8.5, "$s_2(x) = C(F(f_{\\mathrm{P2}}(x)))$", ec=ORANGE, lw=1.3, tfs=6.8)
arrow((90.5, 100), (90.5, 104))
arrow((101, 114), (110, 114))
arrow((101, 106.5), (110, 101.5))
ax.text(105.6, 107.6, "GRL", fontsize=5.8, color=ORANGE, ha="center", va="center", fontweight="bold")
line([145, 146.8, 146.8], [114, 114, 89.25])
arrow((146.8, 89.25), (145, 89.25))

# ============================================================ (d) dual anchor + co-training
panel(2, 18, 146, 61, "d", "Dual anchor and co-training")
box(50, 63, 50, 10, "Dual anchor  $s_0 = \\frac{1}{2}\\,[\\,z(s_1) + z(s_2)\\,]$",
    "$z(\\cdot)$: standardised on the unlabelled pool", fc="#eef4fc", ec=BLUE, lw=1.4, tfs=7, bfs=6.1)
arrow((64, 86), (64, 73))                          # teacher 1 -> dual anchor
line([127.5, 127.5, 88], [85, 77, 77])             # teacher 2 -> dual anchor
arrow((88, 77), (88, 73))

box(6, 40, 38, 17, "Pseudo-labelling",
    "rank pool by teacher $T_r$\ntop $f_r$ → 1, bottom $f_r$ → 0\n$f_r = f_0 + 0.1\\,(r-1)$",
    ec=GREEN, lw=1.3, bfs=6.3)
box(56, 46, 38, 12, "Student A (Phikon-v2 view)", "logistic regression, $C$\n→ score $s_A$",
    ec=ORANGE, lw=1.3, tfs=6.8, bfs=6.2)
box(56, 31, 38, 12, "Student B (PLIP view)", "logistic regression, $C$\n→ score $s_B$",
    ec=BLUE, lw=1.3, tfs=6.8, bfs=6.2)
box(106, 38, 39, 14, "Next teacher",
    "$T_{r+1} = \\mathrm{mean}\\,[\\,z(s_0),\\ z(s_A),\\ z(s_B)\\,]$", ec=GREEN, lw=1.3, bfs=6.4)
line([75, 75, 25, 25], [63, 60.5, 60.5, 57.6])
arrow((25, 57.6), (25, 57))
ax.text(36, 62.2, "$T_1 = s_0$", fontsize=6.4, color=INK2, ha="center")
arrow((44, 50), (56, 52))
arrow((44, 46), (56, 37))
arrow((94, 52), (106, 47))
arrow((94, 37), (106, 43))
line([125.5, 125.5, 4, 4], [38, 23, 23, 48], color=GREEN, lw=1.2)     # loop back to pseudo-labelling
arrow((4, 48), (6, 48), color=GREEN, lw=1.2)
ax.text(75, 24.6, "repeat for $R$ rounds", fontsize=6.4, color=GREEN, ha="center")
ax.text(8, 31.5, "Selected: $f_0 = 0.1$\n(1,950 patches per class),\n$R = 2$, $C = 10^{-3}$",
        fontsize=6.0, color=INK2, va="center", linespacing=1.35)

# ============================================================ output
box(24, 2, 102, 12, "Output:  $s(x) = \\mathrm{mean}\\,[\\,z(s_0),\\ z(s_A^{(R)}),\\ z(s_B^{(R)})\\,]$",
    "threshold = Youden-optimal point on the 500-patch validation fold  →  metastasis probability",
    fc="#eef4fc", ec=BLUE, lw=1.6, tfs=7.4, bfs=6.4)
line([140, 140], [38, 8])
arrow((140, 8), (126, 8))
ax.text(141.5, 30, "after round $R$", fontsize=6.0, color=INK2, rotation=90, va="center")

for ext in ("png", "pdf"):
    fig.savefig(cfg.FIG / f"Fig2_TACT_architecture.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
print("ok")
