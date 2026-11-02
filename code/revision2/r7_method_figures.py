"""Revision copy (labels: prediction score; revised scores).
Illustrated Figures 1 (overview) and 2 (architecture) of the TACT paper, built from real data:
oral and lymph node thumbnails, real PLIP / Phikon-v2 embedding strips, the real dual-anchor score
distribution of the unlabelled pool and the patches it actually pseudo-labelled."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import json

import rcfg
from rcfg import RPRED
from pathlib import Path
RFIG = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_2\figures")   # revision 2 output
from rcfg import cfg
from common import PLIP_DIR

BLUE, ORANGE, GREEN, RED, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#d1495b", "#7a5195"
INK, INK2, PANEL, LINE = "#1f1f1e", "#55554f", "#f5f6f8", "#c9ccd2"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "mathtext.fontset": "dejavusans"})

# ------------------------------------------------------------------ data
dev = pd.read_csv(cfg.DEV_INDEX)
XO = np.load(cfg.FIRST / "dataset" / "cache" / "dev_256.npy", mmap_mode="r")
XA = np.load(cfg.FIRST / "dataset" / "cache" / "pcam_adapt_x.npy", mmap_mode="r")
XT = np.load(cfg.FIRST / "dataset" / "cache" / "pcam_test_x.npy", mmap_mode="r")
E_PLIP_O = np.load(PLIP_DIR / "oral_dev_embed.npy", mmap_mode="r")
E_PLIP_A = np.load(cfg.FIRST / "result_prediction" / "revision" / "plip_pcam_adapt_embed.npy", mmap_mode="r")
E_P2_A = np.load(cfg.FEATURES / "phikon_v2" / "pcam_adapt.npy", mmap_mode="r")
_Z = np.load(RPRED / "main_scores.npz")
_SC = dict(zip(_Z["names"], _Z["s"]))
S0 = _SC["Dual anchor (refined text + DANN), no iteration"][:20000]
VAL = np.load(cfg.WORK / "target_val_idx.npy")
POOL = np.setdiff1d(np.arange(len(S0)), VAL)
_T = json.loads((RPRED / "main_thresholds.json").read_text())["TACT (full)"]["youden"]
_F = _SC["TACT (full)"]
P_TEST = 1 / (1 + np.exp(-np.clip(4 * (_F[20000:40000] - _T) / _F[:20000].std(), -30, 30)))   # prediction score

ORAL_N, ORAL_T = [526, 164, 2293, 7932], [21112, 23215, 20589, 4462]
ORD = POOL[np.argsort(S0[POOL])]
K = int(0.1 * len(POOL))


def tissue(i, arr):
    im = np.asarray(arr[i], dtype=np.float32)
    return im.mean() < 175 and (im.std(-1).mean() > 18)


BOT = [i for i in ORD[:K] if tissue(i, XA)][:6]
TOP = [i for i in ORD[::-1][:K] if tissue(i, XA)][:6]
rng = np.random.default_rng(3)
UNL = [i for i in rng.choice(POOL, 60, replace=False) if tissue(i, XA)][:6]
OUT_HI = [i for i in np.argsort(-P_TEST)[:400] if tissue(i, XT)][:2]
OUT_LO = [i for i in np.argsort(P_TEST)[:4000] if tissue(i, XT)][:1]


# ------------------------------------------------------------------ drawing helpers
def new(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xl)
    ax.set_ylim(0, yl)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def img(ax, im, x, y, s, ec="white", lw=0.8, z=3):
    ax.imshow(np.asarray(im), extent=(x, x + s, y, y + s), zorder=z, interpolation="lanczos")
    ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=ec, lw=lw, zorder=z + 0.1))


def stack(ax, ims, x, y, s, dx=1.1, dy=1.1, ec="white"):
    """Slightly offset stack of tiles, back to front."""
    for k, im in enumerate(ims[::-1]):
        j = len(ims) - 1 - k
        ax.add_patch(Rectangle((x + j * dx + 0.35, y - j * dy - 0.35), s, s, fc="#00000022", ec="none", zorder=2))
        img(ax, im, x + j * dx, y - j * dy, s, ec=ec, z=3 + k * 0.2)


def tag(ax, x, y, text, fc, fs=5.6, color="white"):
    ax.text(x, y, text, fontsize=fs, color=color, fontweight="bold", ha="center", va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.4", fc=fc, ec="none"))


def rbox(ax, x, y, w, h, ec=LINE, fc="white", lw=1.0, r=1.4, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def encoder(ax, x, y, w, h, color, name, sub):
    """Trapezoid (wide input, narrow output) with transformer-block stripes."""
    pts = [(x, y), (x, y + h), (x + w, y + h * 0.78), (x + w, y + h * 0.22)]
    ax.add_patch(Polygon(pts, closed=True, fc=color + "22", ec=color, lw=1.3, zorder=3))
    for k in range(1, 6):
        xx = x + w * k / 6
        top = y + h - (h * 0.22) * k / 6
        bot = y + (h * 0.22) * k / 6
        ax.plot([xx, xx], [bot + 0.6, top - 0.6], color=color, lw=0.6, alpha=0.55, zorder=3.2)
    ax.text(x + w / 2, y + h / 2 + 1.2, name, ha="center", va="center", fontsize=6.8, fontweight="bold", color=INK,
            zorder=4)
    ax.text(x + w / 2, y + h / 2 - 1.9, sub, ha="center", va="center", fontsize=5.3, color=INK2, zorder=4)
    rbox(ax, x + w * 0.2, y + h + 0.5, w * 0.6, 2.6, ec=INK2, fc="white", lw=0.6, r=0.8, z=4)
    ax.text(x + w / 2, y + h + 1.8, "frozen", ha="center", va="center", fontsize=5.0, color=INK2, zorder=5)


def emb(ax, vec, x, y, w, h, cmap, n=24):
    v = np.asarray(vec, dtype=np.float32)[:n]
    v = (v - v.min()) / (np.ptp(v) + 1e-9)
    ax.imshow(v[None, :], extent=(x, x + w, y, y + h), cmap=cmap, aspect="auto", zorder=4)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=INK2, lw=0.5, zorder=4.1))


def arrow(ax, p0, p1, color=INK2, lw=1.1, rad=0.0, z=6, ms=8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def line(ax, xs, ys, color=INK2, lw=1.1, z=5):
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_joinstyle="miter")


def bubble(ax, x, y, w, h, text, color):
    rbox(ax, x, y, w, h, ec=color, fc="white", lw=1.0, r=1.6, z=3)
    ax.add_patch(Polygon([(x + w - 3, y), (x + w - 0.5, y - 1.6), (x + w - 5.5, y)], closed=True, fc="white",
                         ec=color, lw=1.0, zorder=3))
    ax.plot([x + w - 5.4, x + w - 3.1], [y, y], color="white", lw=1.4, zorder=3.1)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=5.4, color=INK, style="italic",
            zorder=4, linespacing=1.15)


def histogram(ax, x, y, w, h, frac=0.1):
    s = S0[POOL]
    lo, hi = np.percentile(s, [0.5, 99.5])
    edges = np.linspace(lo, hi, 41)
    cnt, _ = np.histogram(np.clip(s, lo, hi), edges)
    cnt = cnt / cnt.max()
    qlo, qhi = np.quantile(s, [frac, 1 - frac])
    bw = w / 40
    for k in range(40):
        c = edges[k] + (edges[1] - edges[0]) / 2
        col = GREEN if c <= qlo else RED if c >= qhi else "#b9bcc4"
        ax.add_patch(Rectangle((x + k * bw, y), bw * 0.9, cnt[k] * h, fc=col, ec="none", zorder=4))
    ax.plot([x, x + w], [y, y], color=INK2, lw=0.7, zorder=4)
    return qlo, qhi


def panel(ax, x, y, w, h, title):
    rbox(ax, x, y, w, h, ec=LINE, fc=PANEL, lw=0.9, r=2.4, z=0.5)
    ax.text(x + 1.8, y + h - 1.6, title, fontsize=7.6, fontweight="bold", color=INK, va="top", zorder=6)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(RFIG / f"{name}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ================================================================== Figure 1: overview
def figure1():
    fig, ax = new(7.5, 4.15, 180, 100)
    panel(ax, 1, 1, 40, 97, "Inputs")
    panel(ax, 44, 1, 31, 97, "Frozen encoders")
    panel(ax, 78, 1, 46, 97, "Teachers → dual anchor")
    panel(ax, 127, 1, 52, 97, "Co-training → output")

    # inputs
    ax.text(3, 89.5, "Oral source (labelled)", fontsize=6.3, fontweight="bold", color=INK)
    stack(ax, [XO[i] for i in ORAL_N[:3]], 3.5, 76, 11, dx=2.2, dy=1.6)
    tag(ax, 9, 74.6, "Normal", GREEN)
    stack(ax, [XO[i] for i in ORAL_T[:3]], 22.5, 76, 11, dx=2.2, dy=1.6)
    tag(ax, 28, 74.6, "OSCC", RED)
    ax.text(3, 63.5, "Lymph-node pool (unlabelled)", fontsize=6.3, fontweight="bold", color=INK)
    for k, i in enumerate(UNL[:6]):
        xx, yy = 3.5 + (k % 3) * 12.3, 49.5 - (k // 3) * 12.3
        img(ax, XA[i], xx, yy, 11)
        tag(ax, xx + 9.4, yy + 9.6, "?", "#6b6b66", fs=5.2)
    ax.text(3, 23, "Text prompts (PLIP)", fontsize=6.3, fontweight="bold", color=INK)
    bubble(ax, 3, 12.5, 35, 7.6, "“an H&E image of metastatic\ncarcinoma in a lymph node”", RED)
    bubble(ax, 3, 3, 35, 7.2, "“an H&E image of benign\nlymphoid tissue”", GREEN)

    # encoders
    encoder(ax, 47, 64, 25, 20, ORANGE, "Phikon-v2", "ViT-L/16 · 1,024-d")
    encoder(ax, 47, 33, 25, 20, BLUE, "PLIP image", "ViT-B/32 · 512-d")
    encoder(ax, 47, 6, 25, 15, BLUE, "PLIP text", "transformer · 512-d")
    emb(ax, E_P2_A[UNL[0]], 50, 60.2, 19, 2.2, "Oranges")
    emb(ax, E_PLIP_A[UNL[0]], 50, 29.2, 19, 2.2, "Blues")
    ax.text(59.5, 57.2, "embedding $f(x)$", fontsize=5.0, color=INK2, ha="center")
    ax.text(59.5, 26.2, "embedding $g(x)$", fontsize=5.0, color=INK2, ha="center")
    line(ax, [41.6, 44.6], [80, 80])
    line(ax, [44.6, 44.6], [43, 80])
    arrow(ax, (44.6, 74), (47, 74))
    arrow(ax, (44.6, 43), (47, 43))
    line(ax, [38.5, 41.6], [80, 80])
    line(ax, [38.5, 41.6], [44, 44])
    arrow(ax, (38.5, 11.5), (47, 13.5))

    # teachers (domain-adversarial on top, next to Phikon-v2; text anchor next to PLIP)
    rbox(ax, 80, 68, 42, 21, ec=ORANGE, lw=1.2, z=2)
    ax.text(101, 87.4, "Teacher 2 · domain-adversarial", fontsize=5.8, fontweight="bold", color=INK,
            ha="center", va="top", zorder=6)
    layers = [(84, 5), (90, 4), (96, 3)]                # tiny MLP
    pts = {}
    for li, (lx, n) in enumerate(layers):
        ys = np.linspace(70.5, 80.5, n)
        pts[li] = [(lx, yy) for yy in ys]
        for q in pts[li]:
            ax.add_patch(plt.Circle(q, 0.75, fc="white", ec=ORANGE, lw=0.8, zorder=6))
    for k in range(2):
        for q1 in pts[k]:
            for q2 in pts[k + 1]:
                ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color=ORANGE, lw=0.3, alpha=0.6, zorder=5)
    arrow(ax, (97, 78.5), (102, 79.5), color=ORANGE, lw=0.9, ms=6)
    arrow(ax, (97, 72.5), (102, 71.5), color=INK2, lw=0.9, ms=6)
    ax.text(102.8, 79.6, "OSCC vs normal\n(oral labels)", fontsize=5.0, color=INK2, va="center", zorder=6)
    ax.text(102.8, 71.4, "oral vs node\n(gradient reversal)", fontsize=5.0, color=INK2, va="center", zorder=6)

    rbox(ax, 80, 44, 42, 21, ec=BLUE, lw=1.2, z=2)
    ax.text(101, 63.4, "Teacher 1 · oral-refined text anchor", fontsize=5.4, fontweight="bold", color=INK,
            ha="center", va="top", zorder=6)
    ox, oy = 83, 46.5                                    # vector diagram: w0 and w0 + delta
    arrow(ax, (ox, oy), (ox + 11, oy + 9), color=INK2, lw=1.0, ms=6)
    arrow(ax, (ox, oy), (ox + 13.5, oy + 5.5), color=BLUE, lw=1.4, ms=6)
    ax.plot([ox + 11, ox + 13.5], [oy + 9, oy + 5.5], color=BLUE, lw=0.8, ls=":", zorder=6)
    ax.text(ox + 4, oy + 8.8, "$w_0$", fontsize=6, color=INK2)
    ax.text(ox + 9.5, oy + 0.6, "$w_0+\\delta$", fontsize=6, color=BLUE)
    ax.text(105, 52.5, "$\\delta$ fitted on oral\nlabels, kept small\nby $\\lambda\\|\\delta\\|^2$",
            fontsize=5.1, color=INK2, ha="left", va="center", zorder=6, linespacing=1.25)

    rbox(ax, 80, 6, 42, 34, ec=PURPLE, lw=1.4, fc="#f6f2fb", z=2)
    ax.text(101, 38.2, "Dual anchor $s_0$", fontsize=6.1, fontweight="bold", color=INK, ha="center", va="top",
            zorder=6)
    ax.text(101, 33.9, "score of every unlabelled patch", fontsize=5.0, color=INK2, ha="center", va="top",
            zorder=6)
    histogram(ax, 84, 14, 34, 14)
    ax.text(84.5, 10.4, "most confident\nnormal (10%)", fontsize=5.0, color=GREEN, va="center")
    ax.text(117.5, 10.4, "most confident\nmetastasis (10%)", fontsize=5.0, color=RED, va="center", ha="right")
    arrow(ax, (72, 74), (80, 77))                     # Phikon-v2 -> teacher 2
    arrow(ax, (72, 43), (80, 53))                     # PLIP image -> teacher 1
    arrow(ax, (72, 13.5), (80, 49))                   # PLIP text -> teacher 1
    arrow(ax, (101, 44), (101, 40))                   # teacher 1 -> dual
    line(ax, [122, 123.6, 123.6, 101], [78, 78, 42, 42])   # teacher 2 -> dual (joins)
    ax.add_patch(plt.Circle((101, 42), 0.55, fc=INK2, zorder=7))

    # co-training
    ax.text(129, 89.5, "Pseudo-labelled lymph-node patches", fontsize=6.3, fontweight="bold", color=INK)
    for k, i in enumerate(TOP[:4]):
        img(ax, XA[i], 129.5 + k * 9.6, 78, 8.8, ec=RED, lw=1.4)
    for k, i in enumerate(BOT[:4]):
        img(ax, XA[i], 129.5 + k * 9.6, 67.5, 8.8, ec=GREEN, lw=1.4)
    tag(ax, 171.5, 82.4, "1", RED, fs=5.2)
    tag(ax, 171.5, 71.9, "0", GREEN, fs=5.2)
    line(ax, [122, 126, 126], [22, 22, 72])
    arrow(ax, (126, 72), (129, 72))

    rbox(ax, 129, 44, 22, 18, ec=ORANGE, lw=1.2, z=2)
    rbox(ax, 154, 44, 22, 18, ec=BLUE, lw=1.2, z=2)
    for x0, col, nm, vv in ((129, ORANGE, "Student A", "Phikon-v2 view"), (154, BLUE, "Student B", "PLIP view")):
        ax.text(x0 + 11, 59.5, nm, fontsize=6.2, fontweight="bold", color=INK, ha="center", va="top", zorder=6)
        ax.text(x0 + 11, 55.3, vv, fontsize=5.2, color=INK2, ha="center", va="top", zorder=6)
        xs = np.linspace(x0 + 3, x0 + 19, 30)
        ax.plot(xs, 48.5 + 4.5 / (1 + np.exp(-(xs - x0 - 11) * 0.9)), color=col, lw=1.3, zorder=6)
        ax.text(x0 + 11, 45.6, "logistic regression", fontsize=4.8, color=INK2, ha="center", zorder=6)
    arrow(ax, (140, 67.5), (140, 62))
    arrow(ax, (165, 67.5), (165, 62))
    line(ax, [152.5, 152.5], [44, 38.5], color=GREEN, lw=1.2)
    line(ax, [140, 140, 165, 165], [44, 41, 41, 44], color=GREEN, lw=1.2)
    line(ax, [152.5, 177, 177], [38.5, 38.5, 77.2], color=GREEN, lw=1.2)
    arrow(ax, (177, 77.2), (174.2, 77.2), color=GREEN, lw=1.2)
    ax.text(178.6, 58, "next teacher · repeat $R$ rounds", fontsize=5.0, color=GREEN, rotation=90,
            va="center", ha="center")

    rbox(ax, 129, 4, 47, 31, ec=BLUE, lw=1.6, fc="#eef4fc", z=2)
    ax.text(152.5, 33, "Output on held-out lymph node", fontsize=6.1, fontweight="bold", color=INK, ha="center",
            va="top", zorder=6)
    for k, i in enumerate(OUT_HI[:2] + OUT_LO[:1]):
        xx = 131.5 + k * 15
        img(ax, XT[i], xx, 13, 12)
        p = P_TEST[i]
        col = RED if p >= 0.5 else GREEN
        ax.add_patch(Rectangle((xx, 9), 12, 2, fc="#e3e5ea", ec="none", zorder=4))
        ax.add_patch(Rectangle((xx, 9), 12 * p, 2, fc=col, ec="none", zorder=4.2))
        ax.text(xx + 6, 6.6, f"score {p:.2f}", fontsize=5.2, color=INK, ha="center", va="center", zorder=6)
    arrow(ax, (152.5, 41), (152.5, 35))
    save(fig, "Fig1_TACT_overview_illustrated")


# ================================================================== Figure 2: architecture
def figure2():
    fig, ax = new(7.5, 7.95, 150, 159)
    ax.set_ylim(19, 178)

    # ---- (a)
    panel(ax, 1, 132, 148, 44, "(a) Inputs and frozen encoders")
    stack(ax, [XO[i] for i in ORAL_T[:2] + ORAL_N[:1]], 4, 151, 12, dx=1.8, dy=1.3)
    tag(ax, 10, 149.4, "oral · labelled", INK2, fs=5.0)
    stack(ax, [XA[i] for i in UNL[:3]], 23, 151, 12, dx=1.8, dy=1.3)
    tag(ax, 29, 149.4, "node · unlabelled", INK2, fs=5.0)
    rbox(ax, 3, 134.5, 40, 10, ec=BLUE, fc="white", lw=1.0, r=1.6, z=3)
    ax.text(23, 139.5, "$t^{+}$: “metastatic carcinoma in a lymph node”\n$t^{-}$: “benign lymphoid tissue”",
            fontsize=5.0, color=INK, style="italic", ha="center", va="center", zorder=4, linespacing=1.4)
    encoder(ax, 52, 154, 26, 16, ORANGE, "Phikon-v2", "ViT-L/16")
    encoder(ax, 52, 137, 26, 13.5, BLUE, "PLIP", "image ViT-B/32 + text")
    line(ax, [40, 46], [157, 157])
    line(ax, [46, 46], [145, 162])
    arrow(ax, (46, 162), (52, 162))
    arrow(ax, (46, 145), (52, 145))
    arrow(ax, (43, 139.5), (52, 140.5))
    emb(ax, E_P2_A[UNL[0]], 92, 160, 40, 3.6, "Oranges", n=40)
    emb(ax, E_PLIP_A[UNL[0]], 92, 147.5, 40, 3.6, "Blues", n=40)
    ax.text(92, 165.4, "$f_{\\mathrm{P2}}(x)\\in\\mathbb{R}^{1024}$  (first 40 values of a real patch)",
            fontsize=5.6, color=INK2)
    ax.text(92, 152.9, "$g(x)\\in\\mathbb{R}^{512}$, L2-normalised", fontsize=5.6, color=INK2)
    ax.text(92, 138.4, "$w_0 = t^{+} - t^{-},\\quad u = w_0/\\|w_0\\|$", fontsize=7, color=INK)
    arrow(ax, (80, 162), (91, 162))
    arrow(ax, (80, 145.5), (91, 149.3))
    arrow(ax, (80, 140), (91, 139.6))

    # ---- (b)
    panel(ax, 1, 86, 72, 43, "(b) Teacher 1: oral-refined text anchor")
    ox, oy = 8, 93
    ax.add_patch(plt.Circle((ox, oy), 0.6, fc=INK2, zorder=6))
    for (xx, yy), i, col in zip([(3.5, 106), (9.5, 113), (20, 94), (27, 95.5)],
                                ORAL_T[:2] + ORAL_N[:2], [RED, RED, GREEN, GREEN]):
        img(ax, XO[i], xx, yy, 6.5, ec=col, lw=1.2)
    tag(ax, 9.8, 123.4, "OSCC", RED, fs=4.8)
    tag(ax, 27, 92.0, "normal", GREEN, fs=4.8)
    arrow(ax, (ox, oy), (ox + 18, oy + 25), color=INK2, lw=1.1, ms=7)
    arrow(ax, (ox, oy), (ox + 24, oy + 21), color=BLUE, lw=1.6, ms=7)
    ax.plot([ox + 18, ox + 24], [oy + 25, oy + 21], color=BLUE, lw=0.9, ls=":", zorder=6)
    ax.text(ox + 19, oy + 25.5, "$w_0$", fontsize=6.4, color=INK2)
    ax.text(ox + 19.5, oy + 13.2, "$u+\\delta$", fontsize=6.4, color=BLUE)
    rbox(ax, 36, 102, 35, 22, ec=BLUE, lw=1.2, z=2)
    ax.text(53.5, 122.4, "Penalised refinement", fontsize=6.5, fontweight="bold", color=INK, ha="center",
            va="top", zorder=6)
    # revision 2: same objective as Section 3.4 (a = exp(alpha) > 0, class-weighted loss averaged over n)
    ax.text(53.5, 115.4, "$\\min_{\\delta,\\alpha,b}\\ \\frac{1}{n}\\sum_i \\omega_i\\,\\ell\\left(y_i,\\,"
            " e^{\\alpha} g_i^{\\top}(u+\\delta)+b\\right)$",
            fontsize=5.3, color=INK2, ha="center", va="center", zorder=6)
    ax.text(53.5, 109.6, "$+\\ \\lambda\\|\\delta\\|^2,\\quad a = e^{\\alpha} > 0$", fontsize=5.6, color=INK2,
            ha="center", va="center", zorder=6)
    ax.text(53.5, 105.0, "selected: mean of the five prompt pairs, $\\lambda = 1$", fontsize=4.3,
            color=INK2, ha="center", va="center", zorder=6)
    rbox(ax, 36, 89, 35, 10, ec=BLUE, lw=1.4, fc="#eef4fc", z=2)
    ax.text(53.5, 94, "$s_1(x) = g(x)^{\\top}(u+\\delta)$", fontsize=7, color=INK, ha="center", va="center",
            zorder=6)
    arrow(ax, (53.5, 102), (53.5, 99))

    # ---- (c)
    panel(ax, 76, 86, 73, 43, "(c) Teacher 2: domain-adversarial oral teacher")
    layer_x, sizes, labels = [82, 92, 102], [7, 5, 4], ["1024", "256", "128"]
    nodes = {}
    for li, (lx, n) in enumerate(zip(layer_x, sizes)):
        ys = np.linspace(93, 117, n)
        nodes[li] = [(lx, yy) for yy in ys]
        for q in nodes[li]:
            ax.add_patch(plt.Circle(q, 1.1, fc="white", ec=ORANGE, lw=0.9, zorder=6))
        ax.text(lx, 89.6, labels[li], fontsize=5.4, color=INK2, ha="center")
    for k in range(2):
        for q1 in nodes[k]:
            for q2 in nodes[k + 1]:
                ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color=ORANGE, lw=0.35, alpha=0.55, zorder=5)
    ax.text(92, 121.2, "feature MLP $F$ (ReLU, dropout 0.2)", fontsize=5.6, color=INK2, ha="center")
    rbox(ax, 113, 108, 33, 10, ec=ORANGE, lw=1.2, z=2)
    ax.text(129.5, 113, "head $C$: 128 → 1\nBCE on oral labels", fontsize=5.6, color=INK, ha="center",
            va="center", zorder=6, linespacing=1.3)
    rbox(ax, 113, 94, 33, 10.5, ec=INK2, lw=1.0, z=2)
    ax.text(129.5, 99.2, "discriminator $D$: 128 → 64 → 1\noral vs lymph node", fontsize=5.6,
            color=INK, ha="center", va="center", zorder=6, linespacing=1.3)
    arrow(ax, (103.5, 110), (113, 113))
    arrow(ax, (103.5, 99), (113, 99))
    tag(ax, 108.2, 102.8, "GRL", ORANGE, fs=5.0)
    ax.text(129.5, 89.4, "$s_2(x) = C(F(f_{\\mathrm{P2}}(x)))$, 3 seeds", fontsize=5.8, color=INK, ha="center")

    # ---- (d)
    panel(ax, 1, 40, 148, 43, "(d) Co-training")
    arrow(ax, (42, 89), (42, 77.2))                                     # teacher 1 -> dual anchor
    line(ax, [129.5, 129.5, 48], [88, 80.6, 80.6])                      # teacher 2 -> dual anchor
    arrow(ax, (48, 80.6), (48, 77.2))
    rbox(ax, 4, 50, 46, 27, ec=PURPLE, lw=1.3, fc="#f6f2fb", z=2)
    ax.text(27, 75, "dual anchor $s_0 = \\frac{1}{2}[z(s_1) + z(s_2)]$", fontsize=6.0, color=INK, ha="center",
            va="top", zorder=6)
    histogram(ax, 8, 56, 38, 12)
    ax.text(8.5, 52.4, "bottom $f_r$ → 0", fontsize=5.2, color=GREEN)
    ax.text(45.5, 52.4, "top $f_r$ → 1", fontsize=5.2, color=RED, ha="right")
    for k, i in enumerate(TOP[:3]):
        img(ax, XA[i], 56 + k * 10, 66, 9, ec=RED, lw=1.4)
    for k, i in enumerate(BOT[:3]):
        img(ax, XA[i], 56 + k * 10, 55, 9, ec=GREEN, lw=1.4)
    ax.text(70.5, 76.6, "pseudo-labelled patches", fontsize=5.6, color=INK2, ha="center")
    ax.text(70.5, 51.4, "$f_r = f_0 + 0.1(r-1)$,  $f_0 = 0.1$", fontsize=5.4, color=INK2, ha="center")
    arrow(ax, (50, 63.5), (55.2, 63.5))
    for y0, col, nm, view, cm, e in ((63, ORANGE, "Student A", "Phikon-v2", "Oranges", E_P2_A),
                                     (47, BLUE, "Student B", "PLIP", "Blues", E_PLIP_A)):
        rbox(ax, 92, y0, 27, 13.5, ec=col, lw=1.2, z=2)
        ax.text(105.5, y0 + 12, nm, fontsize=6.2, fontweight="bold", color=INK, ha="center", va="top", zorder=6)
        emb(ax, e[TOP[0]], 95.5, y0 + 5.6, 20, 1.8, cm, n=30)
        ax.text(105.5, y0 + 2.6, f"{view} features · logistic reg.", fontsize=4.8, color=INK2,
                ha="center", zorder=6)
    arrow(ax, (86, 66), (92, 70))
    arrow(ax, (86, 60), (92, 54))
    rbox(ax, 124, 50, 22, 26, ec=GREEN, lw=1.3, z=2)
    ax.text(135, 74.2, "Next teacher", fontsize=6.2, fontweight="bold", color=INK, ha="center", va="top",
            zorder=6)
    ax.text(135, 62, "$T_{r+1}$ = mean of\n$z(s_0)$, $z(s_A)$, $z(s_B)$", fontsize=5.4, color=INK2,
            ha="center", va="center", zorder=6, linespacing=1.4)
    arrow(ax, (119, 70), (124, 66))
    arrow(ax, (119, 54), (124, 58))
    line(ax, [135, 135, 27, 27], [50, 44, 44, 50], color=GREEN, lw=1.2)
    arrow(ax, (27, 49.6), (27, 50), color=GREEN, lw=1.2)
    ax.text(81, 41.6, "repeat for $R = 2$ rounds  ($C = 10^{-1}$)", fontsize=5.8, color=GREEN, ha="center")

    # ---- output
    rbox(ax, 4, 21, 142, 15.5, ec=BLUE, lw=1.6, fc="#eef4fc", z=2)
    for k, i in enumerate(OUT_HI[:2] + OUT_LO[:1]):
        xx = 8 + k * 13
        img(ax, XT[i], xx, 22.5, 10)
        p = P_TEST[i]
        tag(ax, xx + 5, 34.3, f"score {p:.2f}", RED if p >= 0.5 else GREEN, fs=4.8)
    ax.text(92, 31.5, "Output  $s(x) = \\mathrm{mean}[z(s_0), z(s_A^{(R)}), z(s_B^{(R)})]$", fontsize=7,
            color=INK, ha="center", va="center", fontweight="bold")
    ax.text(92, 25.3, "threshold: Youden-optimal point on the 500-patch validation fold → prediction score",
            fontsize=5.6, color=INK2, ha="center", va="center")
    line(ax, [146, 147.6, 147.6, 140], [63, 63, 38.6, 38.6])
    arrow(ax, (140, 38.6), (140, 36.6))
    save(fig, "Fig2_TACT_architecture_illustrated")


if __name__ == "__main__":
    print("bottom examples", BOT[:4], "unlabelled", UNL[:6], "outputs", OUT_HI, OUT_LO)
    figure1()
    figure2()
    print("ok")
