"""Figures for the TACT paper (static, 600 dpi PNG + PDF)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import roc_auc_score, roc_curve

import cfg
from evaluate import eval_labels

S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]       # validated categorical slots 1-5
INK, INK2, GRID, GREY = "#1f1f1e", "#5b5b57", "#e6e5e0", "#8a8a85"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False})
L = lambda f: np.load(cfg.PRED / f)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(cfg.FIG / f"{name}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- Figure 1: method
def fig_method():
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.set_xlim(0, 148)
    ax.set_ylim(0, 80)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, title, body, hi=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2",
                                    fc="#eef4fc" if hi else "white", ec=S[0] if hi else INK2, lw=1.6 if hi else 1.0))
        ax.text(x + w / 2, y + h - 3, title, ha="center", va="top", fontsize=7.8, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 9.5, body, ha="center", va="top", fontsize=6.6, color=INK2, linespacing=1.4)

    def arrow(p0, p1, rad=0.0):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=1.1, color=INK2,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

    for x, w, t in ((2, 30, "Inputs"), (40, 34, "Stages 1-2: two teachers"), (82, 34, "Stage 3: co-training"),
                    (124, 22, "Output")):
        ax.text(x + w / 2, 77, t, ha="center", fontsize=8.4, fontweight="bold", color=S[0])
    # inputs
    box(2, 52, 30, 20, "Oral source", "OSCC and normal\nimages, labelled")
    box(2, 28, 30, 20, "Text prompts", "metastasis vs\nnormal lymph node")
    box(2, 4, 30, 20, "Lymph-node pool", "unlabelled patches")
    # teachers
    box(40, 44, 34, 28, "Oral-refined text anchor",
        "PLIP direction $w = w_0 + \\delta$\n$w_0$ from the prompts\n"
        "$\\delta$ fitted on oral labels,\npenalty $\\lambda\\|\\delta\\|^2$")
    box(40, 9, 34, 27, "Adversarial oral teacher",
        "Phikon-v2 MLP on oral\nlabels, gradient reversal\nagainst the unlabelled pool")
    # co-training
    box(82, 44, 34, 28, "Dual anchor",
        "mean of the two z-scored\nteachers; most confident\nfraction becomes\npseudo-labels")
    box(82, 9, 34, 27, "Two students",
        "logistic regression on\nPhikon-v2 and on PLIP\nfeatures of the pool;\naveraged into the\nnext teacher")
    box(124, 22, 22, 32, "Patch score",
        "anchor and both\nstudents averaged;\nthreshold from the\nvalidation fold", hi=True)
    arrow((32, 62), (40, 62))                 # oral -> anchor
    arrow((32, 38), (40, 52))                 # prompts -> anchor
    arrow((32, 56), (40, 24))                 # oral -> adversarial
    arrow((32, 16), (40, 18))                 # pool -> adversarial
    arrow((74, 58), (82, 58))                 # anchor -> dual
    arrow((74, 24), (82, 50))                 # adversarial -> dual
    arrow((96, 44), (96, 36))                 # dual -> students
    arrow((102, 36), (102, 44))               # students -> next teacher
    ax.text(104, 40, "next round", fontsize=6.4, color=INK2, va="center")
    ax.plot([32, 36, 36, 78, 78], [8, 8, 3, 3, 14], color=INK2, lw=1.1, solid_joinstyle="round")
    arrow((78, 14), (82, 14))                 # pool features -> students (routed below the teacher)
    arrow((116, 38), (124, 38))
    ax.text(57, 4.5, "unlabelled lymph-node features", fontsize=6.2, color=INK2, ha="center")               # -> output
    save(fig, "Fig1_TACT_overview")


# ----------------------------------------------------------------------------- Figure 2: ROC
def fig_roc():
    y, _ = eval_labels()
    series = [("TACT (proposed)", "tact_full.npy"), ("DANN (Phikon-v2)", "v2_DANN_phikon_v2.npy"),
              ("DANN (PLIP)", "v2_DANN_plip.npy"), ("PLIP zero-shot", "v2_PLIP_zeroshot.npy"),
              ("Direct transfer (Phikon-v2)", "v2_Direct_transfer_phikon_v2.npy")]
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    for (n, f), c in zip(series, S):
        p = L(f)
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=c, lw=2.4 if "TACT" in n else 1.6, label=f"{n}  {roc_auc_score(y, p):.3f}",
                zorder=3 if "TACT" in n else 2)
    p = L("ref_fewshot500_phikon_v2.npy")
    fpr, tpr, _ = roc_curve(y, p)
    ax.plot(fpr, tpr, color=GREY, lw=1.2, ls=(0, (4, 2)),
            label=f"Reference: trained on 500 target labels  {roc_auc_score(y, p):.3f}")
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls=":")
    ax.set(xlabel="1 - specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(loc="lower right", fontsize=6.8, title="AUROC on the evaluation pool", title_fontsize=7,
              handlelength=1.8)
    save(fig, "Fig2_ROC_comparison")


# ----------------------------------------------------------------------------- Figure 3: forest of all methods
def forest(tab, name, highlight, width=6.4):
    tab = tab.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(width, 0.27 * len(tab) + 0.8))
    for i, r in tab.iterrows():
        hi = highlight(r.method)
        ref = r.method.startswith("Reference")
        c = S[0] if hi else (GREY if ref else INK2)
        ax.plot([r.auroc_lo, r.auroc_hi], [i, i], color=c, lw=1.6 if hi else 1.1)
        ax.plot(r.auroc, i, "o", ms=7 if hi else 5.5, color=c, mec=c if ref else "white", mew=1.2,
                mfc="white" if ref else c, zorder=3)
        ax.text(1.005, i, f"{r.auroc:.3f} [{r.auroc_lo:.3f}-{r.auroc_hi:.3f}]", va="center", fontsize=7,
                color=INK if hi else INK2, fontweight="bold" if hi else "normal",
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(tab)))
    ax.set_yticklabels(tab.method, fontsize=7.6)
    for lab, m in zip(ax.get_yticklabels(), tab.method):
        if highlight(m):
            lab.set_fontweight("bold")
            lab.set_color(INK)
    ax.axvline(0.5, color=GRID, lw=1, ls=":")
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUROC with 95% slide-cluster bootstrap interval")
    ax.grid(axis="y", visible=False)
    save(fig, name)


def fig_forests():
    t = pd.read_csv(cfg.TAB / "v2_main_comparison.csv")
    main = t[~t.method.str.startswith("Reference")].sort_values("auroc", ascending=False)
    forest(pd.concat([main, t[t.method.str.startswith("Reference")]]), "Fig3_all_methods_forest",
           lambda m: "TACT" in m)
    a = pd.read_csv(cfg.TAB / "v2_ablation.csv")
    forest(a, "Fig4_ablation_forest", lambda m: m == "TACT (full)", width=6.0)


# ----------------------------------------------------------------------------- Figure 5: validation vs evaluation
def fig_val_vs_test():
    sel = pd.read_csv(cfg.TAB / "v2_baseline_selection.csv")
    sel["method"] = [m if m == "PLIP zero-shot" else f"{m} ({v})" for m, v in zip(sel.method, sel.view)]
    t = pd.read_csv(cfg.TAB / "v2_main_comparison.csv").set_index("method")
    tact = json.loads((cfg.TAB / "tact_selected.json").read_text())["val_auroc"]["tact_full"]
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0.45, 1], [0.45, 1], color=GRID, lw=1, ls=":")
    for _, r in sel.iterrows():
        ax.plot(r.val_auroc, t.loc[r.method, "auroc"], "o", color=INK2, ms=5.5, mec="white", mew=1)
    ax.plot(tact, t.loc["TACT (proposed)", "auroc"], "o", color=S[0], ms=8, mec="white", mew=1.2)
    for m, dx, dy in (("DANN (Phikon-v2)", -0.014, 0.004), ("DANN (PLIP)", 0.012, -0.012),
                      ("PLIP zero-shot", 0.012, -0.012)):
        r = sel[sel.method == m].iloc[0]
        ax.text(r.val_auroc + dx, t.loc[m, "auroc"] + dy, m, fontsize=6.8, color=INK2,
                ha="right" if dx < 0 else "left")
    ax.text(tact - 0.012, t.loc["TACT (proposed)", "auroc"] + 0.012, "TACT", fontsize=7.4, color=INK,
            fontweight="bold", ha="right")
    ax.text(0.53, 0.68, "Other comparators\n(classical alignment,\nself-training, SHOT-IM)", fontsize=6.6,
            color=INK2)
    ax.set(xlabel="AUROC on the 500-patch validation fold", ylabel="AUROC on the evaluation pool (20,000)",
           xlim=(0.45, 1), ylim=(0.45, 1))
    save(fig, "Fig5_validation_vs_evaluation")


if __name__ == "__main__":
    fig_method()
    fig_roc()
    fig_forests()
    fig_val_vs_test()
    print("figures written")
