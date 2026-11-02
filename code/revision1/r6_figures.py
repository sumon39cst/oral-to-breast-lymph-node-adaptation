"""Result figures of the revised manuscript (600 dpi PNG + PDF in revised_1/figures)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from sklearn.metrics import roc_auc_score, roc_curve

import rcfg
from rcfg import FRESH, RFIG, RPRED, RTAB
from evaluate import eval_labels

S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK2, GRID, GREY = "#1f1f1e", "#5b5b57", "#e6e5e0", "#8a8a85"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "legend.frameon": False})
NA, NE = 20000, 20000
z = np.load(RPRED / "main_scores.npz")
SC = dict(zip(z["names"], z["s"]))
TAB = pd.read_csv(RTAB / "results_all_methods.csv")
TESTS = pd.read_csv(RTAB / "paired_tests.csv")
YE, _ = eval_labels()
FI = pd.read_csv(FRESH / "fresh_index.csv")
SETS = {"evaluation pool": (slice(NA, NA + NE), YE), "fresh test split": (slice(NA + NE, None), FI.label.to_numpy())}
REF = "Reference: LR on the 500 validation labels (Phikon-v2)"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(RFIG / f"{name}.{ext}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_roc():
    series = [("TACT (full)", "TACT"), ("DANN (Phikon-v2)", "DANN (Phikon-v2)"),
              ("Control: DANN-seeded self-training (Phikon-v2)", "DANN-seeded self-training"),
              ("PLIP zero-shot", "PLIP zero-shot"), ("Direct transfer (Phikon-v2)", "Direct transfer (Phikon-v2)")]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.1))
    for ax, (tag, (sl, y)), lab in zip(axes, SETS.items(), "ab"):
        for (k, n), c in zip(series, S):
            fpr, tpr, _ = roc_curve(y, SC[k][sl])
            ax.plot(fpr, tpr, color=c, lw=2.2 if k.startswith("TACT") else 1.4, label=f"{n}  {roc_auc_score(y, SC[k][sl]):.3f}",
                    zorder=3 if k.startswith("TACT") else 2)
        fpr, tpr, _ = roc_curve(y, SC[REF][sl])
        ax.plot(fpr, tpr, color=GREY, lw=1.1, ls=(0, (4, 2)), label=f"Trained on 500 target labels  {roc_auc_score(y, SC[REF][sl]):.3f}")
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls=":")
        ax.set(xlabel="1 - specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.01))
        ax.set_title(f"({lab}) {tag}", loc="left", fontsize=9, fontweight="bold", color=INK)
        ax.legend(loc="lower right", fontsize=6.4, title="AUROC", title_fontsize=6.6, handlelength=1.6)
    fig.tight_layout()
    save(fig, "Fig3_ROC_evaluation_and_fresh")


def fig_forest():
    order = TAB[(TAB.set == "evaluation pool") & ~TAB.method.str.startswith(("Control", "Ensemble", "TACT:", "Text anchor",
                                                                          "Oral-refined", "Dual anchor", "Co-training"))]
    order = order[order.method != "TACT (full)"].sort_values("auroc")
    names = list(order[~order.method.str.startswith("Reference")].method) + ["TACT (full)"] + \
        [m for m in order.method if m.startswith("Reference")]
    names = [n for n in names if not n.startswith("Reference")] + [n for n in names if n.startswith("Reference")]
    names = names[::-1]
    fig, ax = plt.subplots(figsize=(7.0, 0.3 * len(names) + 0.9))
    for k, (tag, off, c) in enumerate((("evaluation pool", 0.14, S[0]), ("fresh test split", -0.14, S[1]))):
        t = TAB[TAB.set == tag].set_index("method")
        for i, n in enumerate(names[::-1]):
            r = t.loc[n]
            ref = n.startswith("Reference")
            ax.plot([r.auroc_lo, r.auroc_hi], [i + off] * 2, color=c, lw=1.2, alpha=0.9)
            ax.plot(r.auroc, i + off, "o", ms=5.5, color=c, mfc="white" if ref else c, mec=c, mew=1.1, zorder=3,
                    label=tag if i == 0 else None)
    lab = [n.replace("Reference: LR on the 500 validation labels", "Reference: trained on 500 target labels")
           for n in names[::-1]]
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(lab, fontsize=7.4)
    for t_, n in zip(ax.get_yticklabels(), names[::-1]):
        if n == "TACT (full)":
            t_.set_fontweight("bold")
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("AUROC with 95% slide-cluster bootstrap interval")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=7.4)
    save(fig, "Fig4_all_methods_forest")


def fig_deltas():
    """TACT minus each ablation / control (paired slide-cluster bootstrap), evaluation pool and fresh set."""
    t = TESTS[TESTS.family == "TACT vs ablations and controls"]
    names = list(dict.fromkeys(t.method_b))
    fig, ax = plt.subplots(figsize=(7.0, 0.32 * len(names) + 1.0))
    for tag, off, c in (("evaluation pool", 0.14, S[0]), ("fresh test split", -0.14, S[1])):
        tt = t[t.set == tag].set_index("method_b")
        for i, n in enumerate(names[::-1]):
            r = tt.loc[n]
            ax.plot([r.ci_lo, r.ci_hi], [i + off] * 2, color=c, lw=1.2)
            ax.plot(r.auroc_difference, i + off, "o", ms=5.2, color=c, mec="white", mew=0.8, zorder=3,
                    label=tag if i == 0 else None)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1], fontsize=7.2)
    ax.set_xlabel("AUROC of TACT minus AUROC of the variant (paired bootstrap, 95% interval)")
    ax.text(0.99, 1.01, "TACT better →", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK2)
    ax.text(0.01, 1.01, "← variant better", transform=ax.transAxes, ha="left", va="bottom", fontsize=7, color=INK2)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=7.2)
    save(fig, "Fig5_ablations_and_controls")


def fig_budget():
    d = pd.read_csv(RTAB / "repeated_draws.csv")
    series = [("TACT (full)", "TACT"), ("DANN (Phikon-v2)", "DANN (Phikon-v2)"),
              ("Control: DANN-seeded self-training (Phikon-v2)", "DANN-seeded self-training"),
              ("Control: logistic regression on the validation labels", "Logistic regression trained on the n labels")]
    bud = sorted(d.budget.unique())
    x = np.arange(len(bud))
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    for k, ((m, n), c) in enumerate(zip(series, [S[0], S[1], S[2], GREY])):
        g = d[d.method == m]
        off = (k - 1.5) * 0.12
        for j, b in enumerate(bud):
            v = g[g.budget == b].eval_auroc.to_numpy()
            ax.plot(np.full(len(v), j + off), v, "o", ms=2.6, color=c, alpha=0.45, mec="none")
        mu = [g[g.budget == b].eval_auroc.mean() for b in bud]
        ax.plot(x + off, mu, color=c, lw=1.8, marker="D", ms=4.5, label=n, ls="--" if c == GREY else "-")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in bud])
    ax.set(xlabel="Number of labelled lymph-node patches (n), 20 random draws each",
           ylabel="AUROC on the evaluation pool")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "Fig7_label_budget_and_selection_stability")


def fig_val_eval():
    sel = pd.read_csv(RTAB / "selected_settings.csv").set_index("method")
    t = TAB[TAB.set == "evaluation pool"].set_index("method")
    d = pd.read_csv(RTAB / "repeated_draws.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.9))
    ax = axes[0]
    ax.plot([0.45, 1], [0.45, 1], color=GRID, lw=1, ls=":")
    for m in sel.index:
        if m.startswith("Reference") or m not in t.index or np.isnan(sel.loc[m, "val_auroc"]):
            continue
        hi = m == "TACT (full)"
        ax.plot(sel.loc[m, "val_auroc"], t.loc[m, "auroc"], "o", color=S[0] if hi else INK2, ms=7 if hi else 4.5,
                mec="white", mew=0.8, zorder=3 if hi else 2)
    ax.set(xlabel="Validation AUROC (500 patches)", ylabel="Evaluation-pool AUROC", xlim=(0.45, 1), ylim=(0.45, 1))
    ax.set_title("(a) All methods and variants, main fold", loc="left", fontsize=9, fontweight="bold")
    ax = axes[1]
    g = d[d.method == "TACT (full)"]
    for b, c in zip(sorted(g.budget.unique()), [S[4], S[3], S[2], S[0], INK]):
        gg = g[g.budget == b]
        ax.plot(gg.val_auroc, gg.eval_auroc, "o", color=c, ms=4.5, mec="white", mew=0.6, label=f"n = {b}")
    ax.plot([0.6, 1], [0.6, 1], color=GRID, lw=1, ls=":")
    ax.set(xlabel="Validation AUROC on the draw", ylabel="Evaluation-pool AUROC", xlim=(0.6, 1.005), ylim=(0.75, 0.94))
    ax.set_title("(b) TACT re-selected on 100 random draws", loc="left", fontsize=9, fontweight="bold")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "Fig8_validation_vs_evaluation")


CONF = [("TACT (full)", "TACT"), ("DANN (Phikon-v2)", "DANN (Phikon-v2)"),
        ("Control: DANN-seeded two-view training, no text", "C2: DANN-seeded, no text"),
        ("PLIP zero-shot", "PLIP zero-shot")]


def confusion_rows():
    """Counts at the Youden threshold of the validation fold, for the table and the figure."""
    thr = json.loads((RPRED / "main_thresholds.json").read_text())
    rows = []
    for tag, (sl, y) in SETS.items():
        for k, n in CONF + [(REF, "Reference: trained on 500 target labels (Phikon-v2)")]:
            p = SC[k][sl] >= thr[k]["youden"]
            rows.append(dict(set=tag, method=n, TP=int((p & (y == 1)).sum()), FN=int((~p & (y == 1)).sum()),
                             FP=int((p & (y == 0)).sum()), TN=int((~p & (y == 0)).sum())))
    t = pd.DataFrame(rows)
    t["sensitivity"] = t.TP / (t.TP + t.FN)
    t["specificity"] = t.TN / (t.TN + t.FP)
    t["PPV"] = t.TP / (t.TP + t.FP)
    t["NPV"] = t.TN / (t.TN + t.FN)
    t.to_csv(RTAB / "confusion_matrices.csv", index=False)
    return t


def fig_confusion():
    t = confusion_rows()
    fig, axes = plt.subplots(2, 4, figsize=(8.2, 4.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", S[0]])
    for r, tag in enumerate(SETS):
        for c, (_, n) in enumerate(CONF):
            ax = axes[r, c]
            row = t[(t.set == tag) & (t.method == n)].iloc[0]
            m = np.array([[row.TN, row.FP], [row.FN, row.TP]])
            frac = m / m.sum(1, keepdims=True)
            ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{m[i, j]:,}\n{frac[i, j]:.1%}", ha="center", va="center", fontsize=7.4,
                            color="white" if frac[i, j] > 0.6 else INK)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Normal", "Metastasis"], fontsize=6.8)
            ax.set_yticklabels(["Normal", "Metastasis"] if c == 0 else ["", ""], fontsize=6.8)
            ax.grid(False)
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if r == 0:
                ax.set_title(n, fontsize=8, fontweight="bold" if c == 0 else "normal", color=INK)
            if r == 1:
                ax.set_xlabel("Predicted", fontsize=7.4)
            if c == 0:
                ax.set_ylabel(f"{tag}\nTrue", fontsize=7.4)
    fig.tight_layout(w_pad=0.6, h_pad=0.9)
    save(fig, "Fig6_confusion_matrices")


def fig_errors():
    thr = json.loads((RPRED / "main_thresholds.json").read_text())["TACT (full)"]["youden"]
    meta = pd.read_csv(rcfg.cfg.FIRST / "dataset" / "pcam" / "camelyonpatch_level_2_split_train_meta.csv")
    ev = pd.read_csv(str(rcfg.cfg.PCAM["test"]) + "_index.csv")
    m = meta.iloc[ev.pcam_index.to_numpy()].reset_index(drop=True)
    X = np.load(str(rcfg.cfg.PCAM["test"]) + "_x.npy", mmap_mode="r")
    full = SC["TACT (full)"]
    s = full[NA:NA + NE]
    ps = 1 / (1 + np.exp(-np.clip(4 * (s - thr) / full[:NA].std(), -30, 30)))     # prediction score
    y = ev.label.to_numpy()
    normal = ev.wsi.str.contains("normal").to_numpy()
    rows = [("False positives, normal slides", np.flatnonzero((y == 0) & normal & (s >= thr)), -s),
            ("Negatives with tumour outside the centre", np.flatnonzero((y == 0) & m.tumor_patch.to_numpy()), -s),
            ("False negatives", np.flatnonzero((y == 1) & (s < thr)), s)]
    fig, axes = plt.subplots(3, 6, figsize=(7.4, 4.3))
    for r, (title, idx, key) in enumerate(rows):
        idx = np.sort(np.random.default_rng(7 + r).choice(idx, min(6, len(idx)), replace=False))   # random examples
        for c in range(6):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(idx):
                i = idx[c]
                ax.imshow(X[i])
                ax.add_patch(Rectangle((31.5, 31.5), 32, 32, fill=False, ec="white", lw=0.9, ls="--"))
                ax.set_title(f"score {ps[i]:.2f}", fontsize=6.2, color=INK2, pad=2)
        axes[r, 0].text(-0.08, 0.5, title, transform=axes[r, 0].transAxes, rotation=90, ha="right", va="center",
                        fontsize=6.6, color=INK)
    fig.tight_layout(w_pad=0.3, h_pad=0.6)
    save(fig, "Fig9_error_examples")


if __name__ == "__main__":
    fig_roc()
    fig_forest()
    fig_deltas()
    fig_budget()
    fig_val_eval()
    fig_confusion()
    fig_errors()
    print("figures written")
