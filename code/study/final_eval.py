"""Main comparison table, paired tests against AtypiaGraph, and result figures.

Only this script (through evaluate.py) reads the evaluation-pool labels.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import cfg
from evaluate import eval_labels, paired_auroc_diff, report

COMPARATORS = [
    ("Direct transfer (Phikon-v2)", "baseline_Direct_transfer_phikon_v2.npy"),
    ("Target standardisation (Phikon-v2)", "baseline_Target_standardisation_phikon_v2.npy"),
    ("CORAL (Phikon-v2)", "baseline_CORAL_phikon_v2.npy"),
    ("Self-training (Phikon-v2)", "baseline_Selftraining_phikon_v2.npy"),
    ("DANN (Phikon-v2)", "baseline_DANN_phikon_v2.npy"),
    ("PLIP zero-shot", "baseline_PLIP_zeroshot.npy"),
    ("Nuclear morphometry + LR", "baseline_Nuclear_morphometry_LR.npy"),
]
PHIKON = [("Direct transfer (Phikon)", "baseline_Direct_transfer_phikon.npy"),
          ("Target standardisation (Phikon)", "baseline_Target_standardisation_phikon.npy"),
          ("CORAL (Phikon)", "baseline_CORAL_phikon.npy"),
          ("Self-training (Phikon)", "baseline_Selftraining_phikon.npy"),
          ("DANN (Phikon)", "baseline_DANN_phikon.npy")]
ABLATIONS = [("Graph branch, no debiasing", "ablation_graph_nodebias.npy"),
             ("Graph branch with context debiasing", "ablation_graph_debias.npy"),
             ("Atypia branch only (label-free)", "ablation_atypia_only.npy"),
             ("Fusion without debiasing", "ablation_fusion_nodebias.npy"),
             ("AtypiaGraph (full)", "atypiagraph_full.npy")]
MAIN = ("AtypiaGraph (proposed)", "atypiagraph_full.npy")


def load(f):
    return np.load(cfg.PRED / f)


def main():
    y, slides = eval_labels()
    rows = [report(n, load(f)) for n, f in COMPARATORS + PHIKON + [MAIN]]
    tab = pd.DataFrame(rows)
    tab.to_csv(cfg.TAB / "main_comparison.csv", index=False)
    pd.DataFrame([report(n, load(f)) for n, f in ABLATIONS]).to_csv(cfg.TAB / "ablation.csv", index=False)
    pm = load(MAIN[1])
    tests = []
    for n, f in COMPARATORS + PHIKON:
        d, lo, hi, p = paired_auroc_diff(y, pm, load(f), slides)
        tests.append(dict(comparator=n, auroc_difference=d, ci_lo=lo, ci_hi=hi, p=p))
    t = pd.DataFrame(tests).sort_values("p")
    m = len(t)                                                      # Holm step-down
    adj = np.maximum.accumulate([min(1.0, (m - i) * p) for i, p in enumerate(t.p)])
    t["p_holm"] = adj
    t.to_csv(cfg.TAB / "paired_tests.csv", index=False)
    print(tab[["method", "auroc", "auroc_lo", "auroc_hi", "balanced_accuracy", "sensitivity", "specificity",
               "sens_at_spec90"]].round(3).to_string(index=False))
    print(t.round(4).to_string(index=False))
    figures(y)


def figures(y):
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
    cols = ["#8c6d31", "#3d5a99", "#6b4a9c", "#2f7d68", "#b07aa1", "#7f7f7f", "#e1a100", "#c0392b"]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for (n, f), c in zip(COMPARATORS + [MAIN], cols):
        p = load(f)
        fpr, tpr, _ = roc_curve(y, p)
        from sklearn.metrics import roc_auc_score
        ax.plot(fpr, tpr, color=c, lw=2.2 if f == MAIN[1] else 1.3, ls="-" if f == MAIN[1] else "--",
                label=f"{n} ({roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color="#9aa5b1", lw=0.8, ls=":")
    ax.set(xlabel="1 - specificity", ylabel="Sensitivity", title="Lymph node metastasis, no target labels")
    ax.legend(fontsize=6.8, loc="lower right", frameon=False, title="AUROC", title_fontsize=7)
    fig.savefig(cfg.FIG / "Fig_ROC_comparison.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
