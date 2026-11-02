"""Second revision: merge the per-budget runs of r8, summarise the 2 x 2 repeated-draw design and draw Figure 7.

Text effect   = with text minus without text, at a fixed number of views (TACT - C2; dual single-view - C1)
View effect   = two views minus one view, with or without text      (TACT - dual single-view; C2 - C1)
Stability     = standard deviation of evaluation-pool AUROC across the 20 draws of a budget
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R1 = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1")
R2 = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_2")
RES, FIG = R2 / "results", R2 / "figures"

M = {"TACT": "TACT (full)", "D1": "Dual anchor, single-view retraining (Phikon-v2)",
     "C2": "Control C2: DANN-seeded two-view retraining, no text", "C1": "Control: DANN-seeded self-training (Phikon-v2)",
     "DANN": "DANN (Phikon-v2)", "LR": "Control: logistic regression on the validation labels",
     "P2": "TACT: Phikon-v2 student alone", "DA": "Dual anchor (refined text + DANN), no iteration",
     "ZS": "PLIP zero-shot"}


def merge():
    parts = [pd.read_csv(RES / "repeated_draws_factorial.csv").query("budget == 25")]
    meta, idx = [], {}
    for b in (50, 100, 200, 500):
        d = RES / f"budget_{b}"
        parts.append(pd.read_csv(d / "repeated_draws_factorial.csv"))
        meta.append(pd.read_csv(d / "repeated_draws_meta.csv"))
        idx.update(json.loads((d / "repeated_draws_indices.json").read_text()))
    t = pd.concat(parts, ignore_index=True)
    assert t.groupby("budget").draw.nunique().eq(20).all() and len(t.budget.unique()) == 5, "incomplete run"
    # budget 25 was run in the first (sequential) process, whose meta/indices were not written; recompute them
    sys.path.insert(0, str(R1 / "code"))
    import rcfg  # noqa: F401
    from common import target_val
    a = pd.read_csv(str(rcfg.cfg.PCAM["adapt"]) + "_index.csv")
    ya = a.label.to_numpy()
    v0, _, pool = target_val()
    m25 = []
    for d in range(20):
        rng = np.random.default_rng(10_000 + 100 * 25 + d)
        while True:
            V = np.sort(rng.choice(20000, 25, replace=False))
            if 0 < ya[V].sum() < 25:
                break
        m25.append(dict(budget=25, draw=d, seed=10_000 + 2500 + d, n_pos=int(ya[V].sum()), n_neg=int(25 - ya[V].sum()),
                        in_original_fold=int(np.isin(V, v0).sum()), in_unlabelled_pool=int(np.isin(V, pool).sum()),
                        reference_cv_folds=int(min(5, np.bincount(ya[V]).min()))))
        idx[f"n25_d{d}"] = V.tolist()
    meta = pd.concat([pd.DataFrame(m25)] + meta, ignore_index=True)
    t.to_csv(RES / "repeated_draws_all.csv", index=False)
    meta.to_csv(RES / "repeated_draws_meta.csv", index=False)
    (RES / "repeated_draws_indices.json").write_text(json.dumps(dict(sorted(idx.items()))))
    t.to_csv(R2 / "Table_S7_repeated_draws.csv", index=False)

    old = pd.read_csv(R1 / "results" / "tables" / "repeated_draws.csv")
    j = t.merge(old, on=["budget", "draw", "method"], suffixes=("", "_r1"))
    print("revision-1 rows reproduced:", len(j), "max |diff|", float((j.eval_auroc - j.eval_auroc_r1).abs().max()))
    return t


def summarise(t):
    p = t.pivot_table(index=["budget", "draw"], columns="method", values="eval_auroc")
    rows = []
    for k, m in M.items():
        g = p[m].groupby("budget")
        for b, v in g:
            rows.append(dict(budget=b, variant=k, method=m, mean=v.mean(), sd=v.std(), min=v.min(), max=v.max()))
    s = pd.DataFrame(rows)
    s.to_csv(RES / "repeated_draws_factorial_summary.csv", index=False)
    con = {"text effect, two views (TACT - C2)": ("TACT", "C2"), "text effect, one view (D1 - C1)": ("D1", "C1"),
           "view effect, with text (TACT - D1)": ("TACT", "D1"), "view effect, no text (C2 - C1)": ("C2", "C1"),
           "TACT - C1": ("TACT", "C1"), "LR - TACT": ("LR", "TACT")}
    rows = []
    for name, (x, y) in con.items():
        d = (p[M[x]] - p[M[y]]).groupby("budget")
        for b, v in d:
            rows.append(dict(contrast=name, budget=b, mean=v.mean(), sd=v.std(), min=v.min(), max=v.max(),
                             positive=int((v > 0).sum()), draws=len(v)))
    c = pd.DataFrame(rows)
    c.to_csv(RES / "repeated_draws_factorial_contrasts.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.pivot(index="variant", columns="budget", values="mean").round(3))
    print(s.pivot(index="variant", columns="budget", values="sd").round(3))
    print(c.round(3).to_string(index=False))
    return s, c


def figure(t, s):
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e0", "legend.frameon": False})
    C = {"TACT": "#2a78d6", "D1": "#7fb2ee", "C2": "#eb6834", "C1": "#f4a582", "DANN": "#1baf7a", "LR": "#8a8a85"}
    bud = sorted(t.budget.unique())
    x = np.arange(len(bud))
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))
    ax = axes[0]
    ser = [("TACT", "TACT (text, two views)"), ("C1", "C1: DANN-seeded self-training"), ("DANN", "DANN (Phikon-v2)"),
           ("LR", "Logistic regression trained on the n labels")]
    for k, (v, lab) in enumerate(ser):
        g = t[t.method == M[v]]
        off = (k - 1.5) * 0.12
        for j, b in enumerate(bud):
            y = g[g.budget == b].eval_auroc.to_numpy()
            ax.plot(np.full(len(y), j + off), y, "o", ms=2.6, color=C[v], alpha=0.45, mec="none")
        mu = [g[g.budget == b].eval_auroc.mean() for b in bud]
        ax.plot(x + off, mu, color=C[v], lw=1.8, marker="D", ms=4.5, label=lab, ls="--" if v == "LR" else "-")
    ax.set_xticks(x, [str(b) for b in bud])
    ax.set(xlabel="Labelled lymph-node patches (n), 20 draws each", ylabel="AUROC on the evaluation pool")
    ax.set_title("(a) Label budget", loc="left", fontsize=9, fontweight="bold")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    for v, lab, ls in (("TACT", "text, two views (TACT)", "-"), ("D1", "text, one view", "--"),
                       ("C2", "no text, two views (C2)", "-"), ("C1", "no text, one view (C1)", "--")):
        g = s[s.variant == v].sort_values("budget")
        ax.plot(x, g["sd"], color=C[v], lw=1.8, marker="o", ms=4.5, ls=ls, label=lab)
    ax.set_xticks(x, [str(b) for b in bud])
    ax.set(xlabel="Labelled lymph-node patches (n), 20 draws each", ylabel="SD of evaluation AUROC across draws")
    ax.set_title("(b) Selection stability of the DANN-seeded variants", loc="left", fontsize=9, fontweight="bold")
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"Fig7_label_budget_and_selection_stability.{ext}", dpi=600, bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    t = merge()
    s, c = summarise(t)
    figure(t, s)
    print("done")
