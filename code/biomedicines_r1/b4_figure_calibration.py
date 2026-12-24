"""Supplementary Figure S1 (R1.14): distribution of the prediction scores of TACT by true class, and reliability
diagrams of the prediction score (validation-threshold map used in Figures 1, 2 and 9) and of the same score after
Platt scaling on the 500-patch validation fold, on the evaluation pool and the 128-slide fresh split."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, r"E:\JOURNAL WORK MDPI\second paper\paper\biomedicines_r1\code")
from b0_common import OUT, V0, YV0, main_scores, protocol, sets

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False})
S, THR = main_scores()
s = S["TACT (full)"]
mapped = protocol.score_map(s, THR["TACT (full)"]["youden"])
platt = LogisticRegression(C=1e6, max_iter=1000).fit(s[V0][:, None], YV0).predict_proba(s[:, None])[:, 1]
fig, ax = plt.subplots(2, 3, figsize=(7.1, 4.4))
edges = np.linspace(0, 1, 11)
for r, (tag, (sel, y, _)) in enumerate(sets().items()):
    p = sel(mapped)
    a = ax[r, 0]
    bins = np.linspace(0, 1, 41)
    a.hist(p[y == 0], bins, color="#3b7dd8", alpha=0.75, label="normal")
    a.hist(p[y == 1], bins, color="#d95f43", alpha=0.75, label="metastasis")
    a.set_xlabel("prediction score")
    a.set_ylabel("patches")
    a.set_title(tag.replace("fresh split (128 slides)", "fresh split, 128 slides").capitalize(), fontsize=8, loc="left")
    a.legend(frameon=False, fontsize=7)
    for c, (name, q) in enumerate((("prediction score (as in Figures 1, 2, 9)", p),
                                   ("Platt-scaled on the validation fold", sel(platt))), 1):
        a = ax[r, c]
        b = np.clip(np.digitize(q, edges[1:-1]), 0, 9)
        mp = [q[b == k].mean() for k in range(10) if (b == k).any()]
        fo = [y[b == k].mean() for k in range(10) if (b == k).any()]
        n = [(b == k).sum() for k in range(10) if (b == k).any()]
        a.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
        a.plot(mp, fo, "o-", color="#1f4e79", ms=3, lw=1)
        for x_, y_, n_ in zip(mp, fo, n):
            a.annotate(f"{n_}", (x_, y_), fontsize=5.5, xytext=(2, -7), textcoords="offset points", color="#555")
        ece = sum(abs(q[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any())
        a.set_title(f"{name}\nECE {ece:.3f}", fontsize=7.5, loc="left")
        a.set_xlabel("mean predicted value in bin")
        a.set_ylabel("observed share of metastasis")
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
for k, a in enumerate(ax.flat):
    a.text(-0.2, 1.08, "abcdef"[k], transform=a.transAxes, fontweight="bold", fontsize=9)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"FigureS1_score_distribution_calibration.{ext}", dpi=600)
print("saved")
