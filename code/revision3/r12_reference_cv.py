"""Third revision, comment 3: reference classifier with the scaler fitted inside each cross-validation fold.

Revisions 1-2 standardised the labelled patches once and then chose C by stratified k-fold cross-validation, so the
held-out fold of each split had contributed to the scaling statistics. Here C is re-chosen with a
StandardScaler + LogisticRegression pipeline (the scaler is re-fitted on each training fold), for the main 500-patch
fold (Phikon-v2 and PLIP) and for all 100 repeated draws. The final model is fitted, as before, on all n labelled
patches with the scaler fitted on them. Outputs: the C chosen by the old and the corrected procedure, and the
evaluation-pool (and, for the main fold, fresh-split) AUROC of the corrected reference.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1\code")
import rcfg  # noqa: E402
import protocol  # noqa: E402
from common import target_val  # noqa: E402
from evaluate import eval_labels  # noqa: E402

R2 = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_2")
OUT = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_3\results")
OUT.mkdir(parents=True, exist_ok=True)
CS = (1e-3, 1e-2, 1e-1, 1.0)
NA, NE = 20000, 20000


def choose(X, V, yV, inside):
    k = int(min(5, np.bincount(yV).min()))
    cv = StratifiedKFold(k)                                  # same splits as before (no shuffling)
    if inside:
        f = lambda c: cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)),
                                      X[V], yV, cv=cv, scoring="roc_auc").mean()
    else:
        s = StandardScaler().fit(X[V])
        f = lambda c: cross_val_score(LogisticRegression(C=c, max_iter=3000), s.transform(X[V]), yV, cv=cv,
                                      scoring="roc_auc").mean()
    return max(CS, key=f)


def fit(X, V, yV, c):
    s = StandardScaler().fit(X[V])
    return LogisticRegression(C=c, max_iter=3000).fit(s.transform(X[V]), yV).decision_function(s.transform(X))


def main():
    views = protocol.student_views()
    ye, _ = eval_labels()
    yf = pd.read_csv(rcfg.FRESH / "fresh_index.csv").label.to_numpy()
    v0, y0, _ = target_val()
    rows = []
    for view in ("Phikon-v2", "PLIP"):
        X = views[view]
        c_old, c_new = choose(X, v0, y0, False), choose(X, v0, y0, True)
        s = fit(X, v0, y0, c_new)
        rows.append(dict(analysis="main fold", view=view, C_old=c_old, C_corrected=c_new,
                         eval_auroc=roc_auc_score(ye, s[NA:NA + NE]), fresh_auroc=roc_auc_score(yf, s[NA + NE:])))
        if view == "Phikon-v2":
            np.save(OUT / "reference_phikon_corrected_scores.npy", s)
        print(rows[-1], flush=True)
    a = pd.read_csv(str(rcfg.cfg.PCAM["adapt"]) + "_index.csv")
    ya = a.label.to_numpy()
    idx = json.loads((R2 / "results" / "repeated_draws_indices.json").read_text())
    X = views["Phikon-v2"]
    for key, V in idx.items():
        V = np.asarray(V)
        n, d = (int(x[1:]) for x in key.split("_"))
        c_old, c_new = choose(X, V, ya[V], False), choose(X, V, ya[V], True)
        e_old = roc_auc_score(ye, fit(X, V, ya[V], c_old)[NA:NA + NE])
        e_new = e_old if c_new == c_old else roc_auc_score(ye, fit(X, V, ya[V], c_new)[NA:NA + NE])
        rows.append(dict(analysis="repeated draw", budget=n, draw=d, view="Phikon-v2", C_old=c_old, C_corrected=c_new,
                         eval_auroc_old=e_old, eval_auroc=e_new))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "reference_cv_corrected.csv", index=False)
    r = t[t.analysis == "repeated draw"]
    print("draws with a changed C:", int((r.C_old != r.C_corrected).sum()), "of", len(r))
    print(r.groupby("budget").agg(changed=("C_corrected", lambda x: int((x != r.loc[x.index, "C_old"]).sum())),
                                  mean_old=("eval_auroc_old", "mean"), mean_new=("eval_auroc", "mean"),
                                  sd_new=("eval_auroc", "std")).round(4))


if __name__ == "__main__":
    main()
