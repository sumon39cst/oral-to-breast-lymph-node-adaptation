"""Reference only (different regime): logistic regression trained directly on the 500 labelled validation
patches, no oral data. Reported separately to show what the same labels buy when used for training."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

import cfg
from common import load_view, target_val

v, yv, _ = target_val()
for view in ("phikon_v2", "plip"):
    _, _, xa, xt = load_view(view)
    s = StandardScaler().fit(xa[v])
    best = max((1e-3, 1e-2, 1e-1, 1.0), key=lambda c: cross_val_score(
        LogisticRegression(C=c, max_iter=3000), s.transform(xa[v]), yv, cv=5, scoring="roc_auc").mean())
    m = LogisticRegression(C=best, max_iter=3000).fit(s.transform(xa[v]), yv)
    np.save(cfg.PRED / f"ref_fewshot500_{view}.npy", m.predict_proba(s.transform(xt))[:, 1])
    print(view, "C", best)
