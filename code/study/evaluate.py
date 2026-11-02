"""Metrics with slide-cluster bootstrap intervals on the PatchCamelyon evaluation pool."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

import cfg


def eval_labels():
    idx = pd.read_csv(str(cfg.PCAM["test"]) + "_index.csv")
    return idx.label.to_numpy(), idx.wsi.to_numpy()


def point_metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tp, tn = int(((yhat == 1) & (y == 1)).sum()), int(((yhat == 0) & (y == 0)).sum())
    fp, fn = int(((yhat == 1) & (y == 0)).sum()), int(((yhat == 0) & (y == 1)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    fpr, tpr, _ = roc_curve(y, p)
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p),
                accuracy=(tp + tn) / len(y), sensitivity=sens, specificity=spec,
                balanced_accuracy=(sens + spec) / 2,
                sens_at_spec90=float(np.interp(0.10, fpr, tpr)), sens_at_spec95=float(np.interp(0.05, fpr, tpr)))


def bootstrap(y, p, slides, thr=0.5, n=1000, seed=cfg.SEED):
    rng = np.random.default_rng(seed)
    u = np.unique(slides)
    members = [np.flatnonzero(slides == s) for s in u]
    keys = ["auroc", "balanced_accuracy", "sensitivity", "specificity", "sens_at_spec90"]
    out = {k: [] for k in keys}
    for _ in range(n):
        i = np.concatenate([members[j] for j in rng.integers(0, len(u), len(u))])
        if len(np.unique(y[i])) < 2:
            continue
        m = point_metrics(y[i], p[i], thr)
        for k in keys:
            out[k].append(m[k])
    return {f"{k}_lo": float(np.percentile(v, 2.5)) for k, v in out.items()} | \
           {f"{k}_hi": float(np.percentile(v, 97.5)) for k, v in out.items()}


def report(name, p, thr=0.5, regime="no target labels"):
    y, slides = eval_labels()
    m = point_metrics(y, p, thr) | bootstrap(y, p, slides, thr)
    return dict(method=name, regime=regime, threshold=thr, **m)


def paired_auroc_diff(y, p_a, p_b, slides, n=1000, seed=cfg.SEED):
    """AUROC(a) - AUROC(b) with a paired slide-cluster bootstrap interval and two-sided p."""
    rng = np.random.default_rng(seed)
    u = np.unique(slides)
    members = [np.flatnonzero(slides == s) for s in u]
    d = []
    for _ in range(n):
        i = np.concatenate([members[j] for j in rng.integers(0, len(u), len(u))])
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    d = np.asarray(d)
    obs = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    pval = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return obs, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), max(pval, 1 / len(d))
