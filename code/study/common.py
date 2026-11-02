"""Shared data and selection helpers for the fair protocol.

Protocol
  labels      oral source (train / val folds of the oral datasets)
  unlabelled  lymph-node adaptation pool (20,000 patches, 108 slides) minus the validation fold
  selection   target validation fold, 500 labelled patches from the adaptation pool; used only to pick
              settings and the operating threshold, identically for every method, never for fitting weights
  evaluation  lymph-node evaluation pool, 20,000 patches from 108 other slides, scored once
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import cfg

PLIP_DIR = cfg.WORK / "plip"


def target_val():
    a = pd.read_csv(str(cfg.PCAM["adapt"]) + "_index.csv")
    v = np.load(cfg.WORK / "target_val_idx.npy")
    pool = np.setdiff1d(np.arange(len(a)), v)                 # unlabelled adaptation images
    return v, a.label.to_numpy()[v], pool


def load_view(view):
    """(oral train X, y), (oral val X, y), adaptation X, evaluation X for one feature view."""
    dev = pd.read_csv(cfg.DEV_INDEX)
    if view == "plip":
        f = np.load(PLIP_DIR / "oral_dev_embed.npy")
        rev = cfg.FIRST / "result_prediction" / "revision"
        xa, xt = np.load(rev / "plip_pcam_adapt_embed.npy"), np.load(rev / "plip_pcam_test_embed.npy")
    else:
        f = np.load(cfg.FEATURES / view / "dev.npy")
        xa, xt = np.load(cfg.FEATURES / view / "pcam_adapt.npy"), np.load(cfg.FEATURES / view / "pcam_test.npy")
    ok = dev.decoded.to_numpy()
    tr = ok & (dev.native_split == "train").to_numpy()
    va = ok & (dev.native_split == "val").to_numpy()
    y = dev.label.to_numpy()
    return (f[tr].astype(np.float32), y[tr]), (f[va].astype(np.float32), y[va]), xa.astype(np.float32), \
        xt.astype(np.float32)


def val_auc(score_adapt):
    v, yv, _ = target_val()
    return roc_auc_score(yv, score_adapt[v])


def finalise(score_adapt, score_test):
    """Monotone map to a probability whose 0.5 point is the Youden threshold on the validation fold."""
    v, yv, _ = target_val()
    fpr, tpr, thr = roc_curve(yv, score_adapt[v])
    t = thr[np.argmax(tpr - fpr)]
    s = np.std(score_adapt) + 1e-9
    z = np.clip((score_test - t) / s * 4, -30, 30)
    return 1 / (1 + np.exp(-z))


def zs(a, ref):
    return (a - ref.mean()) / (ref.std() + 1e-9)


def raw_from_prob(score_adapt, p_test):
    """Invert finalise(): recover evaluation-pool scores on the scale of score_adapt."""
    v, yv, _ = target_val()
    fpr, tpr, thr = roc_curve(yv, score_adapt[v])
    t = thr[np.argmax(tpr - fpr)]
    p = np.clip(p_test, 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p)) / 4 * (np.std(score_adapt) + 1e-9) + t
