"""Stage 3: the only script that reads evaluation-pool and fresh-set labels.

For each method: AUROC, AUPRC, operating points at thresholds fixed on the validation fold (Youden
point; 90% and 95% validation specificity) and, separately, retrospective sensitivity at 90% / 95%
specificity read from the ROC curve of the set itself. 95% intervals: slide-cluster bootstrap
(B = 2000, slides resampled with replacement, patches weighted by the number of times their slide is
drawn). Paired differences use the same resamples for both methods.

Two-sided bootstrap p-value for a paired difference d:
    p = min(1, 2 * min(1 + #{d*_b <= 0}, 1 + #{d*_b >= 0}) / (B + 1)),
i.e. the percentile p-value with the +1 finite-resample correction, so p >= 2/(B + 1) ~ 0.001.
Holm correction is applied within two pre-defined families: (1) TACT against the 13 comparators of
the main table; (2) TACT against its ablations and the review controls. The two reference models
trained on target labels are a different regime and are reported without a test.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import rcfg
from rcfg import FRESH, RPRED, RTAB, SEEDS
from common import target_val
from evaluate import eval_labels

B = 50 if rcfg.DEBUG else 2000
NA, NE = 20000, 20000
COMPARATORS = [f"{m} ({v})" for m in ("Direct transfer", "Target standardisation", "CORAL", "Self-training", "DANN",
                                      "SHOT-IM") for v in ("Phikon-v2", "PLIP")] + ["PLIP zero-shot"]
REFS = ["Reference: LR on the 500 validation labels (Phikon-v2)", "Reference: LR on the 500 validation labels (PLIP)"]
ABLATIONS = ["Text anchor (PLIP prompts)", "Oral-refined text anchor", "Dual anchor (refined text + DANN), no iteration",
             "Co-training from the unrefined text anchor only", "Co-training from the refined text anchor only",
             "Dual anchor, single-view co-training (Phikon-v2)", "TACT: Phikon-v2 student alone",
             "TACT: PLIP student alone"]
CONTROLS = ["Control: DANN-seeded self-training (Phikon-v2)", "Control: DANN-seeded self-training, student alone",
            "Control: DANN-seeded two-view training, no text", "Ensemble: unrefined text + DANN, no iteration",
            "Control: unrefined text + DANN, TACT procedure", "Control: unrefined text + DANN, single view (Phikon-v2)"]
MAIN = "TACT (full)"


class Weighted:
    """Fast weighted AUROC / ROC for one score vector under bootstrap patch weights."""

    def __init__(self, s, y):
        self.u, self.inv = np.unique(s, return_inverse=True)
        self.y = y.astype(float)

    def auc(self, w):
        wp = np.bincount(self.inv, w * self.y, len(self.u))
        wn = np.bincount(self.inv, w * (1 - self.y), len(self.u))
        below = np.cumsum(wn) - wn
        return float((wp * (below + 0.5 * wn)).sum() / (wp.sum() * wn.sum()))

    def sens_at_spec(self, w, spec):
        wp = np.bincount(self.inv, w * self.y, len(self.u))[::-1]
        wn = np.bincount(self.inv, w * (1 - self.y), len(self.u))[::-1]
        tpr, fpr = np.r_[0, np.cumsum(wp) / wp.sum()], np.r_[0, np.cumsum(wn) / wn.sum()]
        return float(np.interp(1 - spec, fpr, tpr))


def op(s, y, w, t):
    yh = s >= t
    sens = (w * (yh & (y == 1))).sum() / (w * (y == 1)).sum()
    spec = (w * (~yh & (y == 0))).sum() / (w * (y == 0)).sum()
    return sens, spec


def resample_weights(slides, seed):
    u, sid = np.unique(slides, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(B):
        yield np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[sid].astype(float)


def metrics(s, y, w, thr, W=None):
    W = W or Weighted(s, y)
    se, sp = op(s, y, w, thr["youden"])
    se90, sp90 = op(s, y, w, thr["spec90"])
    se95, sp95 = op(s, y, w, thr["spec95"])
    return dict(auroc=W.auc(w), sensitivity=se, specificity=sp, balanced_accuracy=(se + sp) / 2,
                sens_at_val_spec90_thr=se90, spec_at_val_spec90_thr=sp90,
                sens_at_val_spec95_thr=se95, spec_at_val_spec95_thr=sp95,
                retro_sens_at_spec90=W.sens_at_spec(w, 0.90), retro_sens_at_spec95=W.sens_at_spec(w, 0.95))


def pval(d):
    return min(1.0, 2 * min(1 + (d <= 0).sum(), 1 + (d >= 0).sum()) / (len(d) + 1))


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def evaluate_set(tag, S, y, slides, thr, names):
    one = np.ones(len(y))
    rows = []
    boots = {n: [] for n in names}
    aucs = {n: [] for n in names}
    Ws = {n: Weighted(S[n], y) for n in names}
    for w in resample_weights(slides, rcfg.cfg.SEED):
        for n in names:
            m = metrics(S[n], y, w, thr[n], Ws[n])
            boots[n].append(m)
            aucs[n].append(m["auroc"])
    for n in names:
        m = metrics(S[n], y, one, thr[n])
        m["auprc"] = average_precision_score(y, S[n])
        b = pd.DataFrame(boots[n])
        for k in b.columns:
            m[f"{k}_lo"], m[f"{k}_hi"] = np.percentile(b[k], 2.5), np.percentile(b[k], 97.5)
        rows.append(dict(set=tag, method=n, **m))
    return pd.DataFrame(rows), {n: np.asarray(a) for n, a in aucs.items()}


def paired(tag, S, y, aucs, pairs, family):
    rows = []
    for a, b in pairs:
        d = aucs[a] - aucs[b]
        obs = Weighted(S[a], y).auc(np.ones(len(y))) - Weighted(S[b], y).auc(np.ones(len(y)))
        rows.append(dict(set=tag, family=family, method_a=a, method_b=b, auroc_difference=obs,
                         ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5), p=pval(d)))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p.to_numpy()) if family != "descriptive" else np.nan
    return t


def main():
    z = np.load(RPRED / "main_scores.npz")
    allS = dict(zip(z["names"], z["s"]))
    thr = json.loads((RPRED / "main_thresholds.json").read_text())
    names = [MAIN] + COMPARATORS + REFS + ABLATIONS + CONTROLS
    ye, se = eval_labels()
    fi = pd.read_csv(FRESH / "fresh_index.csv")
    sets = {"evaluation pool": (slice(NA, NA + NE), ye, se), "fresh test split": (slice(NA + NE, None), fi.label.to_numpy(),
                                                                                 fi.wsi.to_numpy())}
    tabs, tests = [], []
    for tag, (sl, y, slides) in sets.items():
        S = {n: allS[n][sl] for n in names}
        t, aucs = evaluate_set(tag, S, y, slides, thr, names)
        tabs.append(t)
        tests.append(paired(tag, S, y, aucs, [(MAIN, c) for c in COMPARATORS], "TACT vs comparators"))
        tests.append(paired(tag, S, y, aucs, [(MAIN, c) for c in ABLATIONS + CONTROLS], "TACT vs ablations and controls"))
        tests.append(paired(tag, S, y, aucs, [(r, MAIN) for r in REFS] +
                            [("TACT: Phikon-v2 student alone", "Dual anchor, single-view co-training (Phikon-v2)"),
                             ("Dual anchor, single-view co-training (Phikon-v2)", "Control: DANN-seeded self-training (Phikon-v2)"),
                             ("Oral-refined text anchor", "Text anchor (PLIP prompts)"),
                             ("Co-training from the refined text anchor only", "Co-training from the unrefined text anchor only"),
                             ("Dual anchor (refined text + DANN), no iteration", "Ensemble: unrefined text + DANN, no iteration"),
                             ("Control: unrefined text + DANN, TACT procedure", "Control: DANN-seeded two-view training, no text"),
                             ("TACT (full)", "Control: unrefined text + DANN, TACT procedure"),
                             ("TACT (full)", "DANN (Phikon-v2)")], "descriptive"))
        print(tag, "done", flush=True)
    pd.concat(tabs).to_csv(RTAB / "results_all_methods.csv", index=False)
    pd.concat(tests).to_csv(RTAB / "paired_tests.csv", index=False)
    cols = ["method", "auroc", "auroc_lo", "auroc_hi", "balanced_accuracy", "sensitivity", "specificity"]
    for t in tabs:
        print(t[cols].round(3).to_string(index=False))
    print(pd.concat(tests)[["set", "family", "method_a", "method_b", "auroc_difference", "ci_lo", "ci_hi", "p",
                            "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
