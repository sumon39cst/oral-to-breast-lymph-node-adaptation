"""Shared helpers for the Biomedicines revision (biomedicines-4787842). Re-uses the frozen pipeline of
paper/revised_1 (components, selection protocol, bootstrap) and writes only under paper/biomedicines_r1."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1\code")
import rcfg  # noqa: E402
import protocol  # noqa: E402
import r3_evaluate as r3  # noqa: E402
from common import target_val, load_view, PLIP_DIR  # noqa: E402
from evaluate import eval_labels  # noqa: E402

OUT = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\biomedicines_r1\results")
OUT.mkdir(parents=True, exist_ok=True)
NA, NE = 20000, 20000
V0, YV0, POOL0 = target_val()
YA = pd.read_csv(str(rcfg.cfg.PCAM["adapt"]) + "_index.csv").label.to_numpy()
YE, SE = eval_labels()
FI = pd.read_csv(rcfg.FRESH / "fresh_index.csv")
YF, SF = FI.label.to_numpy(), FI.wsi.to_numpy()
K128 = SF != "camelyon16_test_049"


def main_scores():
    z = np.load(rcfg.RPRED / "main_scores.npz")
    return dict(zip(z["names"], z["s"])), json.loads((rcfg.RPRED / "main_thresholds.json").read_text())


def sets(keep_eval=None, keep_fresh=None):
    """(tag, slice-selector function, y, slides) for the evaluation pool and the 128-slide fresh split."""
    ke = np.ones(NE, bool) if keep_eval is None else keep_eval
    kf = K128 if keep_fresh is None else keep_fresh
    return {"evaluation pool": (lambda s: s[NA:NA + NE][ke], YE[ke], SE[ke]),
            "fresh split (128 slides)": (lambda s: s[NA + NE:][kf], YF[kf], SF[kf])}


def boot_aucs(S, y, slides):
    """AUROC of every score vector in S under the shared 2,000 slide-cluster resamples (seed 2026)."""
    W = {k: r3.Weighted(v, y) for k, v in S.items()}
    out = {k: [] for k in S}
    for w in r3.resample_weights(slides, rcfg.cfg.SEED):
        for k in S:
            out[k].append(W[k].auc(w))
    full = {k: W[k].auc(np.ones(len(y))) for k in S}
    return full, {k: np.asarray(v) for k, v in out.items()}


def summarise(S, y, slides, pairs=(), tag=""):
    full, b = boot_aucs(S, y, slides)
    rows = [dict(set=tag, method=k, auroc=full[k], lo=np.percentile(b[k], 2.5), hi=np.percentile(b[k], 97.5))
            for k in S]
    prs = []
    for a, c in pairs:
        d = b[a] - b[c]
        prs.append(dict(set=tag, a=a, b=c, diff=full[a] - full[c], lo=np.percentile(d, 2.5),
                        hi=np.percentile(d, 97.5), lo90=np.percentile(d, 5), hi90=np.percentile(d, 95), p=r3.pval(d)))
    return pd.DataFrame(rows), pd.DataFrame(prs)


# ----------------------------------------------------------------------------- retraining with an explicit pool
_RAW = None


def raw_views():
    """Raw (unstandardised) embeddings of all target patches [A; E; F] for both student views."""
    global _RAW
    if _RAW is None:
        _RAW = {}
        for view, nice, fresh in (("phikon_v2", "Phikon-v2", "fresh_phikon_v2.npy"), ("plip", "PLIP", "fresh_plip.npy")):
            _, _, xa, xe = load_view(view)
            _RAW[nice] = np.concatenate([xa, xe, np.load(rcfg.FRESH / fresh).astype(np.float32)])
    return _RAW


def pool_views(pool):
    from sklearn.preprocessing import StandardScaler
    R = raw_views()
    return {k: StandardScaler().fit(x[:NA][pool]).transform(x).astype(np.float32) for k, x in R.items()}


def zp(s, pool):
    r = s[:NA][pool]
    return (s - r.mean()) / (r.std() + 1e-9)


def retrain(s0, views, frac, c, rounds, pool, X, labelled=None, step=0.1):
    """Same procedure as protocol.cotrain, with an explicit unlabelled pool (used for ranking, pseudo-labels and
    standardisation). labelled=(idx, y) adds true labels to every student's training set (semi-supervised
    variant). Returns a list over rounds of (teacher, students, pseudo-label idx, pseudo-labels)."""
    from sklearn.linear_model import LogisticRegression
    teacher, outs = zp(s0, pool), []
    for r in range(rounds):
        f = min(frac + step * r, 0.45)
        q = pool[np.argsort(teacher[:NA][pool])]
        k = int(len(pool) * f)
        idx, lab = np.r_[q[:k], q[-k:]], np.r_[np.zeros(k), np.ones(k)]
        fi, fl = (idx, lab) if labelled is None else (np.r_[idx, labelled[0]], np.r_[lab, labelled[1]])
        st = {v: LogisticRegression(C=c, max_iter=3000).fit(X[v][fi], fl).decision_function(X[v]) for v in views}
        teacher = np.mean([zp(s0, pool)] + [zp(v, pool) for v in st.values()], 0)
        outs.append((teacher, st, idx, lab))
    return outs


GRID = protocol.GRID


def search_pool(s0, views, V, yV, pool, X):
    from sklearn.metrics import roc_auc_score
    best = None
    for frac, c in GRID:
        for r, (comb, st, _, _) in enumerate(retrain(s0, views, frac, c, 3, pool, X), 1):
            a = roc_auc_score(yV, comb[V])
            if best is None or a > best[0]:
                best = (a, comb, st, (frac, r, c))
    return best[1], best[2], best[3]


def parse_setting(s):
    kv = dict(x.split("=") for x in s.split("dual anchor, ")[-1].split(","))
    return float(kv["frac"]), int(kv["rounds"]), float(kv["C"])


def reference(V, yV, view="Phikon-v2", X=None):
    """500-label reference with the corrected cross-validation (scaler fitted inside each fold)."""
    sys.path.insert(0, r"E:\JOURNAL WORK MDPI\second paper\paper\revised_3\code")
    import r12_reference_cv as r12
    X = protocol.student_views() if X is None else X
    c = r12.choose(X[view], V, yV, inside=True)
    return r12.fit(X[view], V, yV, c), c
