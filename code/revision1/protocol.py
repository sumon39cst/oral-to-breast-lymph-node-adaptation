"""Stage 2: model selection on a labelled validation set, identically for every method.

select_all(V, yV) takes indices V into the adaptation pool and their labels, chooses every setting by
validation AUROC, and returns for each method its raw score on all target patches [A; E; F], the
chosen setting and the validation AUROC. Nothing here reads evaluation-pool or fresh-set labels.
"""
import itertools

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

import rcfg
from rcfg import COMP, FRESH
from common import load_view, target_val

NA, NE = 20000, 20000
GRID = list(itertools.product((0.1, 0.2, 0.3), (1e-3, 1e-2, 1e-1)))     # (starting fraction, C); rounds 1-3
_, _, POOL = target_val()                                               # unlabelled pool, fixed


def load(name):
    z = np.load(COMP / f"{name}.npz")
    return (list(z["names"]) if "names" in z else None), z["s"]


def zs(a, ref):
    return (a - ref.mean()) / (ref.std() + 1e-9)


def zpool(s):
    return zs(s, s[:NA][POOL])


_VIEWS = None


def student_views():
    """Standardised features (statistics of the unlabelled pool) for the two students."""
    global _VIEWS
    if _VIEWS is None:
        _VIEWS = {}
        for view, nice, fresh in (("phikon_v2", "Phikon-v2", "fresh_phikon_v2.npy"), ("plip", "PLIP", "fresh_plip.npy")):
            _, _, xa, xe = load_view(view)
            x = np.concatenate([xa, xe, np.load(FRESH / fresh).astype(np.float32)])
            _VIEWS[nice] = StandardScaler().fit(x[:NA][POOL]).transform(x).astype(np.float32)
    return _VIEWS


_CACHE = {}


def cotrain(s0, view_names, frac, c, rounds=3, step=0.1):
    """Iterative pseudo-labelling seeded by the anchor s0 (all target patches).

    Round r (r = 1..R): the pool is ranked by the current teacher; the top f_r and bottom f_r fractions
    (f_r = frac + step (r - 1)) become pseudo-positive and pseudo-negative; one L2-regularised logistic
    regression student (inverse strength C, unweighted, equal class sizes) is fitted per view; the next
    teacher is the mean of z(s0) and the z-scored students (z with pool statistics). Returns the outputs
    after each round: (combined score, {view: student score})."""
    key = (hash(s0.tobytes()), tuple(view_names), frac, c)
    if key in _CACHE:
        return _CACHE[key]
    X = student_views()
    teacher, outs = zpool(s0), []
    for r in range(rounds):
        f = min(frac + step * r, 0.45)
        q = POOL[np.argsort(teacher[:NA][POOL])]
        k = int(len(POOL) * f)
        idx, lab = np.r_[q[:k], q[-k:]], np.r_[np.zeros(k), np.ones(k)]
        st = {v: LogisticRegression(C=c, max_iter=3000).fit(X[v][idx], lab).decision_function(X[v]) for v in view_names}
        teacher = np.mean([zpool(s0)] + [zpool(v) for v in st.values()], 0)
        outs.append((teacher, st))
    _CACHE[key] = outs
    return outs


def search(s0, view_names, V, yV):
    """Choose (frac, rounds, C) on the validation set. Returns combined score, students, setting, log."""
    best, log = None, []
    for frac, c in GRID:
        for r, (comb, st) in enumerate(cotrain(s0, view_names, frac, c), 1):
            a = roc_auc_score(yV, comb[V])
            log.append((f"frac={frac},rounds={r},C={c}", a))
            if best is None or a > best[0]:
                best = (a, comb, st, f"frac={frac},rounds={r},C={c}")
    return best[1], best[2], best[3], log


def pick(names, S, V, yV):
    a = [roc_auc_score(yV, s[V]) for s in S]
    i = int(np.argmax(a))
    return S[i], names[i], a[i]


def per_seed_epoch(S, V, yV):
    """S: [seeds, epochs, N]. For each seed take the epoch with the highest validation AUROC, then
    average the seeds' logits."""
    ep = [int(np.argmax([roc_auc_score(yV, S[k, e][V]) for e in range(S.shape[1])])) for k in range(len(S))]
    return np.mean([S[k, e] for k, e in enumerate(ep)], 0), ep


def select_all(V, yV, full=True):
    """full=False runs only what the repeated-draw analysis needs."""
    out, sel = {}, {}

    def keep(name, s, setting):
        out[name] = s
        sel[name] = dict(setting=setting, val_auroc=roc_auc_score(yV, s[V]))

    views = (("phikon_v2", "Phikon-v2"), ("plip", "PLIP"))
    for view, nice in views:
        if full or view == "phikon_v2":
            s, ep = per_seed_epoch(load(f"{view}_dann")[1], V, yV)
            keep(f"DANN ({nice})", s, f"epochs (1-based) per seed {[e + 1 for e in ep]}")
        if not full:
            continue
        for key, m in (("direct", "Direct transfer"), ("targetstd", "Target standardisation"), ("coral", "CORAL"),
                       ("selftrain", "Self-training")):
            n, S = load(f"{view}_{key}")
            s, setting, _ = pick(n, S, V, yV)
            keep(f"{m} ({nice})", s, setting)
        s, ep = per_seed_epoch(load(f"{view}_shotim")[1], V, yV)
        keep(f"SHOT-IM ({nice})", s, f"adaptation epochs per seed {ep} (0 = source model)")
    n, S = load("plip_zeroshot")
    s, setting, _ = pick(n, S, V, yV)
    keep("PLIP zero-shot", s, setting)

    # ------------------------------------------------------------- TACT and its ablations
    n, S = load("plip_anchors")
    ti = [i for i, k in enumerate(n) if k.startswith("text only")]
    ri = [i for i, k in enumerate(n) if k.startswith("oral-refined")]
    text, text_set, _ = pick([n[i] for i in ti], S[ti], V, yV)
    ref, ref_set, _ = pick([n[i] for i in ri], S[ri], V, yV)
    dann = out["DANN (Phikon-v2)"]
    dual = np.mean([zpool(ref), zpool(dann)], 0)
    textdann = np.mean([zpool(text), zpool(dann)], 0)
    keep("Text anchor (PLIP prompts)", text, text_set)
    keep("Oral-refined text anchor", ref, ref_set)
    keep("Dual anchor (refined text + DANN), no iteration", dual, "mean of z-scores")
    keep("Ensemble: unrefined text + DANN, no iteration", textdann, "mean of z-scores")

    two, one = ["Phikon-v2", "PLIP"], ["Phikon-v2"]
    c_dual, st_dual, set_dual, log_dual = search(dual, two, V, yV)
    c_ref, st_ref, set_ref, log_ref = search(ref, two, V, yV)
    use_dual = roc_auc_score(yV, c_dual[V]) >= roc_auc_score(yV, c_ref[V])
    keep("TACT (full)", c_dual if use_dual else c_ref, ("dual anchor, " if use_dual else "refined text anchor, ") +
         (set_dual if use_dual else set_ref))
    st_full = st_dual if use_dual else st_ref
    sel["TACT (full)"]["selection_log"] = log_dual if use_dual else log_ref
    keep("TACT: Phikon-v2 student alone", st_full["Phikon-v2"], "student of the selected TACT run")
    if not full:
        c, st, setting, _ = search(dann, one, V, yV)
        keep("Control: DANN-seeded self-training (Phikon-v2)", c, setting)
        keep("Control: logistic regression on the validation labels", fewshot(V, yV), "C by 5-fold CV")
        return out, sel
    keep("TACT: PLIP student alone", st_full["PLIP"], "student of the selected TACT run")
    keep("Co-training from the refined text anchor only", c_ref, set_ref)
    c, _, setting, _ = search(text, two, V, yV)
    keep("Co-training from the unrefined text anchor only", c, setting)
    c, _, setting, _ = search(dual, one, V, yV)
    keep("Dual anchor, single-view co-training (Phikon-v2)", c, setting)
    # new controls requested in review (same grid, same pool, same combination rule)
    c, st, setting, _ = search(dann, one, V, yV)
    keep("Control: DANN-seeded self-training (Phikon-v2)", c, setting)
    keep("Control: DANN-seeded self-training, student alone", st["Phikon-v2"], setting)
    c, _, setting, _ = search(dann, two, V, yV)
    keep("Control: DANN-seeded two-view training, no text", c, setting)
    c, _, setting, _ = search(textdann, two, V, yV)
    keep("Control: unrefined text + DANN, TACT procedure", c, setting)
    c, _, setting, _ = search(textdann, one, V, yV)
    keep("Control: unrefined text + DANN, single view (Phikon-v2)", c, setting)
    return out, sel


def fewshot(V, yV, view="Phikon-v2"):
    """Reference: logistic regression trained on the labelled validation patches, features standardised
    on those patches, C in {1e-3, 1e-2, 1e-1, 1} by 5-fold cross-validated AUROC."""
    from sklearn.model_selection import cross_val_score
    X = student_views()[view]
    s = StandardScaler().fit(X[V])
    k = int(min(5, np.bincount(yV).min()))
    best = max((1e-3, 1e-2, 1e-1, 1.0), key=lambda c: cross_val_score(
        LogisticRegression(C=c, max_iter=3000), s.transform(X[V]), yV, cv=k, scoring="roc_auc").mean())
    return LogisticRegression(C=best, max_iter=3000).fit(s.transform(X[V]), yV).decision_function(s.transform(X))


def threshold(s, V, yV):
    """Youden-optimal threshold on the validation set, and thresholds giving 90% and 95% validation
    specificity."""
    fpr, tpr, thr = roc_curve(yV, s[V])
    neg = np.sort(s[V][yV == 0])
    return dict(youden=float(thr[np.argmax(tpr - fpr)]), spec90=float(np.quantile(neg, 0.90)),
                spec95=float(np.quantile(neg, 0.95)))


def score_map(s, t):
    """Prediction score in (0, 1) with 0.5 at the validation threshold t (not a calibrated probability):
    sigmoid(4 (s - t) / sd), sd = standard deviation of s over the adaptation pool."""
    return 1 / (1 + np.exp(-np.clip(4 * (s - t) / (s[:NA].std() + 1e-9), -30, 30)))
