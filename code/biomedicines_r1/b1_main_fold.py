"""Biomedicines revision (biomedicines-4787842): analyses on the main 500-patch fold that need no new neural training.

 1 text_angles          R1.3  angle between zero-shot and refined text direction, fitted scale, similarity to a plain
                              oral classifier direction in the same PLIP space
 2 pseudo_labels        R1.5  pseudo-label precision and class-specific error per round (TACT, C1, C2)
 3 student_agreement    R1.7  agreement / error correlation of the Phikon-v2 and PLIP students
 4 nontext_anchor       R1.4  dual anchor with the text direction replaced by fixed non-text classifiers
 5 label_free           R1.2  every setting fixed without target labels
 6 semi_supervised      R1.10 comparators that train on the 500 labels and the unlabelled pool
 7 pixel_dedup          R1.12 / R2.2  pixel-identical repetitions removed within each partition
 8 equivalence          R1.13 90% intervals of TACT - C1 / C2 against margins of 0.01-0.03
 9 dann_gain            R2.3  paired C1 - DANN and C2 - DANN differences
10 calibration          R1.14 score distributions, ECE / Brier before and after Platt scaling on the validation fold
11 timing               R1.8  run time of the retraining stages with cached embeddings
Labels of the evaluation pool and the fresh split are read only to report results, never for any setting.
"""
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, cohen_kappa_score

sys.path.insert(0, r"E:\JOURNAL WORK MDPI\second paper\paper\biomedicines_r1\code")
from b0_common import *  # noqa: F401,F403
from b0_common import (NA, NE, OUT, POOL0, SE, SF, V0, YA, YE, YF, YV0, K128, main_scores, parse_setting,
                       pool_views, protocol, r3, rcfg, reference, retrain, search_pool, summarise, sets, zp, PLIP_DIR,
                       load_view)

S, THR = main_scores()
TACT, DANN = "TACT (full)", "DANN (Phikon-v2)"
C1, C2 = "Control: DANN-seeded self-training (Phikon-v2)", "Control: DANN-seeded two-view training, no text"
REF = "Reference: LR on the 500 validation labels (Phikon-v2)"
DUAL = "Dual anchor (refined text + DANN), no iteration"
TWO, ONE = ["Phikon-v2", "PLIP"], ["Phikon-v2"]
X0 = pool_views(POOL0)
RES = {}


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def evaluate(scores, pairs=(), keep_eval=None, keep_fresh=None):
    t, p = [], []
    for tag, (sel, y, sl) in sets(keep_eval, keep_fresh).items():
        a, b = summarise({k: sel(v) for k, v in scores.items()}, y, sl, pairs, tag)
        t.append(a)
        p.append(b)
    return pd.concat(t), pd.concat(p)


# --------------------------------------------------------------------------------------------- 1 text angles
def text_angles():
    sys.path.insert(0, r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1\code")
    from r1_components import refine
    (xo, yo), _, _, _ = load_view("plip")
    tp = np.load(PLIP_DIR / "text_pairs.npy")
    w = tp[:, 1] - tp[:, 0]
    u = unit(w.mean(0))
    lr = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit(xo, yo)
    w_oral = unit(lr.coef_[0])
    rows = []
    for lam in (0.01, 0.1, 1.0, 10.0):
        wr, a, b, dn = refine(xo, yo, w.mean(0), lam)
        rows.append(dict(lam=lam, scale_a=a, bias_b=b, delta_norm=dn, cos_to_text=float(u @ unit(wr)),
                         angle_to_text_deg=float(np.degrees(np.arccos(np.clip(u @ unit(wr), -1, 1)))),
                         cos_to_oral_classifier=float(w_oral @ unit(wr))))
    t = pd.DataFrame(rows)
    t.attrs = {}
    RES["text_angles"] = dict(table=t.to_dict("records"), cos_text_vs_oral_classifier=float(u @ w_oral))
    t.to_csv(OUT / "b1_text_angles.csv", index=False)
    print(t.round(4).to_string(index=False), "\ncos(text, oral LR) =", round(float(u @ w_oral), 4), flush=True)


# ----------------------------------------------------------------------------------------- 2 pseudo-labels
def pseudo_labels():
    rows = []
    for name, s0, views, st in ((TACT, S[DUAL], TWO, "dual anchor, frac=0.1,rounds=2,C=0.1"),
                                (C1, S[DANN], ONE, "frac=0.1,rounds=2,C=0.1"),
                                (C2, S[DANN], TWO, "frac=0.1,rounds=1,C=0.001")):
        frac, rounds, c = parse_setting(st)
        for r, (comb, _, idx, lab) in enumerate(retrain(s0, views, frac, c, 3, POOL0, X0), 1):
            yt = YA[idx]
            pos, neg = lab == 1, lab == 0
            rows.append(dict(method=name, round=r, selected=r == rounds, n_per_class=int(pos.sum()),
                             precision_pseudo_positive=yt[pos].mean(), precision_pseudo_negative=1 - yt[neg].mean(),
                             error_pseudo_positive=1 - yt[pos].mean(), error_pseudo_negative=yt[neg].mean(),
                             overall_accuracy=(yt == lab).mean(),
                             eval_auroc=roc_auc_score(YE, comb[NA:NA + NE])))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "b1_pseudo_label_precision.csv", index=False)
    print(t.round(4).to_string(index=False), flush=True)


# ------------------------------------------------------------------------------------ 3 student agreement
def agreement_rows(tag, a_name, b_name, sa, sb, ta, tb, y):
    pa, pb = sa >= ta, sb >= tb
    ea, eb = pa != (y == 1), pb != (y == 1)
    return dict(set=tag, pair=f"{a_name} | {b_name}", spearman=pd.Series(sa).corr(pd.Series(sb), method="spearman"),
                agreement=(pa == pb).mean(), kappa=cohen_kappa_score(pa, pb), error_a=ea.mean(), error_b=eb.mean(),
                both_wrong=(ea & eb).mean(), only_one_wrong=(ea ^ eb).mean(),
                error_correlation=np.corrcoef(ea, eb)[0, 1],
                share_errors_a_corrected_by_b=(ea & ~eb).sum() / max(ea.sum(), 1),
                auroc_average=roc_auc_score(y, (sa - sa.mean()) / sa.std() + (sb - sb.mean()) / sb.std()))


def student_agreement():
    # C2 students (DANN seed, two views, no text) are re-computed; thresholds = Youden point on the validation fold
    c2 = retrain(S[DANN], TWO, 0.1, 0.001, 1, POOL0, X0)[0][1]
    stud = {"TACT Phikon-v2 student": S["TACT: Phikon-v2 student alone"], "TACT PLIP student": S["TACT: PLIP student alone"],
            "C1 Phikon-v2 student": S["Control: DANN-seeded self-training, student alone"],
            "C2 Phikon-v2 student": c2["Phikon-v2"], "C2 PLIP student": c2["PLIP"]}
    thr = {k: protocol.threshold(v, V0, YV0)["youden"] for k, v in stud.items()}
    rows = []
    for tag, (sel, y, _) in sets().items():
        for a, b in (("TACT Phikon-v2 student", "TACT PLIP student"), ("C2 Phikon-v2 student", "C2 PLIP student"),
                     ("TACT Phikon-v2 student", "C1 Phikon-v2 student")):
            rows.append(agreement_rows(tag, a, b, sel(stud[a]), sel(stud[b]), thr[a], thr[b], y))
            rows[-1]["auroc_a"], rows[-1]["auroc_b"] = roc_auc_score(y, sel(stud[a])), roc_auc_score(y, sel(stud[b]))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "b1_student_agreement.csv", index=False)
    print(t.round(3).to_string(index=False), flush=True)


# ------------------------------------------------------------------------------------ 4 non-text anchors
def nontext_anchor():
    """Replace the refined text direction in the dual anchor by a classifier that uses no text:
       NT1 oral logistic regression on PLIP features (target-standardised), C chosen on the validation fold, as the
           refinement strength of the text anchor is;
       NT2 DANN on PLIP features with the last epoch of every seed (fixed, no target label)."""
    n, Sts = protocol.load("plip_targetstd")
    nt1, nt1_set, _ = protocol.pick(n, Sts, V0, YV0)
    nt2 = protocol.load("plip_dann")[1][:, -1].mean(0)
    out = {"NT1 anchor alone (oral LR on PLIP)": nt1, "NT2 anchor alone (PLIP DANN, last epoch)": nt2}
    info = {"NT1 setting": nt1_set}
    for tag, nt in (("NT1", nt1), ("NT2", nt2)):
        anchor = np.mean([zp(nt, POOL0), zp(S[DANN], POOL0)], 0)
        out[f"{tag} + DANN, no retraining"] = anchor
        for views, vt in ((TWO, "two views"), (ONE, "one view")):
            comb, _, st = search_pool(anchor, views, V0, YV0, POOL0, X0)
            out[f"{tag} + DANN, retraining, {vt}"] = comb
            info[f"{tag} {vt}"] = st
    scores = {TACT: S[TACT], C2: S[C2], C1: S[C1], DUAL: S[DUAL], DANN: S[DANN], **out}
    pairs = [(TACT, k) for k in out if "retraining" in k and "no retraining" not in k]
    t, p = evaluate(scores, pairs)
    t["val_auroc"] = [roc_auc_score(YV0, scores[m][V0]) for m in t.method]
    t.to_csv(OUT / "b1_nontext_anchor.csv", index=False)
    p.to_csv(OUT / "b1_nontext_anchor_paired.csv", index=False)
    np.savez(OUT / "b1_nontext_scores.npz", names=list(out), s=np.stack(list(out.values())))
    RES["nontext_settings"] = {k: str(v) for k, v in info.items()}
    print(info, "\n", t.round(3).to_string(index=False), "\n", p.round(3).to_string(index=False), flush=True)


# ---------------------------------------------------------------------------------------- 5 label-free
def label_free():
    """No target label for any setting. DANN: last epoch of each of the three seeds. Text anchor: ensemble of the five
    prompt pairs, refined with lambda = 1 (the smallest strength at which the refined direction stays within 15 degrees
    of the zero-shot direction, a criterion that uses only the oral data and the text; Table b1_text_angles), no
    centring. Retraining: the centre of the grid (starting fraction 0.2, C = 0.01, two rounds); the spread over all 27
    grid settings is reported as well. Threshold: 0 on the standardised output (pool mean), logit 0 for DANN."""
    dann_lf = protocol.load("phikon_v2_dann")[1][:, -1].mean(0)
    n, A = protocol.load("plip_anchors")
    ref_lf = A[n.index("oral-refined|all five pairs|center=False|lam=1.0")]
    dual_lf = np.mean([zp(ref_lf, POOL0), zp(dann_lf, POOL0)], 0)
    out = {"DANN (label-free)": dann_lf, "Dual anchor (label-free), no retraining": dual_lf,
           "PLIP zero-shot (label-free, five-pair ensemble)": A[n.index("text only|all five pairs|center=False")]}
    grid = []
    for tag, s0, views in (("TACT", dual_lf, TWO), ("C1", dann_lf, ONE), ("C2", dann_lf, TWO)):
        for frac, c in GRID_LF:
            for r, (comb, _, _, _) in enumerate(retrain(s0, views, frac, c, 3, POOL0, X0), 1):
                grid.append(dict(method=tag, frac=frac, C=c, rounds=r, eval_auroc=roc_auc_score(YE, comb[NA:NA + NE]),
                                 fresh128_auroc=roc_auc_score(YF[K128], comb[NA + NE:][K128])))
                if (frac, c, r) == (0.2, 0.01, 2):
                    out[f"{tag} (label-free)"] = comb
    g = pd.DataFrame(grid)
    g.to_csv(OUT / "b1_label_free_grid.csv", index=False)
    spread = g.groupby("method")[["eval_auroc", "fresh128_auroc"]].agg(["min", "median", "max"])
    print(spread.round(3), flush=True)
    pairs = [("TACT (label-free)", k) for k in ("DANN (label-free)", "C1 (label-free)", "C2 (label-free)")] + \
            [("TACT (label-free)", TACT)]
    scores = {**out, TACT: S[TACT], DANN: S[DANN]}
    t, p = evaluate(scores, pairs)
    # operating point at the label-free threshold
    ops = []
    for tag, (sel, y, _) in sets().items():
        for k in ("TACT (label-free)", "C1 (label-free)", "C2 (label-free)", "DANN (label-free)"):
            s = sel(zp(out[k], POOL0)) if k != "DANN (label-free)" else sel(out[k])
            yh = s >= 0
            ops.append(dict(set=tag, method=k, sensitivity=yh[y == 1].mean(), specificity=(~yh[y == 0]).mean()))
    o = pd.DataFrame(ops)
    t.to_csv(OUT / "b1_label_free.csv", index=False)
    p.to_csv(OUT / "b1_label_free_paired.csv", index=False)
    o.to_csv(OUT / "b1_label_free_operating.csv", index=False)
    RES["label_free_spread"] = spread.round(4).to_string()
    print(t.round(3).to_string(index=False), "\n", p.round(3).to_string(index=False), "\n",
          o.round(3).to_string(index=False), flush=True)


GRID_LF = protocol.GRID


# --------------------------------------------------------------------------------- 6 semi-supervised
def semi_supervised():
    """Two comparators that train on the 500 labels AND use the unlabelled pool (fixed settings, nothing tuned on
    target data beyond the reference's cross-validated C):
      SSL-ST  self-training of the reference: logistic regression on the labels, then three rounds in which the
              10/20/30% tails of the pool are pseudo-labelled and the classifier is refitted on labels + pseudo-labels;
      TACT+L  TACT whose students are trained on the pseudo-labels plus the 500 true labels, seeded by the dual anchor
              averaged with the reference (TACT's selected retraining settings)."""
    ref, c = reference(V0, YV0, X=X0)
    out = {REF: S[REF]}
    X = X0["Phikon-v2"]
    s = ref.copy()
    for r in range(3):
        f = 0.1 + 0.1 * r
        q = POOL0[np.argsort(s[:NA][POOL0])]
        k = int(len(POOL0) * f)
        idx = np.r_[q[:k], q[-k:], V0]
        lab = np.r_[np.zeros(k), np.ones(k), YV0]
        s = LogisticRegression(C=c, max_iter=3000).fit(X[idx], lab).decision_function(X)
    out["SSL-ST: reference self-trained on labels + pool"] = s
    seed = np.mean([zp(S[DUAL], POOL0), zp(ref, POOL0)], 0)
    o = retrain(seed, TWO, 0.1, 0.1, 2, POOL0, X0, labelled=(V0, YV0))
    out["TACT+L: TACT with the labels added to the students"] = o[1][0]
    scores = {TACT: S[TACT], **out}
    pairs = [(k, REF) for k in out if k != REF] + [(k, TACT) for k in out]
    t, p = evaluate(scores, pairs)
    t.to_csv(OUT / "b1_semi_supervised.csv", index=False)
    p.to_csv(OUT / "b1_semi_supervised_paired.csv", index=False)
    np.savez(OUT / "b1_semi_supervised_scores.npz", names=list(out), s=np.stack(list(out.values())))
    print(t.round(3).to_string(index=False), "\n", p.round(3).to_string(index=False), flush=True)


# --------------------------------------------------------------------------------------- 7 pixel dedup
def first_occurrence(path):
    x = np.load(path, mmap_mode="r")
    seen, keep = set(), np.zeros(len(x), bool)
    for i in range(len(x)):
        h = hashlib.md5(np.ascontiguousarray(x[i]).tobytes()).hexdigest()
        if h not in seen:
            seen.add(h)
            keep[i] = True
    return keep


def pixel_dedup():
    ka = first_occurrence(str(rcfg.cfg.PCAM["adapt"]) + "_x.npy")
    ke = first_occurrence(str(rcfg.cfg.PCAM["test"]) + "_x.npy")
    kf = first_occurrence(rcfg.FRESH / "fresh_x.npy")
    info = dict(adapt_removed=int((~ka).sum()), eval_removed=int((~ke).sum()), fresh_removed=int((~kf).sum()),
                fresh128_removed=int((~kf & K128).sum()), val_fold_duplicates=int((~ka[V0]).sum()))
    pool_dd = POOL0[ka[POOL0]]
    info["pool_after"] = len(pool_dd)
    # share of pseudo-labelled patches that are extra copies in the main TACT run
    o = retrain(S[DUAL], TWO, 0.1, 0.1, 2, POOL0, X0)
    info["tact_round2_pseudo_labels_that_are_repeats"] = float((~ka[o[1][2]]).mean())
    Xd = pool_views(pool_dd)
    dual_dd = np.mean([zp(S["Oral-refined text anchor"], pool_dd), zp(S[DANN], pool_dd)], 0)
    out = {}
    out["TACT, adaptation pool de-duplicated (settings fixed)"] = retrain(dual_dd, TWO, 0.1, 0.1, 2, pool_dd, Xd)[1][0]
    out["C1, adaptation pool de-duplicated (settings fixed)"] = retrain(S[DANN], ONE, 0.1, 0.1, 2, pool_dd, Xd)[1][0]
    out["C2, adaptation pool de-duplicated (settings fixed)"] = retrain(S[DANN], TWO, 0.1, 0.001, 1, pool_dd, Xd)[0][0]
    comb, _, st = search_pool(dual_dd, TWO, V0, YV0, pool_dd, Xd)
    out["TACT, adaptation pool de-duplicated (re-selected)"] = comb
    info["tact_dedup_reselected_setting"] = str(st)
    base = {TACT: S[TACT], DANN: S[DANN], C1: S[C1], C2: S[C2], REF: S[REF]}
    pairs = [(TACT, DANN), (TACT, C1), (TACT, C2), (REF, TACT)]
    t1, p1 = evaluate(base, pairs)                                     # complete sets (128-slide fresh split)
    t2, p2 = evaluate(base, pairs, keep_eval=ke, keep_fresh=kf & K128)  # repeats removed from the test sets
    t3, p3 = evaluate({**base, **out}, [(k, TACT) for k in out], keep_eval=ke, keep_fresh=kf & K128)
    for t, lab in ((t1, "complete"), (t2, "test repeats removed"), (t3, "test repeats removed, pool de-duplicated")):
        t["analysis"] = lab
    for p, lab in ((p1, "complete"), (p2, "test repeats removed"), (p3, "test repeats removed, pool de-duplicated")):
        p["analysis"] = lab
    pd.concat([t1, t2, t3]).to_csv(OUT / "b1_pixel_dedup.csv", index=False)
    pd.concat([p1, p2, p3]).to_csv(OUT / "b1_pixel_dedup_paired.csv", index=False)
    RES["pixel_dedup"] = info
    print(json.dumps(info, indent=1), "\n", pd.concat([t2, t3]).round(3).to_string(index=False), "\n",
          pd.concat([p1, p2, p3]).round(3).to_string(index=False), flush=True)


# --------------------------------------------------------------------------- 8 equivalence and 9 gain over DANN
def equivalence_and_gain():
    st1 = "Control: DANN-seeded self-training, student alone"
    names = [TACT, C1, C2, st1, DANN]
    pairs = [(TACT, C1), (TACT, C2), (TACT, st1), (C1, DANN), (C2, DANN), (st1, DANN)]
    rows = []
    allsets = dict(sets())
    allsets["fresh split (129 slides)"] = (lambda s: s[NA + NE:], YF, SF)
    for tag, (sel, y, sl) in allsets.items():
        _, p = summarise({k: sel(S[k]) for k in names}, y, sl, pairs, tag)
        rows.append(p)
    p = pd.concat(rows)
    for m in (0.01, 0.02, 0.03):
        p[f"within_+-{m}"] = (p.lo90 > -m) & (p.hi90 < m)
    p.to_csv(OUT / "b1_equivalence_and_gain.csv", index=False)
    print(p.round(3).to_string(index=False), flush=True)


# ----------------------------------------------------------------------------------------- 10 calibration
def ece(p, y, bins=10):
    e = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, e[1:-1]), 0, bins - 1)
    return sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any())


def calibration():
    rows, hist = [], []
    for k in (TACT, DANN, C1, C2, REF):
        s = S[k]
        mapped = protocol.score_map(s, THR[k]["youden"])
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(s[V0][:, None], YV0)
        pc = platt.predict_proba(s[:, None])[:, 1]
        for tag, (sel, y, _) in sets().items():
            for kind, p in (("prediction score (validation-threshold map)", mapped), ("Platt-scaled on validation fold", pc)):
                q = np.clip(sel(p), 1e-6, 1 - 1e-6)
                lg = np.log(q / (1 - q))
                m = LogisticRegression(C=1e6, max_iter=1000).fit(lg[:, None], y)
                rows.append(dict(set=tag, method=k, score=kind, ece=ece(q, y), brier=np.mean((q - y) ** 2),
                                 slope=float(m.coef_[0, 0]), intercept=float(m.intercept_[0]),
                                 share_extreme=float(((q < 0.05) | (q > 0.95)).mean())))
                if k in (TACT, DANN):
                    e = np.linspace(0, 1, 11)
                    b = np.clip(np.digitize(q, e[1:-1]), 0, 9)
                    for j in range(10):
                        hist.append(dict(set=tag, method=k, score=kind, bin=j, n=int((b == j).sum()),
                                         n_pos=int(((b == j) & (y == 1)).sum()),
                                         mean_pred=float(q[b == j].mean()) if (b == j).any() else np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "b1_calibration.csv", index=False)
    pd.DataFrame(hist).to_csv(OUT / "b1_calibration_bins.csv", index=False)
    print(t.round(3).to_string(index=False), flush=True)


# --------------------------------------------------------------------------------------------- 11 timing
def timing():
    r = {}
    for name, s0, views, (frac, rounds, c) in (("TACT retraining (two views, 2 rounds)", S[DUAL], TWO, (0.1, 2, 0.1)),
                                               ("C1 retraining (one view, 2 rounds)", S[DANN], ONE, (0.1, 2, 0.1))):
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            retrain(s0, views, frac, c, rounds, POOL0, X0)
            ts.append(time.perf_counter() - t)
        r[name] = float(np.median(ts))
    t = time.perf_counter()
    search_pool(S[DUAL], TWO, V0, YV0, POOL0, X0)
    r["TACT grid search (27 settings, two views)"] = time.perf_counter() - t
    t = time.perf_counter()
    search_pool(S[DANN], ONE, V0, YV0, POOL0, X0)
    r["C1 grid search (27 settings, one view)"] = time.perf_counter() - t
    RES["timing_seconds_cpu"] = r
    print(r, flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["text_angles", "pseudo_labels", "student_agreement", "nontext_anchor", "label_free",
                             "semi_supervised", "pixel_dedup", "equivalence_and_gain", "calibration", "timing"]
    for w in which:
        print(f"===== {w}", flush=True)
        globals()[w]()
    f = OUT / "b1_summary.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(RES)
    f.write_text(json.dumps(old, indent=1, default=str))
