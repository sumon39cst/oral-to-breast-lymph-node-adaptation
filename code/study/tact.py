"""TACT: text-anchored cross-organ co-training.

1  Text anchor      a PLIP text direction w0 = t(metastasis) - t(normal lymph node) defines the target task
                    without any image label.
2  Oral refinement  the direction is refined with oral carcinoma labels, w = w0 + delta, with a penalty
                    lambda * ||delta||^2 that keeps it near the text prior, so oral supervision sharpens the
                    generic "carcinoma versus benign" axis without importing oral-specific context. Each
                    domain is centred on its own mean embedding (label-free alignment).
3  Co-training      the refined scorer pseudo-labels the most confident fraction of the unlabelled lymph-node
                    pool; two students are fitted on independent views of the same patches (Phikon-v2 and
                    PLIP image features), their standardised scores are averaged with the anchor, and the
                    pseudo-labelled fraction grows over rounds.
4  Output           average of the anchor and both students; operating threshold from the validation fold.

Settings (lambda, centring, prompt set, starting fraction, rounds, C) are chosen on the 500-patch target
validation fold, exactly as for the comparators. Outputs to results/predictions/tact_*.npy.
"""
import itertools
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import cfg
from common import PLIP_DIR, finalise, raw_from_prob, load_view, target_val, val_auc, zs

DEV = "cuda"


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def refine(xo, yo, w0, lam, epochs=300):
    """Logistic regression on oral PLIP embeddings with weights w0 + delta and penalty lam * ||delta||^2."""
    X, Y = torch.tensor(xo, device=DEV), torch.tensor(yo, dtype=torch.float32, device=DEV)
    u = torch.tensor(unit(w0), device=DEV)
    delta = torch.zeros_like(u, requires_grad=True)
    a = torch.tensor(20.0, device=DEV, requires_grad=True)          # scale (CLIP-style temperature)
    b = torch.zeros((), device=DEV, requires_grad=True)
    pw = torch.tensor((yo == 0).sum() / max((yo == 1).sum(), 1), device=DEV)
    opt = torch.optim.LBFGS([delta, a, b], lr=0.5, max_iter=epochs, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = torch.nn.functional.binary_cross_entropy_with_logits(a * (X @ (u + delta)) + b, Y, pos_weight=pw) + \
            lam * (delta ** 2).sum()
        l.backward()
        return l
    opt.step(closure)
    return (u + delta).detach().cpu().numpy()


def cotrain(s0, views, pool, frac, rounds, c, step=0.1):
    """Two-view co-training on the unlabelled pool, seeded by anchor scores s0 (adaptation pool order)."""
    teacher = zs(s0, s0[pool])
    students = {}
    for r in range(rounds):
        f = min(frac + step * r, 0.45)
        q = pool[np.argsort(teacher[pool])]
        k = int(len(pool) * f)
        idx, lab = np.r_[q[:k], q[-k:]], np.r_[np.zeros(k), np.ones(k)]
        for name, (za, zt) in views.items():
            m = LogisticRegression(C=c, max_iter=3000).fit(za[idx], lab)
            students[name] = (m.decision_function(za), m.decision_function(zt))
        teacher = np.mean([zs(s0, s0[pool])] + [zs(v[0], v[0][pool]) for v in students.values()], 0)
    return students


def combine(s0a, s0t, students, pool):
    ref = [s0a[pool]] + [v[0][pool] for v in students.values()]
    sa = np.mean([zs(s0a, ref[0])] + [zs(v[0], r) for v, r in zip(students.values(), ref[1:])], 0)
    st = np.mean([zs(s0t, ref[0])] + [zs(v[1], r) for v, r in zip(students.values(), ref[1:])], 0)
    return sa, st


def main():
    v, yv, pool = target_val()
    (po_tr, yo_tr), _, pa, pt = load_view("plip")
    (fo_tr, _), _, fa, ft = load_view("phikon_v2")
    tp = np.load(PLIP_DIR / "text_pairs.npy")
    w_all = tp[:, 1] - tp[:, 0]
    prompts = {f"pair {i}": w_all[i] for i in range(len(w_all))} | {"all five pairs": w_all.mean(0)}

    def centred(center):
        if not center:
            return po_tr, pa, pt
        return unit(po_tr - po_tr.mean(0)), unit(pa - pa[pool].mean(0)), unit(pt - pa[pool].mean(0))

    # ---------------------------------------------------------------- stage 1-2: anchor and oral refinement
    log, anchors = [], {}
    for (pn, w0), center in itertools.product(prompts.items(), (False, True)):
        xo, xa_, xt_ = centred(center)
        anchors[("text only", pn, center)] = (xa_ @ w0, xt_ @ w0)
        for lam in (0.01, 0.1, 1.0, 10.0):
            w = refine(xo, yo_tr, w0, lam)
            anchors[("oral-refined", pn, center, lam)] = (xa_ @ w, xt_ @ w)
    for k, (sa, _) in anchors.items():
        log.append(dict(stage="anchor", setting=str(k), val_auroc=val_auc(sa)))
    best_text = max((k for k in anchors if k[0] == "text only"), key=lambda k: val_auc(anchors[k][0]))
    best_ref = max((k for k in anchors if k[0] == "oral-refined"), key=lambda k: val_auc(anchors[k][0]))
    print("text anchor", best_text, round(val_auc(anchors[best_text][0]), 3), flush=True)
    print("oral-refined anchor", best_ref, round(val_auc(anchors[best_ref][0]), 3), flush=True)

    # ---------------------------------------------------------------- stage 3: two-view co-training
    sf, sp = StandardScaler().fit(fa[pool]), StandardScaler().fit(pa[pool])
    VIEWS = {"Phikon-v2": (sf.transform(fa), sf.transform(ft)), "PLIP": (sp.transform(pa), sp.transform(pt))}
    grid = list(itertools.product((0.1, 0.2, 0.3), (1, 2, 3), (1e-3, 1e-2, 1e-1)))

    def search(anchor_key, views, tag):
        s0a, s0t = anchors[anchor_key]
        best = None
        for frac, rounds, c in grid:
            st = cotrain(s0a, views, pool, frac, rounds, c)
            sa, stt = combine(s0a, s0t, st, pool)
            a = val_auc(sa)
            log.append(dict(stage=tag, setting=f"frac={frac},rounds={rounds},C={c}", val_auroc=a))
            if best is None or a > best[0]:
                best = (a, f"frac={frac},rounds={rounds},C={c}", sa, stt, st)
        print(tag, best[1], round(best[0], 3), flush=True)
        return best

    # dual anchor: the oral-refined text anchor plus the domain-adversarial oral teacher (Phikon-v2 DANN,
    # trained with oral labels and the unlabelled pool; epoch chosen on the validation fold)
    da = np.load(cfg.PRED / "v2_DANN_phikon_v2_adapt_score.npy")
    dt = raw_from_prob(da, np.load(cfg.PRED / "v2_DANN_phikon_v2.npy"))
    ra, rt = anchors[best_ref]
    anchors["dual"] = (np.mean([zs(ra, ra[pool]), zs(da, da[pool])], 0),
                       np.mean([zs(rt, ra[pool]), zs(dt, da[pool])], 0))
    log.append(dict(stage="anchor", setting="dual", val_auroc=val_auc(anchors["dual"][0])))
    print("dual anchor", round(val_auc(anchors["dual"][0]), 3), flush=True)
    single = search(best_ref, VIEWS, "co-training from the oral-refined text anchor")
    dual = search("dual", VIEWS, "co-training from the dual anchor")
    full = max(single, dual, key=lambda b: b[0])
    full_anchor = "dual" if full is dual else "oral-refined text anchor"
    print("TACT (full) uses", full_anchor, round(full[0], 3), flush=True)
    no_oral = search(best_text, VIEWS, "co-training from text anchor (no oral refinement)")
    one_view = search("dual", {"Phikon-v2": VIEWS["Phikon-v2"]}, "single-view co-training (Phikon-v2)")

    preds = {
        "tact_full": (full[2], full[3]),
        "tact_abl_text_anchor": anchors[best_text],
        "tact_abl_oral_refined_anchor": anchors[best_ref],
        "tact_abl_dual_anchor": anchors["dual"],
        "tact_abl_cotrain_single_anchor": (single[2], single[3]),
        "tact_abl_no_oral_refinement": (no_oral[2], no_oral[3]),
        "tact_abl_single_view": (one_view[2], one_view[3]),
        "tact_abl_student_phikon": full[4]["Phikon-v2"],
        "tact_abl_student_plip": full[4]["PLIP"],
    }
    for k, (sa, st) in preds.items():
        np.save(cfg.PRED / f"{k}.npy", finalise(sa, st))
        np.save(cfg.PRED / f"{k}_adapt_score.npy", sa)
    pd.DataFrame(log).to_csv(cfg.TAB / "tact_selection_log.csv", index=False)
    (cfg.TAB / "tact_selected.json").write_text(json.dumps(
        {"full_anchor": full_anchor, "text_anchor": str(best_text), "oral_refined_anchor": str(best_ref), "full": full[1],
         "no_oral_refinement": no_oral[1], "single_view": one_view[1],
         "val_auroc": {k: val_auc(s[0]) for k, s in preds.items()}}, indent=1))


if __name__ == "__main__":
    main()
