"""Audits requested in review (run after the pipeline was frozen; settings are not changed here).

1  Centring (comment 6): text-only AUROC on the validation fold with (a) raw embeddings, (b) mean
   subtraction only, (c) mean subtraction followed by L2 re-normalisation (the implemented variant).
2  Source data quality (comment 12): near-duplicate pairs among the oral training images (difference
   hash + embedding cosine, from the first study's audit), label conflicts, cross-collection pairs;
   collection-class confounding (class mix per collection, collection predictability, within-
   collection AUROC of an oral classifier, and whether "looking like the mostly-malignant collection"
   predicts lymph-node metastasis).
3  Deduplication sensitivity: DANN and the refined anchor re-fitted on oral training images with one
   member of every near-duplicate pair removed; TACT re-run with the settings selected in the main
   analysis (nothing re-selected).
4  Errors (comment 12): false-positive rate of TACT at the validation threshold for negatives from
   normal slides, negatives from tumour slides, and negatives whose tumour lies outside the labelled
   central 32 x 32 px region (PatchCamelyon metadata: tumor_patch = True, center_tumor_patch = False).
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

import rcfg
import protocol
from rcfg import COMP, FRESH, RPRED, RTAB, SEEDS
from common import PLIP_DIR, load_view, target_val
from evaluate import eval_labels

NA, NE = 20000, 20000
FIRST = rcfg.cfg.FIRST


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def centring_check(rows):
    V, yV, pool = target_val()
    (xo, _), _, xa, _ = load_view("plip")
    tp = np.load(PLIP_DIR / "text_pairs.npy")
    w = tp[:, 1] - tp[:, 0]
    mu = xa[pool].mean(0)
    for i, wi in enumerate(list(w) + [w.mean(0)]):
        rows.append(dict(prompt=f"pair {i}" if i < 5 else "all five pairs",
                         raw=roc_auc_score(yV, (xa @ wi)[V]),
                         mean_subtracted=roc_auc_score(yV, ((xa - mu) @ wi)[V]),
                         mean_subtracted_then_renormalised=roc_auc_score(yV, (unit(xa - mu) @ wi)[V])))
    return pd.DataFrame(rows)


def source_audit():
    dev = pd.read_csv(rcfg.cfg.DEV_INDEX)
    tr = dev.decoded.to_numpy() & (dev.native_split == "train").to_numpy()
    p = pd.read_csv(FIRST / "result_prediction" / "revision" / "M6_near_duplicate_pairs.csv")
    lab = dev.label.to_numpy()
    p = p[tr[p.i] & tr[p.j]].copy()
    p["label_conflict"] = lab[p.i] != lab[p.j]
    p["cross_collection"] = p.ds_i != p.ds_j
    out = dict(oral_training_images=int(tr.sum()), near_duplicate_pairs_in_training=len(p),
               images_involved=len(set(p.i) | set(p.j)), pairs_with_conflicting_labels=int(p.label_conflict.sum()),
               cross_collection_pairs=int(p.cross_collection.sum()),
               exact_hash_pairs=int((p.hamming == 0).sum()))
    # one member of each pair removed (greedy, keeps the lower index)
    drop = set()
    for i, j in zip(p.i, p.j):
        if i not in drop and j not in drop:
            drop.add(max(i, j))
    out["images_removed_for_dedup"] = len(drop)

    # collection-class confounding
    (xo, yo), (xv, yvo), _, xe = load_view("phikon_v2")
    ds_tr, ds_va = dev.dataset.to_numpy()[tr], dev.dataset.to_numpy()[dev.decoded & (dev.native_split == "val")]
    mix = pd.crosstab(ds_tr, yo, normalize="index").rename(columns={0: "normal", 1: "malignant"})
    s = StandardScaler().fit(xo)
    zo, zv, ze = s.transform(xo), s.transform(xv), s.transform(xe)
    coll = LogisticRegression(C=1e-3, max_iter=3000).fit(zo, ds_tr)
    out["collection_accuracy_on_oral_validation"] = float((coll.predict(zv) == ds_va).mean())
    prior = mix.malignant.to_dict()
    out["auroc_collection_prior_only_oral_validation"] = float(roc_auc_score(yvo, [prior[d] for d in ds_va]))
    clf = LogisticRegression(C=1e-3, max_iter=3000, class_weight="balanced").fit(zo, yo)
    pv = clf.decision_function(zv)
    out["oral_classifier_auroc_oral_validation_pooled"] = float(roc_auc_score(yvo, pv))
    for d in ("ds1", "ds2", "ds3"):
        m = ds_va == d
        out[f"oral_classifier_auroc_oral_validation_{d}"] = float(roc_auc_score(yvo[m], pv[m]))
    ye, _ = eval_labels()
    pe = coll.predict_proba(ze)
    for k, d in enumerate(coll.classes_):
        out[f"lymph_node_eval_auroc_of_p({d})"] = float(roc_auc_score(ye, pe[:, k]))
        out[f"lymph_node_eval_share_assigned_{d}"] = float((pe.argmax(1) == k).mean())
    return out, mix, np.array(sorted(drop)), tr


def dedup_sensitivity(drop, tr):
    """Re-fit the oral-dependent parts without near-duplicates, keep every selected setting."""
    import torch
    from r1_components import dann, refine
    sel = pd.read_csv(RTAB / "selected_settings.csv").set_index("method").setting
    keep_rows = ~np.isin(np.flatnonzero(tr), drop)                      # rows of the training matrix kept
    V, yV, pool = target_val()
    res = {}
    # DANN (Phikon-v2), same seeds, epochs chosen per seed on the validation fold as before
    (xo, yo), _, xa, xe = load_view("phikon_v2")
    xf = np.load(FRESH / "fresh_phikon_v2.npy")
    s = StandardScaler().fit(xo[keep_rows])
    st = StandardScaler().fit(xa[pool])
    xall = st.transform(np.concatenate([xa, xe, xf]))
    S = np.stack([dann(s.transform(xo[keep_rows]), yo[keep_rows], xall[:NA][pool], xall, sd) for sd in SEEDS])
    dann_s, ep = protocol.per_seed_epoch(S, V, yV)
    # refined anchor with the selected prompt / centring / lambda
    name = sel["Oral-refined text anchor"]
    _, prompt, center, lam = name.split("|")
    center, lam = center.endswith("True"), float(lam.split("=")[1])
    (po, pyo), _, pa, pe = load_view("plip")
    pf = np.load(FRESH / "fresh_plip.npy")
    pall = np.concatenate([pa, pe, pf])
    tp = np.load(PLIP_DIR / "text_pairs.npy")
    w = tp[:, 1] - tp[:, 0]
    w0 = w.mean(0) if prompt == "all five pairs" else w[int(prompt.split()[1])]
    po, pyo = po[keep_rows], pyo[keep_rows]
    if center:
        po, pall = unit(po - po.mean(0)), unit(pall - pall[:NA][pool].mean(0))
    wr = refine(po, pyo, w0, lam)[0]
    ref = pall @ wr
    dual = np.mean([protocol.zpool(ref), protocol.zpool(dann_s)], 0)
    full = sel["TACT (full)"]
    anchor = dual if full.startswith("dual") else ref
    kv = dict(x.split("=") for x in full.split(", ")[1].split(","))
    outs = protocol.cotrain(anchor, ["Phikon-v2", "PLIP"], float(kv["frac"]), float(kv["C"]))
    tact = outs[int(kv["rounds"]) - 1][0]
    ye, _ = eval_labels()
    yf = pd.read_csv(FRESH / "fresh_index.csv").label.to_numpy()
    for k, v in (("DANN (Phikon-v2), deduplicated oral data", dann_s), ("TACT (full), deduplicated oral data", tact)):
        res[k] = dict(val_auroc=roc_auc_score(yV, v[V]), eval_auroc=roc_auc_score(ye, v[NA:NA + NE]),
                      fresh_auroc=roc_auc_score(yf, v[NA + NE:]))
    res["dedup_dann_epochs"] = [e + 1 for e in ep]
    return res


def errors():
    z = np.load(RPRED / "main_scores.npz")
    S = dict(zip(z["names"], z["s"]))
    thr = json.loads((RPRED / "main_thresholds.json").read_text())
    meta = pd.read_csv(FIRST / "dataset" / "pcam" / "camelyonpatch_level_2_split_train_meta.csv")
    ev = pd.read_csv(str(rcfg.cfg.PCAM["test"]) + "_index.csv")
    m = meta.iloc[ev.pcam_index.to_numpy()].reset_index(drop=True)
    fi = pd.read_csv(FRESH / "fresh_index.csv")
    sets = {"evaluation pool": (ev.label.to_numpy(), ev.wsi.to_numpy(), m.tumor_patch.to_numpy(), slice(NA, NA + NE)),
            "fresh test split": (fi.label.to_numpy(), fi.wsi.to_numpy(), fi.tumor_patch.to_numpy(), slice(NA + NE, None))}
    rows = []
    for tag, (y, wsi, anytum, sl) in sets.items():
        normal_slide = np.array(["normal" in w for w in wsi])
        groups = {"negatives from normal slides": (y == 0) & normal_slide,
                  "negatives from tumour slides, no tumour in patch": (y == 0) & ~normal_slide & ~anytum,
                  "negatives with tumour outside the central region": (y == 0) & anytum,
                  "positives": y == 1}
        for meth in ("TACT (full)", "DANN (Phikon-v2)", "Control: DANN-seeded self-training (Phikon-v2)"):
            s = S[meth][sl]
            pos = s >= thr[meth]["youden"]
            for g, mask in groups.items():
                rows.append(dict(set=tag, method=meth, group=g, n=int(mask.sum()),
                                 called_positive=float(pos[mask].mean()) if mask.any() else np.nan))
    return pd.DataFrame(rows)


def main():
    c = centring_check([])
    c.to_csv(RTAB / "audit_centring.csv", index=False)
    print(c.round(4).to_string(index=False), flush=True)
    a, mix, drop, tr = source_audit()
    mix.to_csv(RTAB / "audit_collection_class_mix.csv")
    print(json.dumps(a, indent=1), flush=True)
    e = errors()
    e.to_csv(RTAB / "audit_errors.csv", index=False)
    print(e.round(3).to_string(index=False), flush=True)
    d = dedup_sensitivity(drop, tr)
    a["dedup_sensitivity"] = d
    (RTAB / "audit_source.json").write_text(json.dumps(a, indent=1))
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
