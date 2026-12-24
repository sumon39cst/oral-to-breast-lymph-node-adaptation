"""Biomedicines revision: analyses that re-train the domain-adversarial teacher (GPU).

 imbalance     R1.5   unlabelled pool with 20%, 10% and 5% metastatic patches (all negatives kept, positives
                      subsampled); DANN re-trained on that pool, TACT / C1 with the main settings and re-selected,
                      pseudo-label precision per round
 indep_dann    R1.9   three further DANN seed triplets (independent initialisations), stored for the repeated draws
 collections   R1.11 / R2.5  oral source data without DS1, without DS2, without DS3, and class-balanced within each
                      collection; DANN epochs re-selected per seed on the validation fold (same rule as the main
                      analysis), refined anchor re-fitted, TACT / C1 / C2 re-selected
 encoders      R1.8   inference cost of the two frozen encoders
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"E:\JOURNAL WORK MDPI\second paper\paper\biomedicines_r1\code")
from b0_common import (NA, NE, OUT, POOL0, V0, YA, YE, YF, YV0, K128, SF, SE, main_scores, pool_views, protocol,
                       rcfg, retrain, search_pool, zp, load_view, PLIP_DIR, summarise, sets)
sys.path.insert(0, r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1\code")
from r1_components import dann, refine  # noqa: E402

S, THR = main_scores()
TWO, ONE = ["Phikon-v2", "PLIP"], ["Phikon-v2"]
SEEDS = (2026, 2027, 2028)
RES = {}


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def phikon_all():
    (xo, yo), _, xa, xe = load_view("phikon_v2")
    return xo, yo, np.concatenate([xa, xe, np.load(rcfg.FRESH / "fresh_phikon_v2.npy").astype(np.float32)])


def plip_all():
    (xo, yo), _, xa, xe = load_view("plip")
    return xo, yo, np.concatenate([xa, xe, np.load(rcfg.FRESH / "fresh_plip.npy").astype(np.float32)])


def train_dann(rows, pool, seeds=SEEDS, log=None):
    """DANN on Phikon-v2 exactly as in the main analysis, with oral rows `rows` and unlabelled pool `pool`."""
    xo, yo, xall = phikon_all()
    xo, yo = xo[rows], yo[rows]
    s = StandardScaler().fit(xo)
    st = StandardScaler().fit(xall[:NA][pool])
    zo, zall = s.transform(xo), st.transform(xall)
    t = time.perf_counter()
    Sd = np.stack([dann(zo, yo, zall[:NA][pool], zall, sd) for sd in seeds])
    if log is not None:
        log.append((time.perf_counter() - t) / len(seeds))
    return Sd


def refined_anchor(rows):
    xo, yo, pall = plip_all()
    tp = np.load(PLIP_DIR / "text_pairs.npy")
    w0 = (tp[:, 1] - tp[:, 0]).mean(0)                       # selected: ensemble of the five pairs, lambda = 1
    wr = refine(xo[rows], yo[rows], w0, 1.0)[0]
    return pall @ wr


def auc_row(tag, name, s, **kw):
    return dict(analysis=tag, method=name, val_auroc=roc_auc_score(YV0, s[V0]),
                eval_auroc=roc_auc_score(YE, s[NA:NA + NE]), fresh128_auroc=roc_auc_score(YF[K128], s[NA + NE:][K128]),
                **kw)


def n_oral():
    xo, _, _ = phikon_all()
    return len(xo)


def repro():
    """Check: re-training DANN with the main data and seeds reproduces the stored components."""
    Sd = train_dann(np.arange(n_oral()), POOL0, seeds=(2026,))
    old = protocol.load("phikon_v2_dann")[1][0]
    RES["dann_repro_max_abs_diff"] = float(np.abs(Sd[0] - old).max())
    RES["dann_repro_eval_auroc_new_old_epoch30"] = [roc_auc_score(YE, Sd[0, -1][NA:NA + NE]),
                                                    roc_auc_score(YE, old[-1][NA:NA + NE])]
    print(RES, flush=True)


# ------------------------------------------------------------------------------------------- imbalance
def imbalance():
    rng = np.random.default_rng(2026)
    neg, pos = POOL0[YA[POOL0] == 0], POOL0[YA[POOL0] == 1]
    rows_all = np.arange(n_oral())
    ref = S["Oral-refined text anchor"]
    out, prec, times = [], [], []
    for pi in (0.5, 0.2, 0.1, 0.05):
        if pi == 0.5:
            pool, dann_s, ep = POOL0, S["DANN (Phikon-v2)"], "main"
        else:
            npos = int(round(len(neg) * pi / (1 - pi)))
            pool = np.sort(np.r_[neg, rng.choice(pos, npos, replace=False)])
            Sd = train_dann(rows_all, pool, log=times)
            dann_s, ep = protocol.per_seed_epoch(Sd, V0, YV0)
        X = pool_views(pool)
        dual = np.mean([zp(ref, pool), zp(dann_s, pool)], 0)
        tag = f"pool prevalence {pi:.0%} (n = {len(pool)})"
        out.append(auc_row(tag, "DANN", dann_s, epochs=str(ep)))
        out.append(auc_row(tag, "Dual anchor, no retraining", dual))
        for name, s0, views, fixed in (("TACT", dual, TWO, (0.1, 2, 0.1)), ("C1", dann_s, ONE, (0.1, 2, 0.1))):
            o = retrain(s0, views, fixed[0], fixed[2], 3, pool, X)
            out.append(auc_row(tag, f"{name}, main settings", o[fixed[1] - 1][0]))
            for r, (_, _, idx, lab) in enumerate(o, 1):
                yt = YA[idx]
                prec.append(dict(analysis=tag, method=name, round=r, n_per_class=int((lab == 1).sum()),
                                 precision_pseudo_positive=yt[lab == 1].mean(),
                                 precision_pseudo_negative=1 - yt[lab == 0].mean()))
            comb, _, st = search_pool(s0, views, V0, YV0, pool, X)
            out.append(auc_row(tag, f"{name}, re-selected", comb, setting=str(st)))
        print(pd.DataFrame(out).tail(6).round(3).to_string(index=False), flush=True)
    pd.DataFrame(out).to_csv(OUT / "b2_imbalance.csv", index=False)
    pd.DataFrame(prec).to_csv(OUT / "b2_imbalance_pseudo_labels.csv", index=False)
    RES["dann_seconds_per_seed"] = float(np.median(times)) if times else None
    print(pd.DataFrame(prec).round(3).to_string(index=False), flush=True)


# ------------------------------------------------------------------------------------------ independent DANN
def indep_dann():
    rows_all = np.arange(n_oral())
    for k, base in enumerate((3026, 4026, 5026), 1):
        Sd = train_dann(rows_all, POOL0, seeds=(base, base + 1, base + 2))
        np.savez_compressed(OUT / f"b2_dann_set{k}.npz", s=Sd.astype(np.float32))
        d, ep = protocol.per_seed_epoch(Sd, V0, YV0)
        print(f"set {k}", ep, auc_row(f"DANN set {k}", "DANN", d), flush=True)


# ------------------------------------------------------------------------------------------- collections
def collections():
    dev = pd.read_csv(rcfg.cfg.DEV_INDEX)
    tr = dev.decoded.to_numpy() & (dev.native_split == "train").to_numpy()
    ds, y = dev.dataset.to_numpy()[tr], dev.label.to_numpy()[tr]
    rng = np.random.default_rng(2026)
    bal = []
    for d in ("ds1", "ds2", "ds3"):
        i0, i1 = np.flatnonzero((ds == d) & (y == 0)), np.flatnonzero((ds == d) & (y == 1))
        m = min(len(i0), len(i1))
        bal += list(rng.choice(i0, m, replace=False)) + list(rng.choice(i1, m, replace=False))
    variants = {"without DS1": np.flatnonzero(ds != "ds1"), "without DS2": np.flatnonzero(ds != "ds2"),
                "without DS3": np.flatnonzero(ds != "ds3"), "class-balanced within each collection": np.sort(bal)}
    X = pool_views(POOL0)
    out, scores = [], {}
    for tag, rows in variants.items():
        comp = pd.crosstab(ds[rows], y[rows]).to_dict()
        Sd = train_dann(rows, POOL0)
        dann_s, ep = protocol.per_seed_epoch(Sd, V0, YV0)
        ref = refined_anchor(rows)
        dual = np.mean([zp(ref, POOL0), zp(dann_s, POOL0)], 0)
        info = dict(n_images=len(rows), malignant_share=float(y[rows].mean()), composition=str(comp))
        out.append(auc_row(tag, "DANN", dann_s, epochs=str([e + 1 for e in ep]), **info))
        out.append(auc_row(tag, "Oral-refined text anchor", ref))
        for name, s0, views in (("TACT", dual, TWO), ("C1", dann_s, ONE), ("C2", dann_s, TWO)):
            comb, _, st = search_pool(s0, views, V0, YV0, POOL0, X)
            out.append(auc_row(tag, f"{name}, re-selected", comb, setting=str(st)))
            scores[f"{tag}|{name}"] = comb
        scores[f"{tag}|DANN"] = dann_s
        print(pd.DataFrame(out).tail(5).round(3).to_string(index=False), flush=True)
    t = pd.DataFrame(out)
    t.to_csv(OUT / "b2_collections.csv", index=False)
    np.savez_compressed(OUT / "b2_collection_scores.npz", names=list(scores), s=np.stack(list(scores.values())))
    # intervals for the main rows on both test sets
    rows = []
    for tag, (sel, yy, sl) in sets().items():
        a, _ = summarise({k: sel(v) for k, v in scores.items()}, yy, sl, (), tag)
        rows.append(a)
    pd.concat(rows).to_csv(OUT / "b2_collections_ci.csv", index=False)


# ---------------------------------------------------------------------------------------------- encoders
def encoders():
    import torch
    from transformers import AutoModel, CLIPModel
    dev = "cuda"
    res = {}
    x = torch.randn(64, 3, 224, 224, device=dev)
    for name, load, fwd in (
            ("Phikon-v2 (ViT-L/16)", lambda: AutoModel.from_pretrained("owkin/phikon-v2"),
             lambda m, x: m(pixel_values=x).last_hidden_state[:, 0]),
            # same architecture and configuration as PLIP (run time does not depend on the weight values; the PLIP
            # checkpoint is a .bin file that this torch version refuses to load)
            ("PLIP image encoder (ViT-B/32)", lambda: CLIPModel(__import__("transformers").CLIPConfig.from_pretrained(
                "vinid/plip")), lambda m, x: m.get_image_features(pixel_values=x))):
        m = load().to(dev).eval()
        params = sum(p.numel() for n, p in m.named_parameters() if "text" not in n) / 1e6
        with torch.no_grad():
            for _ in range(3):
                fwd(m, x)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(10):
                fwd(m, x)
            torch.cuda.synchronize()
        res[name] = dict(params_million=round(params, 1), images_per_second=round(640 / (time.perf_counter() - t), 1))
        del m
        torch.cuda.empty_cache()
        print(name, res[name], flush=True)
    RES["encoders"] = res


if __name__ == "__main__":
    which = sys.argv[1:] or ["imbalance", "indep_dann", "collections", "encoders"]
    for w in which:
        print(f"===== {w}", flush=True)
        globals()[w]()
    f = OUT / "b2_summary.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(RES)
    f.write_text(json.dumps(old, indent=1, default=str))
