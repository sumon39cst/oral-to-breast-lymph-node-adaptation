"""Biomedicines revision: repeated selection (20 random label draws per budget), revised as requested.

Changes from the earlier repeated-draw analysis (paper/revised_2, r8):
  R2.4   the drawn labelled patches are removed from that draw's unlabelled pool (pseudo-labelling and
         standardisation use all adaptation patches except the draw's own labelled ones), and every selected model
         is scored on the evaluation pool and on the fresh split without the duplicated slide (128 slides);
  R1.4   two non-text anchors replace the refined text direction (NT1: oral logistic regression on PLIP features, C
         chosen on the draw like the refinement strength; NT2: PLIP DANN, last epoch, fixed);
  R1.10  semi-supervised comparators that train on the drawn labels and the pool (SSL-ST, TACT+L);
  R1.9   with argument --dann k, the DANN runs are replaced by an independently initialised seed triplet (b2).
Draw seeds are those of the earlier analysis, so draw d of budget n holds the same labelled patches.
Usage: b3_draws.py <budget> [--dann k]
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, r"E:\JOURNAL WORK MDPI\second paper\paper\biomedicines_r1\code")
from b0_common import (NA, NE, OUT, YA, YE, YF, K128, pool_views, protocol, reference, retrain, search_pool, zp)

TWO, ONE = ["Phikon-v2", "PLIP"], ["Phikon-v2"]


def draw(n, d):
    rng = np.random.default_rng(10_000 + 100 * n + d)
    while True:
        V = np.sort(rng.choice(NA, n, replace=False))
        if 0 < YA[V].sum() < n:
            return V


def main():
    n = int(sys.argv[1])
    dset = sys.argv[sys.argv.index("--dann") + 1] if "--dann" in sys.argv else "main"
    Sd = protocol.load("phikon_v2_dann")[1] if dset == "main" else np.load(OUT / f"b2_dann_set{dset}.npz")["s"]
    na, A = protocol.load("plip_anchors")
    ri = [i for i, k in enumerate(na) if k.startswith("oral-refined")]
    ti = [i for i, k in enumerate(na) if k.startswith("text only")]
    nts, Sts = protocol.load("plip_targetstd")
    nt2 = protocol.load("plip_dann")[1][:, -1].mean(0)
    rows, f = [], OUT / f"b3_draws_n{n}_dann-{dset}.csv"
    for d in range(20):
        t0 = time.time()
        V = draw(n, d)
        yV = YA[V]
        pool = np.setdiff1d(np.arange(NA), V)
        X = pool_views(pool)
        out = {}
        dann, ep = protocol.per_seed_epoch(Sd, V, yV)
        ref, ref_set, _ = protocol.pick([na[i] for i in ri], A[ri], V, yV)
        out["PLIP zero-shot"] = protocol.pick([na[i] for i in ti], A[ti], V, yV)[0]
        out["DANN (Phikon-v2)"] = dann
        dual = np.mean([zp(ref, pool), zp(dann, pool)], 0)
        out["Dual anchor, no retraining"] = dual
        c_d, _, s_d = search_pool(dual, TWO, V, yV, pool, X)
        c_r, _, s_r = search_pool(ref, TWO, V, yV, pool, X)
        use_dual = roc_auc_score(yV, c_d[V]) >= roc_auc_score(yV, c_r[V])
        out["TACT (full)"] = c_d if use_dual else c_r
        out["Dual anchor, single-view retraining"] = search_pool(dual, ONE, V, yV, pool, X)[0]
        out["C1: DANN-seeded self-training"] = search_pool(dann, ONE, V, yV, pool, X)[0]
        out["C2: DANN-seeded two-view retraining"] = search_pool(dann, TWO, V, yV, pool, X)[0]
        nt1 = protocol.pick(nts, Sts, V, yV)[0]
        out["NT1 + DANN, two-view retraining"] = search_pool(np.mean([zp(nt1, pool), zp(dann, pool)], 0), TWO, V, yV,
                                                             pool, X)[0]
        out["NT2 + DANN, two-view retraining"] = search_pool(np.mean([zp(nt2, pool), zp(dann, pool)], 0), TWO, V, yV,
                                                             pool, X)[0]
        if dset == "main":
            r, c = reference(V, yV, X=X)
            out["Logistic regression on the n labels"] = r
            s, Xp = r.copy(), X["Phikon-v2"]
            for k in range(3):
                q = pool[np.argsort(s[:NA][pool])]
                m = int(len(pool) * (0.1 + 0.1 * k))
                idx, lab = np.r_[q[:m], q[-m:], V], np.r_[np.zeros(m), np.ones(m), yV]
                s = LogisticRegression(C=c, max_iter=3000).fit(Xp[idx], lab).decision_function(Xp)
            out["SSL-ST: self-training on labels + pool"] = s
            seed = np.mean([zp(dual, pool), zp(r, pool)], 0)
            out["TACT+L: labels added to the students"] = retrain(seed, TWO, 0.1, 0.1, 2, pool, X, labelled=(V, yV))[1][0]
        for m, s in out.items():
            rows.append(dict(budget=n, draw=d, dann_set=dset, method=m, val_auroc=roc_auc_score(yV, s[V]),
                             eval_auroc=roc_auc_score(YE, s[NA:NA + NE]), fresh_auroc=roc_auc_score(YF, s[NA + NE:]),
                             fresh128_auroc=roc_auc_score(YF[K128], s[NA + NE:][K128]),
                             tact_seed="dual" if use_dual else "refined text", dann_epochs=str([e + 1 for e in ep])))
        pd.DataFrame(rows).to_csv(f, index=False)
        print(n, dset, d, round(time.time() - t0), {k[:12]: round(roc_auc_score(YF[K128], v[NA + NE:][K128]), 3)
                                                    for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
