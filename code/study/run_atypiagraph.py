"""Train and apply AtypiaGraph and its ablations; write per-patch predictions for the evaluation pool.

Outputs (results/predictions):
  atypiagraph_full.npy           fused score -> probability (main method, 3-seed graph ensemble)
  ablation_graph_nodebias.npy    graph branch, no adversaries
  ablation_graph_debias.npy      graph branch with context debiasing
  ablation_atypia_only.npy       label-free atypia branch alone
  ablation_fusion_nodebias.npy   fusion with the non-debiased graph branch
  baseline_Nuclear_morphometry_LR.npy   patch-level nuclear statistics + logistic regression
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import cfg
from atypia_graph import (C, atypia_model, atypia_scores, build_graphs, fuse, load_nuclei, node_features,
                          predict, train_graph)

SEEDS = (2026, 2027, 2028)


def morphometry(raw, n):
    """Patch-level nuclear statistics: count and mean / sd / 90th percentile of 8 measurements."""
    f, s, e, _ = raw
    cols = [0, 3, 4, 5, 6, 8, 9, 10]
    out = np.zeros((n, 1 + 3 * len(cols)), np.float32)
    for i in range(n):
        g = f[s[i]:e[i]]
        out[i, 0] = len(g)
        if len(g):
            z = node_features(g)[:, cols]
            out[i, 1:] = np.r_[z.mean(0), z.std(0), np.percentile(z, 90, axis=0)]
    return out


def main():
    log = open(cfg.LOG / "atypiagraph_train.log", "a")
    t0 = time.time()
    tiles = pd.read_csv(cfg.WORK / "src_tiles.csv")
    raw = {k: load_nuclei(k) for k in ("src", "adapt", "test")}
    G = {k: build_graphs(k) for k in ("src", "adapt", "test")}
    for k in G:
        assert len(G[k]["ids"]) == {"src": len(tiles), "adapt": 20000, "test": 20000}[k], k
        print(k, "patches", len(G[k]["ids"]), "median nuclei", np.median(G[k]["count"]), file=log, flush=True)

    # ---------------------------------------------------------------- graph branch (3 seeds each)
    scores = {}
    summary = {}
    for debias in (False, True):
        g_ad, g_te, vals = [], [], []
        for seed in SEEDS:
            net, val_auc, (mu, sd) = train_graph(G["src"], G["adapt"], seed, debias=debias, log=log)
            norm = lambda D: dict(D, X=np.where(D["M"][..., None], (D["X"] - mu) / sd, 0).astype(np.float32))
            g_ad.append(predict(net, norm(G["adapt"])))
            g_te.append(predict(net, norm(G["test"])))
            vals.append(val_auc)
            torch.save(net.state_dict(), cfg.WORK / f"graph_debias{int(debias)}_seed{seed}.pt")
        key = "debias" if debias else "nodebias"
        scores[key] = (np.mean(g_ad, 0), np.mean(g_te, 0))
        summary[f"graph_{key}_source_val_auroc"] = vals
        np.save(cfg.PRED / f"graph_{key}_seed_scores_test.npy", np.array(g_te))

    # ---------------------------------------------------------------- atypia branch (label-free)
    gmm, mu, sd = atypia_model(raw["adapt"])
    a_ad, a_te = atypia_scores(raw["adapt"], gmm, mu, sd), atypia_scores(raw["test"], gmm, mu, sd)
    np.save(cfg.PRED / "atypia_raw_test.npy", a_te)

    # ---------------------------------------------------------------- fusion and ablations
    def prob_only(s_ad, s_te):
        _, _, _, p = fuse(s_ad, np.full_like(s_ad, np.nan), s_te, np.full_like(s_te, np.nan))
        return p

    preds = {}
    _, _, _, preds["atypiagraph_full"] = fuse(scores["debias"][0], a_ad, scores["debias"][1], a_te)
    _, _, _, preds["ablation_fusion_nodebias"] = fuse(scores["nodebias"][0], a_ad, scores["nodebias"][1], a_te)
    preds["ablation_graph_debias"] = prob_only(*scores["debias"])
    preds["ablation_graph_nodebias"] = prob_only(*scores["nodebias"])
    preds["ablation_atypia_only"] = prob_only(a_ad, a_te)

    # ---------------------------------------------------------------- nuclear morphometry + LR comparator
    y = tiles.label.to_numpy()
    tr, va = (tiles.split == "train").to_numpy(), (tiles.split == "val").to_numpy()
    Fs = morphometry(raw["src"], len(tiles))
    Fa, Ft = morphometry(raw["adapt"], 20000), morphometry(raw["test"], 20000)
    s = StandardScaler().fit(Fs[tr])
    best = None
    for c in (1e-3, 1e-2, 1e-1, 1.0):
        m = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(s.transform(Fs[tr]), y[tr])
        a = roc_auc_score(y[va], m.predict_proba(s.transform(Fs[va]))[:, 1])
        if best is None or a > best[0]:
            best = (a, m)
    st = StandardScaler().fit(Fa)                                        # target statistics, no labels
    preds["baseline_Nuclear_morphometry_LR"] = best[1].predict_proba(st.transform(Ft))[:, 1]
    summary["morphometry_source_val_auroc"] = best[0]

    for k, p in preds.items():
        np.save(cfg.PRED / f"{k}.npy", p)
    summary["minutes"] = (time.time() - t0) / 60
    (cfg.TAB / "atypiagraph_training_summary.json").write_text(json.dumps(summary, indent=1))
    print("done", summary, file=log, flush=True)


if __name__ == "__main__":
    main()
