"""Comparators under the fair protocol (see common.py). Every setting is chosen on the target validation fold.

  Direct transfer          logistic regression on oral labels
  Target standardisation   feature statistics re-estimated on the unlabelled lymph-node pool
  CORAL                    source features re-coloured with the target covariance
  Self-training            pseudo-labels on the unlabelled pool (rounds and fraction selected)
  DANN                     domain-adversarial MLP, 3 seeds
  SHOT-IM                  source hypothesis transfer with information maximisation, 3 seeds
  PLIP zero-shot           text prompts only; prompt set selected

Each feature-based method is run on Phikon-v2 and on PLIP image embeddings.
Outputs: results/predictions/v2_<method>_<view>.npy (probability on the evaluation pool),
         results/tables/v2_baseline_selection.csv (chosen settings and validation AUROC).
"""
import itertools

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import cfg
from common import PLIP_DIR, finalise, load_view, target_val, val_auc

DEV = "cuda"
CS = [1e-3, 1e-2, 1e-1, 1.0]
SEEDS = (2026, 2027, 2028)
VIEWS = {"phikon_v2": "Phikon-v2", "plip": "PLIP"}


def lr(x, y, c):
    return LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(x, y)


def coral(xs, xt, eps):
    def msqrt(c, inv=False):
        w, v = np.linalg.eigh(c)
        return (v * (np.clip(w, 1e-8, None) ** (-0.5 if inv else 0.5))) @ v.T
    d = xs.shape[1]
    return xs @ msqrt(np.cov(xs, rowvar=False) + eps * np.eye(d), True) @ msqrt(np.cov(xt, rowvar=False) + eps * np.eye(d))


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def mlp(d):
    return nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.ReLU()).to(DEV)


T = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)


def scores(feat, head, *xs):
    feat.eval()
    with torch.no_grad():
        return [head(feat(T(x))).squeeze(1).cpu().numpy() for x in xs]


def dann(xtr, ytr, xpool, xa, xt, seed, epochs=30, lr_=1e-3):
    """Returns adaptation- and evaluation-pool logits at the epoch with the best target-validation AUROC."""
    torch.manual_seed(seed)
    feat, head = mlp(xtr.shape[1]), nn.Linear(128, 1).to(DEV)
    disc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(DEV)
    opt = torch.optim.Adam([*feat.parameters(), *head.parameters(), *disc.parameters()], lr_, weight_decay=1e-4)
    Xs, Ys, Xp = T(xtr), T(ytr), T(xpool)
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), device=DEV)
    steps = len(Xs) // 256
    best = (-1, None)
    for ep in range(epochs):
        feat.train()
        ps, pt = torch.randperm(len(Xs)), torch.randint(0, len(Xp), (len(Xs),))
        for k in range(steps):
            lam = 2 / (1 + np.exp(-10 * (ep * steps + k) / (epochs * steps))) - 1
            bs, bt = ps[k * 256:(k + 1) * 256], pt[k * 256:(k + 1) * 256]
            zs_, zt_ = feat(Xs[bs]), feat(Xp[bt])
            l = nn.functional.binary_cross_entropy_with_logits(head(zs_).squeeze(1), Ys[bs], pos_weight=pw)
            dl = torch.cat([torch.zeros(len(bs)), torch.ones(len(bt))]).to(DEV)
            l = l + nn.functional.binary_cross_entropy_with_logits(
                disc(GRL.apply(torch.cat([zs_, zt_]), lam)).squeeze(1), dl)
            opt.zero_grad()
            l.backward()
            opt.step()
        sa, st = scores(feat, head, xa, xt)
        a = val_auc(sa)
        if a > best[0]:
            best = (a, (sa, st))
    return best


def shot_im(xtr, ytr, xpool, xa, xt, seed, src_epochs=20, tgt_epochs=15, beta=0.3):
    """SHOT-IM on frozen features: train source MLP, freeze the head, adapt the feature layers on the
    unlabelled pool by entropy minimisation plus a diversity term."""
    torch.manual_seed(seed)
    feat, head = mlp(xtr.shape[1]), nn.Linear(128, 1).to(DEV)
    opt = torch.optim.Adam([*feat.parameters(), *head.parameters()], 1e-3, weight_decay=1e-4)
    Xs, Ys, Xp = T(xtr), T(ytr), T(xpool)
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), device=DEV)
    for _ in range(src_epochs):
        feat.train()
        p = torch.randperm(len(Xs))
        for k in range(len(Xs) // 256):
            b = p[k * 256:(k + 1) * 256]
            l = nn.functional.binary_cross_entropy_with_logits(head(feat(Xs[b])).squeeze(1), Ys[b], pos_weight=pw)
            opt.zero_grad()
            l.backward()
            opt.step()
    for q in head.parameters():
        q.requires_grad_(False)
    opt = torch.optim.Adam(feat.parameters(), 1e-4)
    sa, st = scores(feat, head, xa, xt)
    best = (val_auc(sa), (sa, st))
    for _ in range(tgt_epochs):
        feat.train()
        p = torch.randperm(len(Xp))
        for k in range(len(Xp) // 256):
            pr = torch.sigmoid(head(feat(Xp[p[k * 256:(k + 1) * 256]])).squeeze(1)).clamp(1e-6, 1 - 1e-6)
            ent = -(pr * pr.log() + (1 - pr) * (1 - pr).log()).mean()
            m = pr.mean()
            div = m * m.log() + (1 - m) * (1 - m).log()             # negative marginal entropy
            opt.zero_grad()
            (ent + beta * div).backward()
            opt.step()
        sa, st = scores(feat, head, xa, xt)
        a = val_auc(sa)
        if a > best[0]:
            best = (a, (sa, st))
    return best


def run_view(view):
    (xtr, ytr), (xva, yva), xa, xt = load_view(view)
    _, _, pool = target_val()
    s = StandardScaler().fit(xtr)
    st = StandardScaler().fit(xa[pool])                      # target statistics, no labels
    out, sel = {}, []

    def keep(name, cand):                                     # cand: list of (setting, score_adapt, score_test)
        best = max(cand, key=lambda c: val_auc(c[1]))
        out[name] = (best[1], best[2])
        sel.append(dict(method=name, view=VIEWS[view], setting=str(best[0]), val_auroc=val_auc(best[1])))
        print(f"{name:<24}{VIEWS[view]:<10} {best[0]}  val AUROC {val_auc(best[1]):.3f}", flush=True)

    ms = {c: lr(s.transform(xtr), ytr, c) for c in CS}
    keep("Direct transfer", [(f"C={c}", m.decision_function(s.transform(xa)), m.decision_function(s.transform(xt)))
                             for c, m in ms.items()])
    keep("Target standardisation", [(f"C={c}", m.decision_function(st.transform(xa)),
                                     m.decision_function(st.transform(xt))) for c, m in ms.items()])
    cand = []
    for eps, c in itertools.product((0.1, 1.0, 10.0), CS):
        m = lr(coral(s.transform(xtr), st.transform(xa[pool]), eps), ytr, c)
        cand.append((f"eps={eps},C={c}", m.decision_function(st.transform(xa)), m.decision_function(st.transform(xt))))
    keep("CORAL", cand)
    cand = []
    za, zt = st.transform(xa), st.transform(xt)
    for c in CS:
        for frac in (0.1, 0.2, 0.3):
            pa = ms[c].decision_function(za)
            for r in range(1, 4):
                q = pool[np.argsort(pa[pool])]
                k = int(len(pool) * frac)
                m = LogisticRegression(C=c, max_iter=3000).fit(za[np.r_[q[:k], q[-k:]]], np.r_[np.zeros(k), np.ones(k)])
                pa = m.decision_function(za)
                cand.append((f"C={c},frac={frac},rounds={r}", pa, m.decision_function(zt)))
    keep("Self-training", cand)
    for name, fn in (("DANN", dann), ("SHOT-IM", shot_im)):
        runs = [fn(s.transform(xtr), ytr, st.transform(xa[pool]), st.transform(xa), st.transform(xt), sd)
                for sd in SEEDS]
        sa = np.mean([r[1][0] for r in runs], 0)
        stt = np.mean([r[1][1] for r in runs], 0)
        keep(name, [("3-seed ensemble, epoch by validation", sa, stt)])
    return out, sel


def plip_zero_shot():
    tp = np.load(PLIP_DIR / "text_pairs.npy")                # [5, 2, 512]  (negative, positive)
    rev = cfg.FIRST / "result_prediction" / "revision"
    xa, xt = np.load(rev / "plip_pcam_adapt_embed.npy"), np.load(rev / "plip_pcam_test_embed.npy")
    w = tp[:, 1] - tp[:, 0]
    cand = [(f"prompt pair {i}", xa @ w[i], xt @ w[i]) for i in range(len(w))]
    cand.append(("all five pairs", xa @ w.mean(0), xt @ w.mean(0)))
    best = max(cand, key=lambda c: val_auc(c[1]))
    print(f"PLIP zero-shot {best[0]} val AUROC {val_auc(best[1]):.3f}", flush=True)
    return best


def main():
    rows = []
    for view in VIEWS:
        out, sel = run_view(view)
        rows += sel
        for name, (sa, stt) in out.items():
            key = name.replace(" ", "_").replace("-", "")
            np.save(cfg.PRED / f"v2_{key}_{view}.npy", finalise(sa, stt))
            np.save(cfg.PRED / f"v2_{key}_{view}_adapt_score.npy", sa)
    best = plip_zero_shot()
    np.save(cfg.PRED / "v2_PLIP_zeroshot.npy", finalise(best[1], best[2]))
    np.save(cfg.PRED / "v2_PLIP_zeroshot_adapt_score.npy", best[1])
    rows.append(dict(method="PLIP zero-shot", view="PLIP", setting=best[0], val_auroc=val_auc(best[1])))
    pd.DataFrame(rows).to_csv(cfg.TAB / "v2_baseline_selection.csv", index=False)


if __name__ == "__main__":
    main()
