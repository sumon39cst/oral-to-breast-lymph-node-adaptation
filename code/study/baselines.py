"""Comparator methods, all in the same setting as AtypiaGraph: labels from the oral source only,
unlabelled lymph node patches (adaptation pool) allowed, no target labels anywhere.

  1  Direct transfer          logistic regression on frozen foundation-model embeddings
  2  Target standardisation   feature statistics re-estimated on the unlabelled target (AdaBN-type)
  3  CORAL                    source features re-coloured with the target covariance
  4  Self-training            pseudo-labels on the unlabelled target, three rounds
  5  DANN                     domain-adversarial MLP on the frozen embeddings
  6  PLIP zero-shot           pathology vision-language model, text prompts only

Each embedding method is run with Phikon and Phikon-v2; hyper-parameters are chosen on the oral
validation fold. Predictions for the evaluation pool are written to results/predictions.
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import cfg
from evaluate import report

ENCODERS = {"phikon": "Phikon", "phikon_v2": "Phikon-v2"}
CS = [1e-3, 1e-2, 1e-1, 1.0]


def load(enc):
    dev = pd.read_csv(cfg.DEV_INDEX)
    f = np.load(cfg.FEATURES / enc / "dev.npy")
    ok = dev.decoded.to_numpy()
    tr = ok & (dev.native_split == "train").to_numpy()
    va = ok & (dev.native_split == "val").to_numpy()
    y = dev.label.to_numpy()
    return (f[tr], y[tr]), (f[va], y[va]), np.load(cfg.FEATURES / enc / "pcam_adapt.npy"), \
        np.load(cfg.FEATURES / enc / "pcam_test.npy")


def fit_lr(xtr, ytr, xva, yva):
    best = None
    for c in CS:
        m = LogisticRegression(C=c, max_iter=2000, class_weight="balanced").fit(xtr, ytr)
        a = roc_auc_score(yva, m.predict_proba(xva)[:, 1])
        if best is None or a > best[0]:
            best = (a, m)
    return best[1]


def coral(xs, xt, eps=1.0):
    cs = np.cov(xs, rowvar=False) + eps * np.eye(xs.shape[1])
    ct = np.cov(xt, rowvar=False) + eps * np.eye(xs.shape[1])

    def msqrt(c, inv=False):
        w, v = np.linalg.eigh(c)
        w = np.clip(w, 1e-8, None)
        return (v * (w ** (-0.5 if inv else 0.5))) @ v.T
    return xs @ msqrt(cs, True) @ msqrt(ct)


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def dann(xtr, ytr, xva, yva, xad, xte, epochs=30, seed=cfg.SEED):
    torch.manual_seed(seed)
    dev = "cuda"
    d = xtr.shape[1]
    feat = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.ReLU()).to(dev)
    head = nn.Linear(128, 1).to(dev)
    disc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
    opt = torch.optim.Adam([*feat.parameters(), *head.parameters(), *disc.parameters()], 1e-3, weight_decay=1e-4)
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    Xs, Ys, Xt = T(xtr), T(ytr), T(xad)
    pos_w = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), device=dev)
    bce = nn.BCEWithLogitsLoss()
    best, state = -1, None
    steps = len(Xs) // 256
    for ep in range(epochs):
        feat.train()
        perm_s, perm_t = torch.randperm(len(Xs)), torch.randint(0, len(Xt), (len(Xs),))
        for k in range(steps):
            p = (ep * steps + k) / (epochs * steps)
            lam = 2 / (1 + np.exp(-10 * p)) - 1
            bs, bt = perm_s[k * 256:(k + 1) * 256], perm_t[k * 256:(k + 1) * 256]
            zs, zt = feat(Xs[bs]), feat(Xt[bt])
            l_cls = nn.functional.binary_cross_entropy_with_logits(head(zs).squeeze(1), Ys[bs], pos_weight=pos_w)
            z = GRL.apply(torch.cat([zs, zt]), lam)
            dl = torch.cat([torch.zeros(len(bs)), torch.ones(len(bt))]).to(dev)
            l_dom = bce(disc(z).squeeze(1), dl)
            opt.zero_grad()
            (l_cls + l_dom).backward()
            opt.step()
        feat.eval()
        with torch.no_grad():
            a = roc_auc_score(yva, torch.sigmoid(head(feat(T(xva)))).squeeze(1).cpu().numpy())
        if a > best:
            best = a
            state = ({k: v.clone() for k, v in feat.state_dict().items()},
                     {k: v.clone() for k, v in head.state_dict().items()})
    feat.load_state_dict(state[0])
    head.load_state_dict(state[1])
    with torch.no_grad():
        return torch.sigmoid(head(feat(T(xte)))).squeeze(1).cpu().numpy()


def run_encoder(enc):
    (xtr, ytr), (xva, yva), xad, xte = load(enc)
    out = {}
    s = StandardScaler().fit(xtr)
    m = fit_lr(s.transform(xtr), ytr, s.transform(xva), yva)
    out["Direct transfer"] = m.predict_proba(s.transform(xte))[:, 1]
    st = StandardScaler().fit(xad)                          # target statistics, no labels
    out["Target standardisation"] = m.predict_proba(st.transform(xte))[:, 1]
    xs_c = coral(s.transform(xtr), st.transform(xad))
    mc = LogisticRegression(C=m.C, max_iter=2000, class_weight="balanced").fit(xs_c, ytr)
    out["CORAL"] = mc.predict_proba(st.transform(xte))[:, 1]
    # self-training on the unlabelled adaptation pool
    za, zte = st.transform(xad), st.transform(xte)
    pa = m.predict_proba(za)[:, 1]
    mst = m
    for _ in range(3):
        q = np.argsort(pa)
        k = len(pa) // 5
        sel = np.concatenate([q[:k], q[-k:]])
        lab = np.r_[np.zeros(k), np.ones(k)]
        mst = LogisticRegression(C=m.C, max_iter=2000).fit(za[sel], lab)
        pa = mst.predict_proba(za)[:, 1]
    out["Self-training"] = mst.predict_proba(zte)[:, 1]
    out["DANN"] = dann(s.transform(xtr), ytr, s.transform(xva), yva, st.transform(xad), st.transform(xte))
    return out


def main():
    rows = []
    for enc, nice in ENCODERS.items():
        for name, p in run_encoder(enc).items():
            np.save(cfg.PRED / f"baseline_{name.replace(' ', '_').replace('-', '')}_{enc}.npy", p)
            rows.append(report(f"{name} ({nice})", p))
            print(rows[-1]["method"], round(rows[-1]["auroc"], 3), flush=True)
    plip = np.load(cfg.FIRST / "result_prediction" / "revision" / "plip_zero_shot_prob_pcam.npy")
    np.save(cfg.PRED / "baseline_PLIP_zeroshot.npy", plip)
    rows.append(report("PLIP zero-shot", plip))
    print(rows[-1]["method"], round(rows[-1]["auroc"], 3))
    pd.DataFrame(rows).to_csv(cfg.TAB / "baselines.csv", index=False)


if __name__ == "__main__":
    main()
