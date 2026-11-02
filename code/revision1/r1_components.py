"""Stage 1 of the revision: candidate scores for every method and every setting, on the adaptation
pool (A, 20,000), the evaluation pool (E, 20,000) and the fresh confirmation set (F, 32,768).

No target label is read here. Selection (stage 2, protocol.py) only looks at the adaptation-pool
scores of the labelled validation patches, so the same components serve the main analysis and the
repeated validation draws. DANN and SHOT-IM scores are stored after every epoch, so that the epoch can
be chosen on any validation draw; their selected epochs are logged in stage 2.

Output: results/components/<view>_<method>.npz, each with arrays of shape [..., NA + NE + NF].
"""
import itertools
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import rcfg
from rcfg import COMP, FRESH, SEEDS
from common import PLIP_DIR, load_view, target_val

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
DEV = "cuda"
CS = [1e-3, 1e-2, 1e-1, 1.0]
T = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def views():
    """oral train (X, y), and all target patches stacked as [A; E; F] for each view."""
    out = {}
    for view, fresh in (("phikon_v2", "fresh_phikon_v2.npy"), ("plip", "fresh_plip.npy")):
        (xo, yo), _, xa, xe = load_view(view)
        xf = np.load(FRESH / fresh).astype(np.float32)
        out[view] = (xo, yo, np.concatenate([xa, xe, xf]))
    return out


def lr(x, y, c, balanced=True):
    return LogisticRegression(C=c, max_iter=3000, class_weight="balanced" if balanced else None).fit(x, y)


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


def logits(feat, head, x):
    feat.eval()
    with torch.no_grad():
        return np.concatenate([head(feat(T(x[s:s + 8192]))).squeeze(1).cpu().numpy() for s in range(0, len(x), 8192)])


def dann(xo, yo, xpool, xall, seed, epochs=30):
    """Domain-adversarial MLP (Ganin and Lempitsky). Loss per step: class-weighted BCE on an oral batch
    of 256 + BCE of the domain discriminator on the same oral batch and 256 pool patches, with the
    gradient reversal coefficient rising from 0 to 1 as 2/(1+exp(-10 p)) - 1 over training progress p.
    Returns logits after every epoch, shape [epochs, N]."""
    torch.manual_seed(seed)
    feat, head = mlp(xo.shape[1]), nn.Linear(128, 1).to(DEV)
    disc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(DEV)
    opt = torch.optim.Adam([*feat.parameters(), *head.parameters(), *disc.parameters()], 1e-3, weight_decay=1e-4)
    Xs, Ys, Xp = T(xo), T(yo), T(xpool)
    pw = torch.tensor((yo == 0).sum() / max((yo == 1).sum(), 1), device=DEV)
    steps, out = len(Xs) // 256, []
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
        out.append(logits(feat, head, xall))
    return np.stack(out)


def shot_im(xo, yo, xpool, xall, seed, src_epochs=20, tgt_epochs=15, beta=0.3):
    """SHOT-IM: source MLP (20 epochs), then the head is frozen and the feature layers adapted on the
    pool by entropy minimisation plus beta x negative marginal entropy. Returns logits before adaptation
    (index 0) and after each adaptation epoch, shape [tgt_epochs + 1, N]."""
    torch.manual_seed(seed)
    feat, head = mlp(xo.shape[1]), nn.Linear(128, 1).to(DEV)
    opt = torch.optim.Adam([*feat.parameters(), *head.parameters()], 1e-3, weight_decay=1e-4)
    Xs, Ys, Xp = T(xo), T(yo), T(xpool)
    pw = torch.tensor((yo == 0).sum() / max((yo == 1).sum(), 1), device=DEV)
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
    out = [logits(feat, head, xall)]
    for _ in range(tgt_epochs):
        feat.train()
        p = torch.randperm(len(Xp))
        for k in range(len(Xp) // 256):
            pr = torch.sigmoid(head(feat(Xp[p[k * 256:(k + 1) * 256]])).squeeze(1)).clamp(1e-6, 1 - 1e-6)
            ent = -(pr * pr.log() + (1 - pr) * (1 - pr).log()).mean()
            m = pr.mean()
            opt.zero_grad()
            (ent + beta * (m * m.log() + (1 - m) * (1 - m).log())).backward()
            opt.step()
        out.append(logits(feat, head, xall))
    return np.stack(out)


def refine(xo, yo, w0, lam, iters=300):
    """Oral refinement of the text direction. Minimises
         (1/n) sum_i  w_i * BCE(y_i, a * x_i^T (u + delta) + b)  +  lam * ||delta||^2,
    with w_i = pw for positives and 1 for negatives, pw = n_negative / n_positive; u = w0/||w0||.
    Parameters: delta (initialised at 0), the scale a = exp(alpha) > 0 (alpha initialised at log 20,
    not penalised) and the bias b (initialised at 0); L-BFGS, strong Wolfe line search, at most 300
    iterations. The anchor score is x^T (u + delta); since a > 0 and b is a constant, dropping them
    leaves every ranking (and AUROC) unchanged. They only fit the oral logits during refinement."""
    X, Y = T(xo), T(yo)
    u = T(unit(w0))
    delta = torch.zeros_like(u, requires_grad=True)
    alpha = torch.tensor(float(np.log(20.0)), device=DEV, requires_grad=True)
    b = torch.zeros((), device=DEV, requires_grad=True)
    pw = torch.tensor((yo == 0).sum() / max((yo == 1).sum(), 1), device=DEV)
    opt = torch.optim.LBFGS([delta, alpha, b], lr=0.5, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = nn.functional.binary_cross_entropy_with_logits(alpha.exp() * (X @ (u + delta)) + b, Y,
                                                           pos_weight=pw) + lam * (delta ** 2).sum()
        l.backward()
        return l
    opt.step(closure)
    return (u + delta).detach().cpu().numpy(), float(alpha.exp()), float(b), float(delta.norm())


def main():
    V = views()
    NA, NE = 20000, 20000
    _, _, pool = target_val()
    info = {"NA": NA, "NE": NE, "NF": len(V["plip"][2]) - NA - NE}

    for view, (xo, yo, xall) in V.items():
        s = StandardScaler().fit(xo)
        st = StandardScaler().fit(xall[:NA][pool])          # target statistics, no labels
        zo, zall_s, zall_t = s.transform(xo), s.transform(xall), st.transform(xall)
        ms = {c: lr(zo, yo, c) for c in CS}
        np.savez(COMP / f"{view}_direct.npz", names=[f"C={c}" for c in CS],
                 s=np.stack([ms[c].decision_function(zall_s) for c in CS]))
        np.savez(COMP / f"{view}_targetstd.npz", names=[f"C={c}" for c in CS],
                 s=np.stack([ms[c].decision_function(zall_t) for c in CS]))
        names, sc = [], []
        for eps, c in itertools.product((0.1, 1.0, 10.0), CS):
            m = lr(coral(zo, zall_t[:NA][pool], eps), yo, c)
            names.append(f"eps={eps},C={c}")
            sc.append(m.decision_function(zall_t))
        np.savez(COMP / f"{view}_coral.npz", names=names, s=np.stack(sc))
        names, sc = [], []
        for c in CS:
            for frac in (0.1, 0.2, 0.3):
                pa = ms[c].decision_function(zall_t)
                for r in range(1, 4):
                    q = pool[np.argsort(pa[:NA][pool])]
                    k = int(len(pool) * frac)
                    m = LogisticRegression(C=c, max_iter=3000).fit(zall_t[np.r_[q[:k], q[-k:]]],
                                                                   np.r_[np.zeros(k), np.ones(k)])
                    pa = m.decision_function(zall_t)
                    names.append(f"C={c},frac={frac},rounds={r}")
                    sc.append(pa)
        np.savez(COMP / f"{view}_selftrain.npz", names=names, s=np.stack(sc))
        print(view, "linear comparators done", flush=True)
        xp = zall_t[:NA][pool]
        np.savez(COMP / f"{view}_dann.npz", s=np.stack([dann(zo, yo, xp, zall_t, sd) for sd in SEEDS]))
        print(view, "DANN done", flush=True)
        np.savez(COMP / f"{view}_shotim.npz", s=np.stack([shot_im(zo, yo, xp, zall_t, sd) for sd in SEEDS]))
        print(view, "SHOT-IM done", flush=True)

    # ------------------------------------------------------------- PLIP text: zero-shot and TACT anchors
    xo, yo, xall = V["plip"]
    tp = np.load(PLIP_DIR / "text_pairs.npy")                # [5, 2, 512] (negative, positive), unit norm
    w = tp[:, 1] - tp[:, 0]
    prompts = {f"pair {i}": w[i] for i in range(len(w))} | {"all five pairs": w.mean(0)}
    np.savez(COMP / "plip_zeroshot.npz", names=list(prompts), s=np.stack([xall @ v for v in prompts.values()]))

    names, sc, fits = [], [], []
    for center in (False, True):
        # "centring" = subtract the domain mean embedding (oral mean for oral images, unlabelled-pool mean
        # for lymph-node patches) and then re-normalise to unit length. The re-normalisation makes it a
        # non-linear, per-patch transformation, which is why it can change AUROC.
        if center:
            xo_, xall_ = unit(xo - xo.mean(0)), unit(xall - xall[:NA][pool].mean(0))
        else:
            xo_, xall_ = xo, xall
        for pn, w0 in prompts.items():
            names.append(f"text only|{pn}|center={center}")
            sc.append(xall_ @ w0)
            for lam in (0.01, 0.1, 1.0, 10.0):
                wr, a, b, dn = refine(xo_, yo, w0, lam)
                names.append(f"oral-refined|{pn}|center={center}|lam={lam}")
                sc.append(xall_ @ wr)
                fits.append(dict(prompt=pn, center=center, lam=lam, a=a, b=b, delta_norm=dn,
                                 cos_to_text=float(unit(w0) @ unit(wr))))
    np.savez(COMP / "plip_anchors.npz", names=names, s=np.stack(sc))
    info["refinement_fits"] = fits
    (COMP / "components_info.json").write_text(json.dumps(info, indent=1))
    print("anchors done; min a =", min(f["a"] for f in fits), flush=True)


if __name__ == "__main__":
    main()
