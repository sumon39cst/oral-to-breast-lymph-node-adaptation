"""AtypiaGraph: cell-graph atypia learning with context debiasing.

Training uses oral source labels and unlabelled lymph node patches (adaptation pool) only. Every
design choice and hyper-parameter is fixed in advance or selected on the oral validation fold; the
evaluation pool labels are read only by evaluate.py.

  graph branch   nuclei -> graph transformer (distance-biased attention, centre-weighted pooling)
                 trained on oral tiles; adversaries remove nuclear density and domain (GRL)
  atypia branch  Gaussian mixture of nuclear morphology fitted on unlabelled target nuclei;
                 a patch scores high when its central nuclei are improbable under that model
  fusion         equal-weight mean of the two scores (standardised on the unlabelled pool); the
                 decision threshold comes from a 2-component mixture on the unlabelled pool
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.mixture import GaussianMixture
from sklearn.metrics import roc_auc_score

import cfg

DEV = "cuda"
GEOM = ["area", "perimeter", "eq_diameter", "major_axis", "minor_axis", "eccentricity", "solidity",
        "extent", "circularity"]
RAW = ["area", "perimeter", "eq_diameter", "major_axis", "minor_axis", "eccentricity", "solidity",
       "extent", "circularity", "h_mean", "h_std", "e_mean", "r_mean", "g_mean", "b_mean", "x", "y"]
C = {k: i for i, k in enumerate(RAW)}
CENTRE_HALF = 32                     # central 64 x 64 window (contains the 32 x 32 labelled centre)
N_NODE_FEAT = 15


# ============================================================================= data
def load_nuclei(name):
    """Concatenated nucleus table and, per patch (sorted by patch id), its [start, end) rows."""
    feats, starts, ends, ids, base = [], [], [], [], 0
    for p in sorted(cfg.WORK.glob(f"nuclei_{name}_part*.npz")):
        z = np.load(p)
        o = z["offsets"]
        feats.append(z["feats"])
        starts.append(o[:-1] + base)
        ends.append(o[1:] + base)
        ids.append(z["ids"])
        base += len(z["feats"])
    ids = np.concatenate(ids)
    order = np.argsort(ids)
    return np.concatenate(feats), np.concatenate(starts)[order], np.concatenate(ends)[order], ids[order]


def node_features(f):
    """Raw nucleus table (n x 17) -> model features (n x 15); stain terms relative to the patch."""
    out = np.empty((len(f), N_NODE_FEAT), np.float32)
    out[:, 0] = np.log(f[:, C["area"]])
    out[:, 1] = np.log(f[:, C["perimeter"]])
    for j, k in enumerate(["eq_diameter", "major_axis", "minor_axis", "eccentricity", "solidity", "extent",
                           "circularity"]):
        out[:, 2 + j] = f[:, C[k]]
    if len(f):
        out[:, 9] = f[:, C["h_mean"]] - np.median(f[:, C["h_mean"]])
        out[:, 10] = f[:, C["h_std"]]
        out[:, 11] = f[:, C["e_mean"]] - np.median(f[:, C["e_mean"]])
    out[:, 12] = f[:, C["x"]] / 48 - 1
    out[:, 13] = f[:, C["y"]] / 48 - 1
    out[:, 14] = np.sqrt(out[:, 12] ** 2 + out[:, 13] ** 2)
    return out


def build_graphs(name, max_nodes=cfg.MAX_NODES):
    """Padded node tensors (N, max_nodes, 15), positions (N, max_nodes, 2), mask, nucleus counts."""
    f, s, e, ids = load_nuclei(name)
    n = len(ids)
    X = np.zeros((n, max_nodes, N_NODE_FEAT), np.float32)
    P = np.zeros((n, max_nodes, 2), np.float32)
    M = np.zeros((n, max_nodes), bool)
    cnt = np.zeros(n, np.int32)
    for i in range(n):
        g = f[s[i]:e[i]]
        cnt[i] = len(g)
        if not len(g):
            continue
        d = np.hypot(g[:, C["x"]] - 48, g[:, C["y"]] - 48)
        g = g[np.argsort(d)[:max_nodes]]                      # nearest to the centre first
        k = len(g)
        X[i, :k] = node_features(g)
        P[i, :k] = g[:, [C["x"], C["y"]]]
        M[i, :k] = True
    return dict(X=X, P=P, M=M, count=cnt, ids=ids)


# ============================================================================= model
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d))
        self.scale = nn.Parameter(torch.linspace(0.02, 0.2, heads))     # per-head distance decay

    def forward(self, x, d2, mask):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2)) / (d // self.h) ** 0.5
        a = a - self.scale.abs().view(1, -1, 1, 1) * d2.unsqueeze(1)       # nearby nuclei attend more
        a = a.masked_fill(~mask[:, None, None, :], -1e4)
        h = (a.softmax(-1) @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.out(h)
        return x + self.ff(self.n2(x))


class AtypiaGraphNet(nn.Module):
    def __init__(self, d=96, heads=4, layers=3, n_density=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_NODE_FEAT, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.pool = nn.Linear(d, 1)
        self.centre = nn.Parameter(torch.tensor(1.0))                   # centre prior of the pooling
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.adv_density = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, n_density))
        self.adv_domain = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))

    def embed(self, X, P, M):
        x = self.inp(X)
        d2 = ((P[:, :, None, :] - P[:, None, :, :]) ** 2).sum(-1) / 100.0  # squared distance (10 um units)
        for blk in self.blocks:
            x = blk(x, d2, M)
        r2 = X[..., 14] ** 2
        w = self.pool(x).squeeze(-1) - self.centre.abs() * r2
        w = w.masked_fill(~M, -1e4).softmax(-1)
        z = (w.unsqueeze(-1) * x).sum(1)
        return z, w

    def forward(self, X, P, M):
        z, w = self.embed(X, P, M)
        return self.head(z).squeeze(-1), z, w


# ============================================================================= training
def to_t(*a):
    return [torch.as_tensor(x, device=DEV) for x in a]


def predict(net, G, bs=512):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(G["X"]), bs):
            X, P, M = to_t(G["X"][i:i + bs], G["P"][i:i + bs], G["M"][i:i + bs])
            out.append(net(X, P, M)[0].float().cpu().numpy())
    return np.concatenate(out)


def train_graph(src, tgt, seed, debias=True, epochs=20, log=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tiles = pd.read_csv(cfg.WORK / "src_tiles.csv")
    y = tiles.label.to_numpy().astype(np.float32)
    tr = np.flatnonzero((tiles.split == "train").to_numpy() & (src["count"] > 0))
    va = np.flatnonzero((tiles.split == "val").to_numpy() & (src["count"] > 0))
    allc = np.r_[src["count"], tgt["count"]]
    edges = np.quantile(allc, [0.25, 0.5, 0.75])                     # density bins (label-free)
    dens_s, dens_t = np.digitize(src["count"], edges), np.digitize(tgt["count"], edges)
    mu = src["X"][tr][src["M"][tr]].mean(0)
    sd = src["X"][tr][src["M"][tr]].std(0) + 1e-6
    mu[12:], sd[12:] = 0, 1                                           # positions stay in [-1, 1]
    norm = lambda G: dict(G, X=np.where(G["M"][..., None], (G["X"] - mu) / sd, 0).astype(np.float32))
    S, T = norm(src), norm(tgt)
    net = AtypiaGraphNet().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    bs = 256
    steps = len(tr) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * steps)
    w_pos = (y[tr] == 0).sum() / (y[tr] == 1).sum()
    best, state = -1, None
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(tr)
        for k in range(steps):
            p = (ep * steps + k) / (epochs * steps)
            lam = 2 / (1 + np.exp(-10 * p)) - 1
            bi = perm[k * bs:(k + 1) * bs]
            ti = np.random.randint(0, len(T["X"]), bs)
            Xs, Ps, Ms, ys = to_t(S["X"][bi], S["P"][bi], S["M"][bi], y[bi])
            logit, zs, _ = net(Xs, Ps, Ms)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logit, ys, pos_weight=torch.tensor(w_pos, device=DEV))
            if debias:
                Xt, Pt, Mt = to_t(T["X"][ti], T["P"][ti], T["M"][ti])
                zt, _ = net.embed(Xt, Pt, Mt)
                z = GRL.apply(torch.cat([zs, zt]), lam)
                dens = torch.as_tensor(np.r_[dens_s[bi], dens_t[ti]], device=DEV)
                dom = torch.cat([torch.zeros(len(bi)), torch.ones(len(ti))]).to(DEV)
                loss = loss + nn.functional.cross_entropy(net.adv_density(z), dens) + \
                    nn.functional.binary_cross_entropy_with_logits(net.adv_domain(z).squeeze(-1), dom)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        sv = predict(net, dict(X=S["X"][va], P=S["P"][va], M=S["M"][va]))
        auc = roc_auc_score(y[va], sv)
        if log:
            print(f"seed {seed} debias {debias} epoch {ep} source-val AUROC {auc:.4f}", file=log, flush=True)
        if auc > best:
            best, state = auc, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net, best, (mu, sd)


# ============================================================================= atypia branch
ATYPIA_COLS = [0, 3, 4, 5, 6, 8, 10]           # log area, major, minor, eccentricity, solidity, circularity, h_std


def atypia_model(tgt_raw, n=300_000, seed=cfg.SEED):
    f, *_ = tgt_raw
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(f), min(n, len(f)), replace=False)
    Z = node_features(f[sel])[:, ATYPIA_COLS]
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    gmm = GaussianMixture(10, covariance_type="full", random_state=seed, reg_covar=1e-3).fit((Z - mu) / sd)
    return gmm, mu, sd


def atypia_scores(raw, gmm, mu, sd):
    f, s, e, _ = raw
    nll = -gmm.score_samples((node_features(f)[:, ATYPIA_COLS] - mu) / sd)
    out = np.full(len(s), np.nan)
    for i in range(len(s)):
        if e[i] <= s[i]:
            continue
        g, v = f[s[i]:e[i]], nll[s[i]:e[i]]
        c = (np.abs(g[:, C["x"]] - 48) < CENTRE_HALF) & (np.abs(g[:, C["y"]] - 48) < CENTRE_HALF)
        v = v[c] if c.sum() >= 3 else v
        k = max(1, int(np.ceil(0.25 * len(v))))
        out[i] = np.sort(v)[-k:].mean()                               # mean of the top quartile
    return out


# ============================================================================= fusion
def zfit(a):
    return np.nanmean(a), np.nanstd(a) + 1e-9


def fuse(g_ad, a_ad, g_te, a_te):
    (mg, sg), (ma, sa) = zfit(g_ad), zfit(a_ad)
    fa = lambda g, a: np.nanmean(np.c_[(g - mg) / sg, (a - ma) / sa], 1)
    f_ad, f_te = fa(g_ad, a_ad), fa(g_te, a_te)
    med = np.nanmedian(f_ad)
    f_ad, f_te = np.nan_to_num(f_ad, nan=med), np.nan_to_num(f_te, nan=med)
    mix = GaussianMixture(2, random_state=cfg.SEED).fit(f_ad[:, None])
    hi = int(np.argmax(mix.means_.ravel()))
    prob = lambda f: mix.predict_proba(f[:, None])[:, hi]
    return f_ad, f_te, prob(f_ad), prob(f_te)
