"""Fresh confirmation set: the official PatchCamelyon test split (32,768 patches, slides not used anywhere
in the study). Decompresses the Zenodo files, writes fresh_x.npy / fresh_index.csv and Phikon-v2
features with the same backbone code and preprocessing as the other pools.

PLIP image embeddings are written by r0_fresh_plip.py (PLIP environment).
"""
import gzip
import shutil

import h5py
import numpy as np
import pandas as pd
import torch

import rcfg
from rcfg import FRESH


def main():
    xh5, yh5 = FRESH / "test_x.h5", FRESH / "test_y.h5"
    for gz, out in ((FRESH / "test_x.h5.gz", xh5), (FRESH / "test_y.h5.gz", yh5)):
        if True:                                          # always rebuild from the verified archive
            with gzip.open(gz, "rb") as s, open(out, "wb") as d:
                shutil.copyfileobj(s, d, 16 * 1024 * 1024)
    with h5py.File(xh5, "r") as f:
        x = f["x"][:]
    with h5py.File(yh5, "r") as f:
        y = f["y"][:].reshape(-1).astype(int)
    meta = pd.read_csv(FRESH / "test_meta.csv")
    assert len(meta) == len(y) == len(x)
    idx = pd.DataFrame(dict(label=y, wsi=meta.wsi.astype(str), tumor_patch=meta.tumor_patch,
                            center_tumor_patch=meta.center_tumor_patch))
    np.save(FRESH / "fresh_x.npy", x)
    idx.to_csv(FRESH / "fresh_index.csv", index=False)

    train_meta = pd.read_csv(rcfg.cfg.FIRST / "dataset" / "pcam" / "camelyonpatch_level_2_split_train_meta.csv")
    overlap = set(idx.wsi) & set(train_meta.wsi.astype(str))
    print("fresh patches", len(idx), "positives", int(y.sum()), "slides", idx.wsi.nunique(),
          "slides shared with the training partition", len(overlap), flush=True)

    from models import load_backbone, preprocess
    bb = load_backbone("phikon_v2", "cuda").eval()
    out = np.empty((len(x), bb.embed_dim), np.float32)
    with torch.no_grad():
        for s in range(0, len(x), 64):
            b = preprocess(torch.from_numpy(np.ascontiguousarray(x[s:s + 64])), bb)
            with torch.autocast("cuda", dtype=torch.float16):
                out[s:s + 64] = bb(b).float().cpu().numpy()
    np.save(FRESH / "fresh_phikon_v2.npy", out)
    print("phikon_v2 features", out.shape, flush=True)


if __name__ == "__main__":
    main()
