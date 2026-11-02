"""Target validation fold: 500 labelled lymph-node patches drawn from the adaptation pool.

Used only to choose settings (hyper-parameters, epochs, prompt set, fusion weight) and identically for
every method. The 20,000-patch evaluation pool, from 108 other slides, is not touched.
"""
import numpy as np
import pandas as pd

import cfg

a = pd.read_csv(cfg.FIRST / "dataset" / "cache" / "pcam_adapt_index.csv")
rng = np.random.default_rng(cfg.SEED)
val = np.sort(rng.choice(len(a), 500, replace=False))
np.save(cfg.WORK / "target_val_idx.npy", val)
v = a.iloc[val]
print("val patches", len(v), "positives", int(v.label.sum()), "slides", v.wsi.nunique())
