"""Fix the rescaling of each oral image group and record the check measurements.

Rules (documented in the paper):
  ds1_100x   lymphocyte ruler: 15th-percentile nuclear diameter matched to the unlabelled target pool
  ds1_400x   same microscope as ds1_100x at 4x the magnification -> ds1_100x scale / 4
  ds3        400x fields on a 1296-px-wide camera frame -> ds1_400x scale x 1024/1296
  ds2, ds1_patch   lymphocyte ruler (monotonic sweeps)
"""
import json
import numpy as np
from segment_all import WORK, source_index, read_image, features, segment, SEED, FIRST
import zipfile, cv2

cal = json.loads((WORK / "scale_calibration.json").read_text())
s100 = cal["groups"]["ds1_100x"]["scale"]
scales = {"ds1_100x": s100, "ds1_400x": round(s100 / 4, 4), "ds3": round(s100 / 4 * 1024 / 1296, 4),
          "ds2": 0.5, "ds1_patch": 0.75}
idx = source_index()
zips = {k: zipfile.ZipFile(FIRST / "dataset" / v) for k, v in
        (("ds1", "dataset1_oral_cancer_OSCC.zip"), ("ds2", "dataset2_multicancer.zip"), ("ds3", "dataset3_OralNew.zip"))}
check = {}
for g, sc in scales.items():
    rows = idx[idx.group == g].sample(30, random_state=SEED)
    ds = []
    for r in rows.itertuples():
        im = cv2.resize(read_image(zips[r.dataset], r.entry), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        c = im[max(0, h // 2 - 96):h // 2 + 96, max(0, w // 2 - 96):w // 2 + 96]
        f = features(c, segment(c))
        if len(f):
            ds.append(f[:, 2])
    v = np.concatenate(ds)
    check[g] = dict(scale=sc, p15=float(np.percentile(v, 15)), median=float(np.median(v)), n=int(len(v)))
    print(g, check[g], flush=True)
cal["final"] = check
(WORK / "scale_calibration.json").write_text(json.dumps(cal, indent=1, default=str))
