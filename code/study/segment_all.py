"""Nuclear segmentation of all source tiles and target patches with StarDist (2D_versatile_he).

Run with the StarDist environment:  .venv_sd\\Scripts\\python.exe code\\segment_all.py <step>

steps
  calibrate   choose, for each oral image group, the rescaling that brings it to the pixel size of
              PatchCamelyon (~0.97 um/px), using small (lymphocyte-sized) nuclei as an internal ruler:
              the 15th percentile of nuclear diameter is matched to that of the unlabelled target pool.
  tiles       cut 96 x 96 tissue tiles from the rescaled oral images (up to 3 per image)
  segment     segment every oral tile and every PatchCamelyon patch; write per-nucleus features

No target label is read anywhere in this script.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

FIRST = Path(r"E:\JOURNAL WORK MDPI\cancer_Cross-Domain")
CACHE = FIRST / "dataset" / "cache"
WORK = Path(r"E:\JOURNAL WORK MDPI\second paper\data")
WORK.mkdir(parents=True, exist_ok=True)
UP = 4                           # StarDist is run on 4x upsampled patches (model trained at 40x)
TILE = 96
SEED = 2026
FEATS = ["area", "perimeter", "eq_diameter", "major_axis", "minor_axis", "eccentricity", "solidity",
         "extent", "circularity", "h_mean", "h_std", "e_mean", "r_mean", "g_mean", "b_mean", "x", "y"]

_model = None


def model():
    global _model
    if _model is None:
        import os
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        n = int(os.environ.get("TF_THREADS", "0"))
        if n:
            tf.config.threading.set_intra_op_parallelism_threads(n)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        from stardist.models import StarDist2D
        _model = StarDist2D.from_pretrained("2D_versatile_he")
    return _model


def segment(rgb):
    """Instance labels at the input resolution (StarDist on the 4x upsampled image)."""
    from csbdeep.utils import normalize
    big = cv2.resize(rgb, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    lab, _ = model().predict_instances(normalize(big, 1, 99.8, axis=(0, 1)), verbose=False)
    return lab.astype(np.int32)                     # kept at 4x for accurate shape measurement


def features(rgb, lab):
    """Per-nucleus features; geometry in pixels of the 1x patch (~1 um), centroid in 1x pixels."""
    from skimage.color import rgb2hed
    from skimage.measure import regionprops
    big = cv2.resize(rgb, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    hed = rgb2hed(big)
    rows = []
    for r in regionprops(lab):
        a = r.area / UP ** 2
        if a < 6 or a > 900:
            continue
        m = r.image
        sl = r.slice
        per = max(r.perimeter / UP, 1.0)
        px = big[sl][m].astype(np.float32)
        rows.append([a, per, r.equivalent_diameter / UP, r.major_axis_length / UP, r.minor_axis_length / UP,
                     r.eccentricity, r.solidity, r.extent, 4 * np.pi * a / per ** 2,
                     hed[..., 0][sl][m].mean(), hed[..., 0][sl][m].std(), hed[..., 1][sl][m].mean(),
                     px[:, 0].mean(), px[:, 1].mean(), px[:, 2].mean(),
                     r.centroid[1] / UP, r.centroid[0] / UP])
    return np.asarray(rows, np.float32).reshape(-1, len(FEATS))


def tissue_fraction(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return float(((hsv[..., 1] > 20) & (hsv[..., 2] < 235)).mean())


# ----------------------------------------------------------------------------- source images
def group_of(row):
    if row.dataset == "ds1":
        if "100x" in row.entry:
            return "ds1_100x"
        if "400x" in row.entry:
            return "ds1_400x"
        return "ds1_patch"
    return row.dataset


def read_image(zf, entry):
    buf = np.frombuffer(zf.read(entry), np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def source_index():
    d = pd.read_csv(CACHE / "dev_index.csv")
    d = d[d.decoded].copy()
    d["group"] = [group_of(r) for r in d.itertuples()]
    return d


def sweep(rows, zips, scales):
    """Median and 15th-percentile nuclear diameter of a group of images at each rescaling."""
    res = {}
    for sc in scales:
        ds = []
        for r in rows.itertuples():
            im = read_image(zips[r.dataset], r.entry)
            im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            h, w = im.shape[:2]
            c = im[max(0, h // 2 - 96):h // 2 + 96, max(0, w // 2 - 96):w // 2 + 96]
            if min(c.shape[:2]) < 48:
                continue
            f = features(c, segment(c))
            if len(f):
                ds.append(f[:, 2])
        if ds:
            v = np.concatenate(ds)
            res[sc] = (float(np.percentile(v, 15)), float(np.median(v)), int(len(v)))
    return res


def calibrate():
    """Scale of each oral image group relative to PatchCamelyon (~0.97 um/px).

    1. Anchor group (DS1 at 100x): small, lymphocyte-sized nuclei are the ruler; its rescaling is the
       one whose 15th-percentile nuclear diameter matches that of the unlabelled target pool.
    2. Other groups show the same oral tissues, so each is rescaled until its median nuclear diameter
       matches the anchor group's median at the anchor scale.
    """
    rng = np.random.default_rng(SEED)
    xt = np.load(CACHE / "pcam_adapt_x.npy", mmap_mode="r")
    ref = np.concatenate([features(np.asarray(xt[i]), segment(np.asarray(xt[i])))[:, 2]
                          for i in rng.choice(len(xt), 150, replace=False)])
    d_ref = float(np.percentile(ref, 15))
    print(f"target: {len(ref)} nuclei, 15th percentile diameter {d_ref:.2f} px", flush=True)
    idx = source_index()
    zips = {k: zipfile.ZipFile(FIRST / "dataset" / v) for k, v in
            (("ds1", "dataset1_oral_cancer_OSCC.zip"), ("ds2", "dataset2_multicancer.zip"),
             ("ds3", "dataset3_OralNew.zip"))}
    scales = [1.0, 0.85, 0.75, 0.67, 0.6, 0.53, 0.47, 0.42, 0.37, 0.33, 0.29, 0.25, 0.22, 0.19, 0.17,
              0.15, 0.13, 0.11]
    out = {"target_p15_diameter": d_ref, "groups": {}}
    anchor = idx[idx.group == "ds1_100x"].sample(30, random_state=SEED)
    res = sweep(anchor, zips, [s for s in scales if s >= 0.3])
    s_anchor = min(res, key=lambda s: abs(res[s][0] - d_ref))
    med_anchor = res[s_anchor][1]
    out["groups"]["ds1_100x"] = {"scale": s_anchor, "rule": "p15 diameter = target", "sweep": res}
    print("ds1_100x", s_anchor, "median diameter", round(med_anchor, 2), flush=True)
    for g, sub in idx.groupby("group"):
        if g == "ds1_100x":
            continue
        res = sweep(sub.sample(min(30, len(sub)), random_state=SEED), zips, scales)
        best = min(res, key=lambda s: abs(res[s][1] - med_anchor))
        out["groups"][g] = {"scale": best, "rule": "median diameter = anchor", "sweep": res}
        print(g, "scale", best, {k: round(v[1], 2) for k, v in res.items()}, flush=True)
    (WORK / "scale_calibration.json").write_text(json.dumps(out, indent=1, default=str))


def make_tiles():
    cal = json.loads((WORK / "scale_calibration.json").read_text())["final"]
    idx = source_index()
    zips = {k: zipfile.ZipFile(FIRST / "dataset" / v) for k, v in
            (("ds1", "dataset1_oral_cancer_OSCC.zip"), ("ds2", "dataset2_multicancer.zip"),
             ("ds3", "dataset3_OralNew.zip"))}
    rng = np.random.default_rng(SEED)
    tiles, meta = [], []
    for k, r in enumerate(idx.itertuples()):
        im = read_image(zips[r.dataset], r.entry)
        s = cal[r.group]["scale"]
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        cand = [(y, x) for y in range(0, h - TILE + 1, TILE) for x in range(0, w - TILE + 1, TILE)]
        if not cand:                                     # small images: pad to one tile
            pad = np.full((max(h, TILE), max(w, TILE), 3), 240, np.uint8)
            pad[:h, :w] = im
            im, cand = pad, [(0, 0)]
        rng.shuffle(cand)
        n = 0
        for y, x in cand:
            t = im[y:y + TILE, x:x + TILE]
            if tissue_fraction(t) < 0.5:
                continue
            tiles.append(t)
            meta.append((r.idx, r.dataset, r.group, r.label, r.native_split, y, x))
            n += 1
            if n == 3:
                break
        if k % 2000 == 0:
            print(k, len(tiles), flush=True)
    np.save(WORK / "src_tiles.npy", np.stack(tiles))
    pd.DataFrame(meta, columns=["image_idx", "dataset", "group", "label", "split", "y", "x"]).to_csv(
        WORK / "src_tiles.csv", index_label="tile")
    print("tiles", len(tiles))


def segment_array(name, x, part, nparts):
    """Segment x[i] for i in this part; save ragged features as (concat, offsets)."""
    ids = np.array_split(np.arange(len(x)), nparts)[part]
    feats, offs = [], [0]
    for j, i in enumerate(ids):
        im = np.asarray(x[i])
        f = features(im, segment(im))
        feats.append(f)
        offs.append(offs[-1] + len(f))
        if j % 1000 == 0:
            print(name, part, j, len(ids), flush=True)
    np.savez_compressed(WORK / f"nuclei_{name}_part{part}.npz", feats=np.concatenate(feats),
                        offsets=np.asarray(offs), ids=ids)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "calibrate":
        calibrate()
    elif step == "tiles":
        make_tiles()
    elif step == "segment":
        name, part, nparts = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        src = {"src": WORK / "src_tiles.npy", "adapt": CACHE / "pcam_adapt_x.npy",
               "test": CACHE / "pcam_test_x.npy"}[name]
        segment_array(name, np.load(src, mmap_mode="r"), part, nparts)
