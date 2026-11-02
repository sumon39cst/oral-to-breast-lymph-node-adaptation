"""Visual check of StarDist (2D_versatile_he) on lymph-node patches at two upsampling factors."""
import sys, time
import numpy as np, cv2
from csbdeep.utils import normalize
from stardist.models import StarDist2D
from skimage.segmentation import find_boundaries
x = np.load(r"E:\JOURNAL WORK MDPI\cancer_Cross-Domain\dataset\cache\pcam_adapt_x.npy", mmap_mode="r")
model = StarDist2D.from_pretrained("2D_versatile_he")
rng = np.random.default_rng(0); ids = rng.choice(len(x), 12, replace=False)
out = {}
for up in (2, 4):
    tiles, t0 = [], time.time()
    for i in ids:
        im = np.asarray(x[i])
        big = cv2.resize(im, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        lab, _ = model.predict_instances(normalize(big, 1, 99.8, axis=(0, 1)), verbose=False)
        lab = cv2.resize(lab.astype(np.int32).astype(np.float32), (96, 96), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        ov = im.copy(); ov[find_boundaries(lab)] = [0, 255, 0]
        tiles.append(np.concatenate([cv2.resize(im, (192, 192), interpolation=cv2.INTER_NEAREST),
                                     cv2.resize(ov, (192, 192), interpolation=cv2.INTER_NEAREST)], 1))
    print("upsample", up, "sec/patch %.3f" % ((time.time() - t0) / len(ids)))
    g = np.concatenate([np.concatenate(tiles[r * 3:(r + 1) * 3], 1) for r in range(4)], 0)
    cv2.imwrite(sys.argv[1] + f"\sd_up{up}.png", g[..., ::-1])
