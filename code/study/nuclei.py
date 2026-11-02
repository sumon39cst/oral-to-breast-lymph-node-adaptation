"""Nuclear segmentation and per-nucleus morphology for H&E patches at ~1 um/px.

Colour deconvolution (Ruifrok-Johnston, via skimage.rgb2hed) gives a haematoxylin optical-density
channel; nuclei are the connected regions above a threshold, split by a distance-transform
watershed. Parameters are fixed for a pixel size of about 1 um (PatchCamelyon level 2) and are not
tuned on any labelled target data.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

H_FLOOR = 0.045        # minimum haematoxylin OD counted as nuclear (stain-absent tiles stay empty)
MIN_AREA = 8           # px (~8 um^2): smaller blobs are noise
MAX_AREA = 600         # px: larger blobs are merged clusters or folds
PEAK_DIST = 3          # px: about the radius of a lymphocyte nucleus at 1 um/px

FEATURES = ["area", "perimeter", "eq_diameter", "major_axis", "minor_axis", "eccentricity", "solidity",
            "extent", "circularity", "h_mean", "h_std", "h_max", "e_mean", "x", "y"]
N_FEAT = len(FEATURES)


def h_channel(rgb):
    hed = rgb2hed(rgb)
    return hed[..., 0], hed[..., 1]


def otsu(values):
    hist, edges = np.histogram(values, bins=128)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * c) / np.maximum(w0, 1)
    m1 = (np.sum(hist * c) - np.cumsum(hist * c)) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def segment(rgb):
    """Label image of nuclei for one RGB uint8 patch (H x W x 3)."""
    h, _ = h_channel(rgb)
    h = ndi.gaussian_filter(h, 0.8)
    thr = max(otsu(h.ravel()), H_FLOOR)
    mask = ndi.binary_fill_holes(ndi.binary_opening(h > thr, iterations=1))
    if mask.sum() < MIN_AREA:
        return np.zeros(h.shape, np.int32)
    dist = ndi.distance_transform_edt(mask)
    lab0, _ = ndi.label(mask)
    peaks = peak_local_max(dist, min_distance=PEAK_DIST, labels=lab0, exclude_border=False)
    markers = np.zeros(h.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    lab = watershed(-dist, markers, mask=mask)
    return lab


def nucleus_table(rgb, lab=None):
    """Per-nucleus features (N x N_FEAT, float32) in pixel units of the input."""
    if lab is None:
        lab = segment(rgb)
    h, e = h_channel(rgb)
    rows = []
    for r in regionprops(lab, intensity_image=h):
        a = r.area
        if a < MIN_AREA or a > MAX_AREA:
            continue
        sl = r.slice
        m = r.image
        hv = h[sl][m]
        ev = e[sl][m]
        per = max(r.perimeter, 1.0)
        rows.append([a, per, r.equivalent_diameter_area, r.axis_major_length, r.axis_minor_length,
                     r.eccentricity, r.solidity, r.extent, 4 * np.pi * a / per ** 2,
                     hv.mean(), hv.std(), hv.max(), ev.mean(), r.centroid[1], r.centroid[0]])
    return np.asarray(rows, np.float32).reshape(-1, N_FEAT)
