"""Paths and constants for the AtypiaGraph study.

Source data (oral collections) and target data (PatchCamelyon pools) are read from the cached
arrays and zip archives of the first study; everything produced here goes under SECOND.
"""
from pathlib import Path

FIRST = Path(r"E:\JOURNAL WORK MDPI\cancer_Cross-Domain")
DATA = FIRST / "dataset"
CACHE = DATA / "cache"
FEATURES = CACHE / "features"

SECOND = Path(r"E:\JOURNAL WORK MDPI\second paper")
CODE = SECOND / "code"
WORK = SECOND / "data"                 # derived data: tiles, nuclei, graphs
RES = SECOND / "results"
TAB = RES / "tables"
PRED = RES / "predictions"
LOG = RES / "logs"
FIG = SECOND / "figures"
for d in (WORK, TAB, PRED, LOG, FIG):
    d.mkdir(parents=True, exist_ok=True)

ZIPS = {"ds1": DATA / "dataset1_oral_cancer_OSCC.zip", "ds2": DATA / "dataset2_multicancer.zip",
        "ds3": DATA / "dataset3_OralNew.zip"}
DEV_INDEX = CACHE / "dev_index.csv"
PCAM = {"adapt": CACHE / "pcam_adapt", "test": CACHE / "pcam_test"}   # + _x.npy / _index.csv

SEED = 2026
TILE = 96                     # target patch size (PatchCamelyon, ~0.97 um/px)
MAX_NODES = 160               # nuclei kept per patch (largest first)
