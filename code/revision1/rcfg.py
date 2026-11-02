"""Paths for the first revision. Re-uses the study code in second paper/code (cfg, common, evaluate)
and writes everything new under paper/revised_1, so the original results stay untouched."""
import os
import sys
from pathlib import Path

ROOT = Path(r"E:\JOURNAL WORK MDPI\second paper")
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(1, str(Path(r"E:\JOURNAL WORK MDPI\cancer_Cross-Domain\code")))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import cfg  # noqa: E402,F401

REV = ROOT / "paper" / "revised_1"
DEBUG = os.environ.get("REV_DEBUG") == "1"         # pipeline test with a placeholder fresh set
RES = REV / ("debug_results" if DEBUG else "results")
COMP = RES / "components"          # candidate scores for every setting (adaptation / evaluation / fresh)
RPRED = RES / "predictions"        # selected scores per method
RTAB = RES / "tables"
RLOG = RES / "logs"
RFIG = RES / "figures" if DEBUG else REV / "figures"
FRESH = RES / "debug_fresh" if DEBUG else ROOT / "data" / "pcam_fresh"
for d in (COMP, RPRED, RTAB, RLOG, RFIG, FRESH):
    d.mkdir(parents=True, exist_ok=True)
SEEDS = (2026, 2027, 2028)
