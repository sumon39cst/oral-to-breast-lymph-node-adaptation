"""Fourth revision, comment 1: check every reported "value [lo, hi]" / "value (lo to hi)" / "value (lo–hi)" triple in
the manuscript and supplement against one final statistical export.

Exports (all from the same slide-cluster resamples, B = 2000, seed 2026): revision-1 results_all_methods.csv and
paired_tests.csv (evaluation pool, complete fresh split) and revision-3 fresh_overlap_excluded_*.csv (complete fresh
split re-analysed, and fresh split without slide 049). A triple is OK if some exported triple equals it after
rounding to three decimals; otherwise the nearest exported triple is reported.
"""
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R1 = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1\results\tables")
R3 = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_3\results")
R4 = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_4")


def exported():
    T = []
    for f in (R1 / "results_all_methods.csv", R3 / "fresh_overlap_excluded_all_methods.csv"):
        t = pd.read_csv(f)
        for c in [c for c in t.columns if f"{c}_lo" in t.columns]:
            for _, r in t.iterrows():
                T.append((r[c], r[f"{c}_lo"], r[f"{c}_hi"], f"{f.name}:{r.set}:{r.method}:{c}"))
    for f in (R1 / "paired_tests.csv", R3 / "fresh_overlap_excluded_paired_tests.csv"):
        t = pd.read_csv(f)
        for _, r in t.iterrows():
            tag = f"{f.name}:{r.set}:{r.method_a} - {r.method_b}"
            T.append((r.auroc_difference, r.ci_lo, r.ci_hi, tag))
            T.append((-r.auroc_difference, -r.ci_hi, -r.ci_lo, tag + " (reversed)"))
    return T


NUM = r"(−?-?\d\.\d{3})"
PATS = [re.compile(NUM + r"\s*\[" + NUM + r"\s*(?:,|–| to )\s*" + NUM + r"\]"),
        re.compile(NUM + r"\s*\(" + NUM + r"\s*(?:,|–| to )\s*" + NUM + r"[;)]"),
        re.compile(NUM + r"\s*\((?:95% CI\s*)?" + NUM + r"\s*(?:–| to )\s*" + NUM + r"[;)]")]


def f(x):
    return float(x.replace("−", "-"))


def main():
    T = exported()
    R = np.array([[round(a, 3), round(b, 3), round(c, 3)] for a, b, c, _ in T])
    raw = np.array([[a, b, c] for a, b, c, _ in T])
    bad = 0
    for path in sys.argv[1:] or [R4 / "TACT_manuscript_revised4.md", R4 / "TACT_supplementary_revised4.md"]:
        text = Path(path).read_text(encoding="utf-8")
        seen = set()
        for pat in PATS:
            for m in pat.finditer(text):
                v = tuple(f(g) for g in m.groups())
                if v in seen:
                    continue
                seen.add(v)
                if (np.abs(R - np.array(v)) < 5e-7).all(1).any():
                    continue
                k = int(np.abs(raw - np.array(v)).max(1).argmin())
                gap = float(np.abs(raw[k] - np.array(v)).max())
                line = text[:m.start()].count("\n") + 1
                if gap < 0.0016:
                    bad += 1
                    print(f"{Path(path).name}:{line}: {m.group(0)!r} -> export {tuple(np.round(raw[k], 4))} ({T[k][3]})")
    print("rounding mismatches:", bad)


if __name__ == "__main__":
    main()
