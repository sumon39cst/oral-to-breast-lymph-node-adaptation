"""Third revision, comment 1: fresh confirmation without CAMELYON16 test slide 049 (a duplicate of training slide
tumour 036, whose unlabelled patches were in the adaptation pool).

Same frozen scores and thresholds, same statistics as revision 1 (r3_evaluate: slide-cluster bootstrap, B = 2000,
seed 2026, paired differences on shared resamples, Holm within the two predefined families). The complete split is
re-analysed as well, as a check that the numbers reproduce. The reference is the main-fold reference, whose C is the
same under the corrected cross-validation (r12).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1\code")
import rcfg  # noqa: E402
from rcfg import FRESH, RPRED  # noqa: E402
import r3_evaluate as r3  # noqa: E402

OUT = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_3\results")
NA, NE = 20000, 20000
FOCUS = ["TACT (full)", "DANN (Phikon-v2)", "Control: DANN-seeded self-training (Phikon-v2)",
         "Control: DANN-seeded two-view training, no text", "Reference: LR on the 500 validation labels (Phikon-v2)"]


def main():
    z = np.load(RPRED / "main_scores.npz")
    allS = dict(zip(z["names"], z["s"]))
    thr = json.loads((RPRED / "main_thresholds.json").read_text())
    names = [r3.MAIN] + r3.COMPARATORS + r3.REFS + r3.ABLATIONS + r3.CONTROLS
    fi = pd.read_csv(FRESH / "fresh_index.csv")
    y, slides = fi.label.to_numpy(), fi.wsi.to_numpy()
    keep_all = np.ones(len(y), bool)
    keep_ex = slides != "camelyon16_test_049"
    tabs, tests, sizes = [], [], {}
    for tag, keep in (("fresh split, complete", keep_all), ("fresh split, without test slide 049", keep_ex)):
        S = {n: allS[n][NA + NE:][keep] for n in names}
        yy, ss = y[keep], slides[keep]
        sizes[tag] = dict(patches=int(keep.sum()), slides=int(len(np.unique(ss))), positives=int(yy.sum()))
        t, aucs = r3.evaluate_set(tag, S, yy, ss, thr, names)
        tabs.append(t)
        tests.append(r3.paired(tag, S, yy, aucs, [(r3.MAIN, c) for c in r3.COMPARATORS], "TACT vs comparators"))
        tests.append(r3.paired(tag, S, yy, aucs, [(r3.MAIN, c) for c in r3.ABLATIONS + r3.CONTROLS],
                               "TACT vs ablations and controls"))
        tests.append(r3.paired(tag, S, yy, aucs, [(r3.REFS[0], r3.MAIN)], "reference (unadjusted)"))
        print(tag, sizes[tag], flush=True)
    tab, tst = pd.concat(tabs), pd.concat(tests)
    tst["p_bonferroni_4"] = np.nan
    conf = ((tst.method_a == r3.MAIN) & tst.method_b.isin(FOCUS[1:4])) | (tst.method_a == r3.REFS[0])
    tst.loc[conf, "p_bonferroni_4"] = np.minimum(1, 4 * tst.loc[conf, "p"])
    tab.to_csv(OUT / "fresh_overlap_excluded_all_methods.csv", index=False)
    tst.to_csv(OUT / "fresh_overlap_excluded_paired_tests.csv", index=False)
    (OUT / "fresh_overlap_excluded_sizes.json").write_text(json.dumps(sizes, indent=1))
    pd.set_option("display.width", 220)
    print(tab[tab.method.isin(FOCUS)][["set", "method", "auroc", "auroc_lo", "auroc_hi", "balanced_accuracy"]].round(4)
          .to_string(index=False))
    print(tst[conf][["set", "method_a", "method_b", "auroc_difference", "ci_lo", "ci_hi", "p", "p_holm",
                     "p_bonferroni_4"]].round(4).to_string(index=False))
    old = pd.read_csv(rcfg.RTAB / "paired_tests.csv")
    old = old[(old.set == "fresh test split") & (old.family != "descriptive")]
    m = tst[tst.set == "fresh split, complete"].merge(old, on=["method_a", "method_b", "family"], suffixes=("", "_r1"))
    print("complete split reproduces revision 1: max |diff| =",
          float(max((m.auroc_difference - m.auroc_difference_r1).abs().max(), (m.ci_lo - m.ci_lo_r1).abs().max(),
                    (m.p - m.p_r1).abs().max())), "over", len(m), "contrasts")


if __name__ == "__main__":
    main()
