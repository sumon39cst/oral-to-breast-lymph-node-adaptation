"""Fair-protocol evaluation: one pass over the lymph-node evaluation pool (only place its labels are read)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import cfg
from evaluate import eval_labels, paired_auroc_diff, report

R = "oral labels + 500-patch target validation (selection only)"
COMP = []
for m, key in (("Direct transfer", "Direct_transfer"), ("Target standardisation", "Target_standardisation"),
               ("CORAL", "CORAL"), ("Self-training", "Selftraining"), ("DANN", "DANN"), ("SHOT-IM", "SHOTIM")):
    for view, nice in (("phikon_v2", "Phikon-v2"), ("plip", "PLIP")):
        COMP.append((f"{m} ({nice})", f"v2_{key}_{view}.npy"))
COMP.append(("PLIP zero-shot", "v2_PLIP_zeroshot.npy"))
MAIN = ("TACT (proposed)", "tact_full.npy")
ABL = [("Text anchor only (PLIP prompts)", "tact_abl_text_anchor.npy"),
       ("+ oral refinement", "tact_abl_oral_refined_anchor.npy"),
       ("Dual anchor (+ domain-adversarial oral teacher)", "tact_abl_dual_anchor.npy"),
       ("Co-training from the oral-refined text anchor only", "tact_abl_cotrain_single_anchor.npy"),
       ("Co-training from the text anchor, no oral data", "tact_abl_no_oral_refinement.npy"),
       ("Dual anchor, single-view co-training (Phikon-v2)", "tact_abl_single_view.npy"),
       ("Phikon-v2 student alone", "tact_abl_student_phikon.npy"),
       ("PLIP student alone", "tact_abl_student_plip.npy"),
       ("TACT (full)", "tact_full.npy")]
REF = [("Reference: LR on the 500 validation labels (Phikon-v2)", "ref_fewshot500_phikon_v2.npy"),
       ("Reference: LR on the 500 validation labels (PLIP)", "ref_fewshot500_plip.npy")]
L = lambda f: np.load(cfg.PRED / f)


def main():
    y, slides = eval_labels()
    tab = pd.DataFrame([report(n, L(f), regime=R) for n, f in COMP + [MAIN]] +
                       [report(n, L(f), regime="500 target labels used for training") for n, f in REF])
    tab.to_csv(cfg.TAB / "v2_main_comparison.csv", index=False)
    pd.DataFrame([report(n, L(f), regime=R) for n, f in ABL]).to_csv(cfg.TAB / "v2_ablation.csv", index=False)
    pm, tests = L(MAIN[1]), []
    for n, f in COMP + REF:
        d, lo, hi, p = paired_auroc_diff(y, pm, L(f), slides)
        tests.append(dict(comparator=n, auroc_difference=d, ci_lo=lo, ci_hi=hi, p=p))
    t = pd.DataFrame(tests).sort_values("p").reset_index(drop=True)
    t["p_holm"] = np.maximum.accumulate([min(1.0, (len(t) - i) * p) for i, p in enumerate(t.p)])
    t.to_csv(cfg.TAB / "v2_paired_tests.csv", index=False)
    cols = ["method", "auroc", "auroc_lo", "auroc_hi", "auprc", "balanced_accuracy", "sensitivity", "specificity",
            "sens_at_spec90"]
    print(tab[cols].round(3).to_string(index=False))
    print(pd.read_csv(cfg.TAB / "v2_ablation.csv")[cols].round(3).to_string(index=False))
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
