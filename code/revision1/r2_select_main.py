"""Stage 2, main analysis: selection on the pre-specified 500-patch validation fold (seed 2026).
Writes raw scores and thresholds per method (no evaluation or fresh labels are read here)."""
import json

import numpy as np
import pandas as pd

import rcfg
from rcfg import RPRED, RTAB
from common import target_val
from protocol import fewshot, select_all, threshold


def main():
    V, yV, _ = target_val()
    out, sel = select_all(V, yV, full=True)
    out["Reference: LR on the 500 validation labels (Phikon-v2)"] = fewshot(V, yV, "Phikon-v2")
    out["Reference: LR on the 500 validation labels (PLIP)"] = fewshot(V, yV, "PLIP")
    rows, thr = [], {}
    for k, s in out.items():
        thr[k] = threshold(s, V, yV)
        info = sel.get(k, dict(setting="trained on the validation labels", val_auroc=np.nan))
        rows.append(dict(method=k, setting=info["setting"], val_auroc=info["val_auroc"]))
    np.savez(RPRED / "main_scores.npz", names=list(out), s=np.stack(list(out.values())))
    (RPRED / "main_thresholds.json").write_text(json.dumps(thr, indent=1))
    pd.DataFrame(rows).to_csv(RTAB / "selected_settings.csv", index=False)
    pd.DataFrame(sel["TACT (full)"]["selection_log"], columns=["setting", "val_auroc"]).to_csv(
        RTAB / "tact_cotraining_grid_validation.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
