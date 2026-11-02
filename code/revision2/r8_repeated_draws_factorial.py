"""Second revision, comment 2: separate the text anchor from the second view in the repeated draws.

Re-runs the 100 repeated selections of revision 1 (same seeds, same draws, same frozen components) and adds
two controls so that the four DANN-seeded retraining variants form a 2 x 2 design:

                     one view (Phikon-v2)                 two views (Phikon-v2 + PLIP)
    no text          C1: DANN-seeded self-training        C2: DANN-seeded two-view retraining
    text (dual)      dual anchor, single-view retraining  TACT (full)

It also records, for comment 3, the class counts of every draw, how many drawn patches belong to the original
500-patch fold, the number of cross-validation folds of the reference, and the drawn indices themselves.
Nothing here reads evaluation-pool or fresh-split labels for selection.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1\code")
import rcfg  # noqa: E402
import protocol  # noqa: E402
from common import target_val  # noqa: E402
from evaluate import eval_labels  # noqa: E402

OUT = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_2\results")
OUT.mkdir(parents=True, exist_ok=True)
BUDGETS, DRAWS, NA, NE = (25, 50, 100, 200, 500), 20, 20000, 20000
KEEP = ("TACT (full)", "TACT: Phikon-v2 student alone", "Control: DANN-seeded self-training (Phikon-v2)",
        "DANN (Phikon-v2)", "Dual anchor (refined text + DANN), no iteration",
        "Control: logistic regression on the validation labels", "PLIP zero-shot")


def main():
    global BUDGETS, OUT
    if len(sys.argv) > 1:                         # one budget per process (runs in parallel); merged by r9
        BUDGETS = (int(sys.argv[1]),)
        OUT = OUT / f"budget_{sys.argv[1]}"
        OUT.mkdir(exist_ok=True)
    a = pd.read_csv(str(rcfg.cfg.PCAM["adapt"]) + "_index.csv")
    ya = a.label.to_numpy()
    ye, _ = eval_labels()
    v0, _, pool = target_val()
    rows, meta, idx = [], [], {}
    for n in BUDGETS:
        for d in range(DRAWS):
            rng = np.random.default_rng(10_000 + 100 * n + d)         # identical to revision 1 (r4)
            while True:
                V = np.sort(rng.choice(NA, n, replace=False))
                if 0 < ya[V].sum() < n:
                    break
            yV = ya[V]
            protocol._CACHE.clear()
            out, sel = protocol.select_all(V, yV, full=False)
            dann = out["DANN (Phikon-v2)"]
            dual = out["Dual anchor (refined text + DANN), no iteration"]
            c, _, s2, _ = protocol.search(dann, ["Phikon-v2", "PLIP"], V, yV)
            out["Control C2: DANN-seeded two-view retraining, no text"], sel["Control C2: DANN-seeded two-view retraining, no text"] = c, {"setting": s2}
            c, _, s3, _ = protocol.search(dual, ["Phikon-v2"], V, yV)
            out["Dual anchor, single-view retraining (Phikon-v2)"], sel["Dual anchor, single-view retraining (Phikon-v2)"] = c, {"setting": s3}
            for m, s in out.items():
                rows.append(dict(budget=n, draw=d, method=m, val_auroc=roc_auc_score(yV, s[V]),
                                 eval_auroc=roc_auc_score(ye, s[NA:NA + NE]), setting=sel.get(m, {}).get("setting", "")))
            meta.append(dict(budget=n, draw=d, seed=10_000 + 100 * n + d, n_pos=int(yV.sum()), n_neg=int(n - yV.sum()),
                             in_original_fold=int(np.isin(V, v0).sum()), in_unlabelled_pool=int(np.isin(V, pool).sum()),
                             reference_cv_folds=int(min(5, np.bincount(yV).min()))))
            idx[f"n{n}_d{d}"] = V.tolist()
            print(n, d, {k: round(r["eval_auroc"], 3) for r in rows[-len(out):] for k in [r["method"]]
                         if k in ("TACT (full)", "Control C2: DANN-seeded two-view retraining, no text",
                                  "Control: DANN-seeded self-training (Phikon-v2)")}, flush=True)
            pd.DataFrame(rows).to_csv(OUT / "repeated_draws_factorial.csv", index=False)
    pd.DataFrame(meta).to_csv(OUT / "repeated_draws_meta.csv", index=False)
    (OUT / "repeated_draws_indices.json").write_text(json.dumps(idx))
    t = pd.DataFrame(rows)
    t.groupby(["budget", "method"]).eval_auroc.agg(["mean", "std", "min", "max"]).reset_index().to_csv(
        OUT / "repeated_draws_factorial_summary.csv", index=False)

    # determinism check against revision 1
    old = pd.read_csv(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1\results\tables\repeated_draws.csv")
    m = t.merge(old, on=["budget", "draw", "method"], suffixes=("", "_r1"))
    print("max |difference| to revision 1 on shared methods:", float((m.eval_auroc - m.eval_auroc_r1).abs().max()),
          "rows compared:", len(m))


if __name__ == "__main__":
    main()
