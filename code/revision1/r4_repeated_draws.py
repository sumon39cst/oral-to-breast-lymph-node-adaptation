"""Selection stability and target-label budget (review comments 5, 9 and 10).

For budgets n in {25, 50, 100, 200, 500} and 20 independent random draws each, n labelled patches are drawn
from the 20,000-patch adaptation pool and the whole selection protocol is re-run on them (prompt,
refinement strength, centring, DANN epochs, co-training settings). The resulting models are scored on
the evaluation pool. The same n labels are also used to train a logistic regression directly.

To keep 100 re-selections tractable, the components (DANN and SHOT-IM runs, anchors) are those of the
main analysis, trained with the unlabelled pool that excludes the original fold; a drawn patch may
therefore have been seen without its label during adaptation, which does not leak labels.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import rcfg
import protocol
from rcfg import RTAB
from evaluate import eval_labels

BUDGETS = (50,) if rcfg.DEBUG else (25, 50, 100, 200, 500)
DRAWS = 1 if rcfg.DEBUG else 20
NA, NE = 20000, 20000


def main():
    a = pd.read_csv(str(rcfg.cfg.PCAM["adapt"]) + "_index.csv")
    ya = a.label.to_numpy()
    ye, _ = eval_labels()
    rows = []
    for n in BUDGETS:
        for d in range(DRAWS):
            rng = np.random.default_rng(10_000 + 100 * n + d)
            while True:
                V = np.sort(rng.choice(NA, n, replace=False))
                if 0 < ya[V].sum() < n:
                    break
            protocol._CACHE.clear()
            out, sel = protocol.select_all(V, ya[V], full=False)
            for m, s in out.items():
                info = sel.get(m, {})
                rows.append(dict(budget=n, draw=d, method=m, val_auroc=roc_auc_score(ya[V], s[V]),
                                 eval_auroc=roc_auc_score(ye, s[NA:NA + NE]), setting=info.get("setting", "")))
            print(n, d, {m: round(r["eval_auroc"], 3) for r in rows[-len(out):] for m in [r["method"]]
                         if m in ("TACT (full)", "DANN (Phikon-v2)", "Control: logistic regression on the validation labels")},
                  flush=True)
            pd.DataFrame(rows).to_csv(RTAB / "repeated_draws.csv", index=False)
    t = pd.DataFrame(rows)
    summ = t.groupby(["budget", "method"]).eval_auroc.agg(["mean", "std", "min", "max"]).reset_index()
    summ.to_csv(RTAB / "repeated_draws_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
