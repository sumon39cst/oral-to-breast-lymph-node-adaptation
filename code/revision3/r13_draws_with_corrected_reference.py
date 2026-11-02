"""Third revision, comment 3: repeated-draw tables and Figure 7 with the corrected reference (scaler fitted inside
each cross-validation fold, r12). Only the reference rows change; every other row is that of revision 2."""
import importlib.util
from pathlib import Path

import pandas as pd

R2 = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_2")
R3 = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_3")
LR = "Control: logistic regression on the validation labels"

spec = importlib.util.spec_from_file_location("r9", R2 / "code" / "r9_merge_draws.py")
r9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r9)
r9.RES, r9.FIG = R3 / "results", R3 / "figures"

t = pd.read_csv(R2 / "results" / "repeated_draws_all.csv")
c = pd.read_csv(R3 / "results" / "reference_cv_corrected.csv").query("analysis == 'repeated draw'")
c = c.astype({"budget": int, "draw": int}).set_index(["budget", "draw"])
m = t.method == LR
key = list(zip(t.loc[m, "budget"], t.loc[m, "draw"]))
assert (c.loc[key, "eval_auroc_old"].to_numpy() - t.loc[m, "eval_auroc"].to_numpy()).__abs__().max() < 1e-12
t.loc[m, "eval_auroc"] = c.loc[key, "eval_auroc"].to_numpy()
t.loc[m, "setting"] = [f"C={x} by stratified 5-fold CV, scaler fitted within folds" for x in c.loc[key, "C_corrected"]]
t.to_csv(R3 / "results" / "repeated_draws_all.csv", index=False)
t.to_csv(R3 / "Table_S7_repeated_draws.csv", index=False)
s, con = r9.summarise(t)
r9.figure(t, s)
print("done")
