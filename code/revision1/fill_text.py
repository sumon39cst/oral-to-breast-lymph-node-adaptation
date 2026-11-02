"""Inserts the repeated-draw, centring and audit results into the revised manuscript and response letter."""
import re
from pathlib import Path

import pandas as pd

R = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1")
s = pd.read_csv(R / "results" / "tables" / "repeated_draws_summary.csv")
order = [("TACT (full)", "TACT (full)"), ("TACT: Phikon-v2 student alone", "Phikon-v2 student of TACT"),
         ("Control: DANN-seeded self-training (Phikon-v2)", "C1: DANN-seeded self-training"),
         ("Dual anchor (refined text + DANN), no iteration", "Dual anchor, no retraining"),
         ("DANN (Phikon-v2)", "DANN (Phikon-v2)"), ("PLIP zero-shot", "PLIP zero-shot"),
         ("Control: logistic regression on the validation labels", "*Logistic regression trained on the n labels*")]
b = sorted(s.budget.unique())
L = ["| Method | " + " | ".join(f"n = {x}" for x in b) + " |", "|:--|" + "--:|" * len(b)]
for k, n in order:
    r = s[s.method == k].set_index("budget")
    L.append(f"| {n} | " + " | ".join(
        f"{r.loc[x, 'mean']:.3f} ± {r.loc[x, 'std']:.3f} [{r.loc[x, 'min']:.3f}–{r.loc[x, 'max']:.3f}]" for x in b) + " |")
table = "\n".join(L)

budget_par = (
    "[Table 7](#tab7) and [Figure 6](#fig6) show what happens when the entire selection is repeated on 100 random "
    "draws. Three findings stand out. First, the main fold was favourable to DANN: across 20 draws of 500 labels DANN "
    "reached 0.860 ± 0.019 (range 0.836–0.897), and its main-fold value of 0.897 was the maximum. Its selected epochs, "
    "and with them its accuracy, vary from draw to draw. Second, TACT was more stable: 0.911 ± 0.007 (0.898–0.920) at "
    "n = 500 and 0.901 ± 0.018 at n = 100. Across draws it exceeded DANN-seeded self-training (C1) by 0.026 ± 0.021 at "
    "n = 500 (higher in 18 of 20 draws) and by 0.019 to 0.039 on average at the other budgets. The dual anchor without "
    "retraining was also more stable and more accurate than DANN alone (0.881 ± 0.007 vs 0.860 ± 0.019 at n = 500), "
    "which suggests that averaging the DANN score with the text anchor dampens the variability that comes from choosing "
    "DANN epochs on a small fold. The draws compared TACT only with the single-view control C1, so this advantage could "
    "come from the text anchor, the second view or both; on the main fold neither showed an effect. Third, logistic "
    "regression trained on the drawn labels was better than TACT in every draw from n = 50 upward (by 0.033 ± 0.019 at "
    "n = 50 and 0.054 ± 0.007 at n = 500). At n = 25 the two were similar (0.863 ± 0.065 vs 0.869 ± 0.039; TACT "
    "higher in 12 of 20 draws), with TACT less variable. The Phikon-v2 student alone exceeded the full TACT output in "
    "98 of 100 draws, by about 0.009. Within TACT, the AUROC on the drawn labels was a weak predictor of evaluation "
    "AUROC (correlation 0.04 at n = 25 and 0.52 at n = 500), so small validation folds rank settings poorly.")

centring = (
    "The centring check (Table S4) confirmed the explanation given in Section 3.4. For all six prompt choices the "
    "validation AUROC with mean subtraction alone equalled the raw AUROC to four decimals (for example 0.7861 for "
    "pair 2), and it changed only after re-normalisation (for example from 0.7553 to 0.7636 for the ensemble of the "
    "five pairs).")

audit = (
    "**Source duplicates.** Among the 19,101 oral training images there were 851 near-duplicate pairs involving 1,218 "
    "images; 255 pairs had identical hashes, 150 crossed collections, and 16 had conflicting labels (Table S5). Removing "
    "one image of every pair (644 images) and re-fitting the oral-dependent components lowered DANN from 0.897 to 0.864 "
    "on the evaluation pool and from 0.886 to 0.858 on the fresh split (selected epochs 15, 7 and 10), but lowered TACT "
    "only from 0.920 to 0.911 and from 0.922 to 0.920. DANN is sensitive to the composition of the oral training data; "
    "the retraining step absorbs much of that sensitivity.\n\n"
    "**Collection–class confounding.** The collection of an oral image was predictable from its Phikon-v2 features "
    "with 99.4% accuracy, and because DS3 is 87% malignant, the collection prior alone gave an AUROC of 0.718 on the "
    "oral validation folder. The oral classifier was nonetheless accurate within each collection (AUROC 0.911, 0.968 "
    "and 0.999 for DS1, DS2 and DS3), so it does not reduce to recognising the collection. On lymph node patches the "
    "collection classifier assigned 98.4% of the evaluation pool to DS2 and none to DS3, and the predicted probability "
    "of DS3 had an AUROC of 0.516 for metastasis. Collection identity therefore does not carry over to lymph nodes as a "
    "shortcut.\n\n"
    "**Errors.** At the validation threshold, TACT called 18.5% of negatives from normal slides positive and 20.9% of "
    "negatives from tumour slides without tumour in the patch (fresh split: 16.2% of negatives without tumour; its "
    "metadata do not distinguish normal from tumour slides). Negatives with tumour outside the labelled centre were "
    "called positive far more often: 71.9% of 64 such patches in the evaluation pool and 60.8% of 97 in the fresh "
    "split. These calls reflect PatchCamelyon's centre-based label as much as model error, but they make up only about "
    "2% of all false positives (Table S6). DANN and DANN-seeded self-training showed the same pattern. Random examples "
    "are shown in [Figure 8](#fig8).")

rep_m = {
    "«BUDGET_PARAGRAPH»": budget_par, "«BUDGET_TABLE»": table, "«CENTRING_PARAGRAPH»": centring, "«AUDIT_PARAGRAPH»": audit,
    "«DEDUP_DROP»": "DANN by 0.033 and 0.028 AUROC (evaluation pool and fresh split) but TACT by only 0.009 and 0.002",
    "«BUDGET_DISCUSSION»": "When the selection was repeated on random draws, training on the drawn labels was better "
                           "from 50 labels upward; only at 25 labels were TACT and direct training similar, with TACT "
                           "less variable."}
rep_r = {
    "«BUDGET_RESPONSE»": (
        "Logistic regression trained on the drawn labels was better than TACT in every draw from 50 labels upward (by "
        "0.033 ± 0.019 at n = 50 and 0.054 ± 0.007 at n = 500). At 25 labels the two were similar (0.863 ± 0.065 vs "
        "0.869 ± 0.039; TACT higher in 12 of 20 draws), and TACT was less variable. Annotation efficiency is therefore not "
        "demonstrated beyond the smallest budget, and the paper says so. The draws also showed that the main fold was "
        "the most favourable of all draws for DANN (0.897; mean over 20 draws of 500 labels 0.860 ± 0.019). Across "
        "draws, TACT was more stable than DANN-seeded self-training (0.911 ± 0.007 vs 0.884 ± 0.027 at n = 500; higher "
        "in 18 of 20 draws). We report this, and state that it could come from the text anchor, the second view or both."),
    "«CENTRING_RESPONSE»": ("For example, for the five-pair ensemble the validation AUROC was 0.7553 raw, 0.7553 after "
                            "mean subtraction, and 0.7636 after mean subtraction and re-normalisation."),
    "«AUDIT_RESPONSE»": (
        "There were 851 near-duplicate pairs among the 19,101 oral training images, 16 of them with conflicting "
        "labels. Removing one image per pair lowered DANN by 0.033 (evaluation) and 0.028 (fresh) but TACT only by 0.009 "
        "and 0.002. Collection is almost perfectly predictable from the features, and the collection prior alone gives "
        "AUROC 0.718 on oral data. However, the oral classifier is accurate within each collection (0.911–0.999), and "
        "collection membership does not predict lymph node metastasis (AUROC of P(DS3) 0.516; 98% of lymph node patches "
        "resemble DS2)."),
    "«ERROR_RESPONSE»": (
        "TACT called 71.9% (evaluation) and 60.8% (fresh) of negatives with tumour outside the labelled centre positive, "
        "against 16–21% of other negatives. These patches make up about 2% of false positives. Random examples of each "
        "error type are shown in Figure 8.")}

for fname, rep in (("TACT_manuscript_revised.md", rep_m), ("Response_to_Reviewer.md", rep_r)):
    p = R / fname
    t = p.read_text(encoding="utf-8")
    for k, v in rep.items():
        assert k in t, k
        t = t.replace(k, v)
    p.write_text(t, encoding="utf-8")
    print(fname, "remaining placeholders:", re.findall("«[A-Z_]+»", t))
