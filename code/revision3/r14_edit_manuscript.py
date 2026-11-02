"""Third revision: text edits of the manuscript and supplement (each old string must occur exactly once)."""
import json
from pathlib import Path

import pandas as pd

R3 = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_3")
MS, SUP = R3 / "TACT_manuscript_revised3.md", R3 / "TACT_supplementary_revised3.md"


def apply(path, pairs):
    s = path.read_text(encoding="utf-8")
    for old, new in pairs:
        n = s.count(old)
        assert n == 1, f"{path.name}: {n} matches for: {old[:90]}"
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8")


# ---------------------------------------------------------------- overlap-excluded table (new Table 5)
t = pd.read_csv(R3 / "results" / "fresh_overlap_excluded_all_methods.csv").set_index(["set", "method"])
p = pd.read_csv(R3 / "results" / "fresh_overlap_excluded_paired_tests.csv")
C, X = "fresh split, complete", "fresh split, without test slide 049"
names = [("TACT (full)", "TACT", None),
         ("DANN (Phikon-v2)", "DANN (Phikon-v2)", ("TACT (full)", "DANN (Phikon-v2)")),
         ("Control: DANN-seeded self-training (Phikon-v2)", "C1: DANN-seeded self-training",
          ("TACT (full)", "Control: DANN-seeded self-training (Phikon-v2)")),
         ("Control: DANN-seeded two-view training, no text", "C2: DANN-seeded two-view retraining, no text",
          ("TACT (full)", "Control: DANN-seeded two-view training, no text")),
         ("Reference: LR on the 500 validation labels (Phikon-v2)", "*Reference: trained on the 500 validation labels*",
          ("Reference: LR on the 500 validation labels (Phikon-v2)", "TACT (full)"))]


def auc(sett, m):
    r = t.loc[(sett, m)]
    return f"{r.auroc:.3f} [{r.auroc_lo:.3f}–{r.auroc_hi:.3f}]"


def diff(sett, pair):
    if pair is None:
        return "—", "—"
    r = p[(p.set == sett) & (p.method_a == pair[0]) & (p.method_b == pair[1])].iloc[0]
    lo, hi = f"{r.ci_lo:.3f}".replace("-", "−"), f"{r.ci_hi:.3f}".replace("-", "−")
    d = f"{r.auroc_difference:.3f}".replace("-", "−") + f" [{lo}, {hi}]"
    pv = f"{r.p:.3f}" + (f" ({r.p_holm:.3f})" if pair[0] == "TACT (full)" else "")
    return d, pv


rows = []
for m, nice, pair in names:
    dc, _ = diff(C, pair)
    dx, px = diff(X, pair)
    rows.append(f"| {nice} | {auc(C, m)} | {dc} | {auc(X, m)} | {dx} | {px} |")
TAB5 = ("[]{#tab5}**Table 5.** Fresh confirmation with and without CAMELYON16 test slide 049, which duplicates "
        "adaptation-pool slide tumour 036 (Section 3.1). Complete split: 32,768 patches from 129 slides; without slide "
        "049: 32,325 patches (16,108 metastatic) from 128 slides. AUROC [95% slide-cluster bootstrap interval]; Δ: paired "
        "difference, TACT minus the method (for the reference: reference minus TACT) [95% interval]; *p*: unadjusted "
        "bootstrap p value without slide 049, Holm-adjusted within its family in brackets (the reference belongs to "
        "neither family). Same frozen models, thresholds and bootstrap resampling scheme as Table 4.\n\n"
        "| Method | AUROC, complete split | Δ, complete split | AUROC without slide 049 | Δ without slide 049 | *p* without slide 049 (Holm) |\n"
        "|:--|:--|:--|:--|:--|:--|\n" + "\n".join(rows))

ms = []
# renumber Tables 5-7 -> 6-8 (highest first)
for a, b in ((7, 8), (6, 7), (5, 6)):
    ms += [(f"[Table {a}](#tab{a})", f"[Table {b}](#tab{b})"), (f"[]{{#tab{a}}}**Table {a}.**", f"[]{{#tab{b}}}**Table {b}.**")]
apply(MS, ms)

ms = [
    # ---- Abstract and Simple Summary (comments 1, 2, 6)
    ("Evaluation used 20,000 patches from 108 held-out slides and, after the pipeline was frozen, the official "
     "PatchCamelyon test split (32,768 patches, 129 slides of the same benchmark).",
     "Evaluation used 20,000 patches from 108 held-out slides and, after the pipeline was frozen, the official "
     "PatchCamelyon test split (32,768 patches, 129 slides of the same benchmark; 32,325 patches from 128 slides after "
     "excluding one slide that duplicates an adaptation slide)."),
    ("TACT reached an AUROC of 0.920 (95% CI 0.895–0.941) on the evaluation pool and 0.922 (0.902–0.940) on the test "
     "split, above all thirteen comparators, including DANN (difference 0.023 and 0.036).",
     "TACT reached an AUROC of 0.920 (95% CI 0.895–0.941) on the evaluation pool and 0.922 (0.902–0.940) on the test "
     "split (0.922 without the duplicated slide), above all thirteen comparators, including DANN (difference 0.023 and "
     "0.036)."),
    ("Across repeated selections, however, the text anchor, not the second view, made results less sensitive to the "
     "labelled sample (standard deviation 0.007–0.008 vs 0.027–0.030 at 500 labels).",
     "In the descriptive repeated-selection analysis, text-containing anchors showed lower AUROC variability across "
     "labelled selection samples (standard deviation 0.007–0.008 vs 0.027–0.030 at 500 labels), with little "
     "corresponding effect from adding a second view."),
    ("**Conclusions:** On this benchmark, retraining on unlabelled target patches seeded by the adapted oral classifier "
     "was sufficient to reproduce the gain over domain-adversarial transfer; text anchoring mainly reduced sensitivity "
     "to the selection sample. A small labelled target set used for training was more effective.",
     "**Conclusions:** In this controlled benchmark study, retraining on unlabelled target patches seeded by the adapted "
     "oral classifier was sufficient to reproduce the gain over domain-adversarial transfer, and the complete TACT "
     "architecture did not demonstrate an additional AUROC benefit. Text-containing anchors were associated with lower "
     "variability across selection samples in a descriptive analysis that awaits independent confirmation. A small "
     "labelled target set used for training was more effective. Clinical utility was not assessed."),
    ("TACT scored higher than the thirteen standard approaches we compared it with, on 20,000 patches and again on "
     "32,768 patches from the benchmark's official test slides, which were not used during development.",
     "TACT scored higher than the thirteen standard approaches we compared it with, on 20,000 patches and again on "
     "32,768 patches from the benchmark's official test slides (one of which turned out to duplicate a slide used, "
     "without labels, during development; leaving it out did not change the results)."),
    ("Text descriptions helped when no oral classifier was available, and when the tuning was repeated with many "
     "different small sets of labelled patches, the text made the results less dependent on which patches were used.",
     "Text descriptions helped when no oral classifier was available, and when the tuning was repeated with many "
     "different small sets of labelled patches, versions that used text varied less from one set to the next; this "
     "observation needs independent confirmation."),
    # ---- Introduction: contribution framing (comment 6)
    ("1. A controlled decomposition of oral-to-lymph-node transfer under one selection protocol for every method,",
     "1. A controlled benchmark decomposition of oral-to-lymph-node transfer under one selection protocol for every "
     "method,"),
    ("in a 2 × 2 analysis of repeated selections, the text anchor, not the second view, made the results less "
     "sensitive to the labelled selection sample.",
     "in a descriptive 2 × 2 analysis of repeated selections, text-containing anchors showed lower AUROC variability "
     "across labelled selection samples, with little corresponding effect from adding a second view."),
    ("3. A confirmation on a fresh, slide-disjoint test split scored once after the pipeline was frozen,",
     "3. A confirmation on a fresh test split scored once after the pipeline was frozen, reported with and without a "
     "slide that duplicates an adaptation slide,"),
    # ---- Methods: Table 2 row, reference CV (comment 3), validation-fixed operating points (comment 6)
    ("| PatchCamelyon test split (32,768 patches, 129 unused slides) | yes | fresh confirmation, scored once after "
     "freezing |",
     "| PatchCamelyon test split (32,768 patches, 129 slides not used in development; one duplicates an adaptation "
     "slide, Section 3.1) | yes | fresh confirmation, scored once after freezing |"),
    ("logistic regression was fitted directly on the 500 validation patches (no oral data; features standardised on "
     "those patches; $C$ by five-fold cross-validated AUROC).",
     "logistic regression was fitted directly on the 500 validation patches (no oral data). $C \\in \\{10^{-3}, "
     "10^{-2}, 10^{-1}, 1\\}$ was chosen by stratified five-fold cross-validated AUROC with a scaler–classifier "
     "pipeline, so that the standardisation was fitted on the training part of each fold only; the final model was "
     "then fitted on all 500 patches, standardised with their own statistics. In the first two revisions the patches "
     "had been standardised once before cross-validation, so the held-out part of each fold contributed to the "
     "scaling statistics during the choice of $C$. The corrected procedure selected the same $C$ for both encoders "
     "on the main fold, so every main-fold result of the reference is unchanged; in the repeated draws it changed "
     "the selected $C$ in 12 of 100 draws (Section 4.7). Neither procedure used evaluation or fresh-split data."),
    ("- *Reference.* The same $n$ labels trained the reference logistic regression on Phikon-v2 features standardised "
     "on those patches; $C \\in \\{10^{-3}, 10^{-2}, 10^{-1}, 1\\}$ was chosen by stratified $k$-fold cross-validated "
     "AUROC (scikit-learn, no shuffling) with $k = \\min(5, \\text{size of the minority class})$, which gave $k = 5$ in "
     "every draw.",
     "- *Reference.* The same $n$ labels trained the reference logistic regression on Phikon-v2 features; "
     "$C \\in \\{10^{-3}, 10^{-2}, 10^{-1}, 1\\}$ was chosen by stratified $k$-fold cross-validated AUROC "
     "(scikit-learn, no shuffling) with $k = \\min(5, \\text{size of the minority class})$, which gave $k = 5$ in every "
     "draw, using a scaler–classifier pipeline fitted within each training fold (as for the main fold, above). The "
     "final model was fitted on all $n$ patches."),
    ("applied unchanged to the test sets (prospective operating points);",
     "applied unchanged to the test sets (validation-fixed operating points);"),
    ("Retro. Sens@90: sensitivity at 90% specificity read from the test ROC curve (not achievable prospectively).",
     "Retro. Sens@90: sensitivity at 90% specificity read from the test ROC curve (not achievable without the test "
     "labels)."),
    # ---- Results (comments 1, 6)
    ("on the evaluation pool (20,000 patches, 108 slides) and on the fresh split (32,768 patches, 129 unused slides).",
     "on the evaluation pool (20,000 patches, 108 slides) and on the complete fresh split (32,768 patches, 129 slides "
     "not used in development, one of which duplicates an adaptation slide; results without it in Table 5)."),
    ("On the 32,768 fresh patches, scored once with frozen models and thresholds,",
     "On the complete fresh split (32,768 patches), scored once with frozen models and thresholds,"),
    ("The leading methods performed consistently on both test sets: TACT, the two DANN variants and PLIP zero-shot "
     "classification held the first four places on both, and over the 14 methods of [Table 4](#tab4) the rank "
     "correlation between the two sets was 0.91 (Spearman).",
     "The leading methods performed consistently on both test sets: among the 14 principal methods of "
     "[Table 4](#tab4) (TACT and the 13 comparators, excluding the supervised references and the ablations and "
     "controls), TACT, the two DANN variants and PLIP zero-shot classification held the first four places on both, "
     "and the rank correlation between the two sets was 0.91 (Spearman)."),
    ("## 4.3. What Drives the Gain over DANN",
     "**Overlap-excluded confirmation.** Because CAMELYON16 test slide 049 duplicates adaptation-pool slide tumour 036 "
     "(Section 3.1), its tissue was not new to the unlabelled adaptation step. [Table 5](#tab5) therefore repeats the "
     "confirmatory analysis without this slide: 32,325 patches (16,108 metastatic) from 128 slides. AUROC changed by "
     "at most 0.0007 for TACT, DANN, C1, C2 and the reference. TACT exceeded DANN by 0.036 (0.018–0.056; unadjusted "
     "*p* = 0.001, Holm-adjusted *p* = 0.013, Bonferroni over the four contrasts *p* = 0.004); no difference was "
     "detected from C1 (0.007, −0.007 to 0.021) or C2 (0.002, −0.009 to 0.014); and the reference's advantage was "
     "0.018 (−0.010 to 0.041; unadjusted *p* = 0.18). We report the complete split for comparability with other "
     "PatchCamelyon results, and the overlap-excluded split as the independent confirmation.\n\n" + TAB5 + "\n\n"
     "## 4.3. What Drives the Gain over DANN"),
    ("positive and negative predictive values were 0.819 and 0.868 (DANN 0.819 and 0.825).",
     "positive and negative predictive values were 0.819 and 0.868 (DANN 0.819 and 0.825). These predictive values "
     "describe this approximately balanced patch sample (about 50% metastatic patches) and should not be transferred "
     "directly to clinical settings, where the prevalence of metastatic tissue differs."),
    # ---- Section 4.7 (comment 3: reference numbers; comment 2: descriptive)
    ("Second, the 2 × 2 design locates the stability in the text anchor, not in the second view",
     "Second, in this descriptive analysis the lower variability was associated with the text-containing anchor rather "
     "than with the second view"),
    ("Third, logistic regression trained on the drawn labels performed better than TACT in all 20 draws at every budget "
     "from n = 50 upward (by 0.033 ± 0.019 at n = 50 and 0.054 ± 0.007 at n = 500). At n = 25 the two were similar "
     "(0.863 ± 0.065 vs 0.869 ± 0.039; TACT higher in 12 of 20 draws), with TACT less variable.",
     "Third, logistic regression trained on the drawn labels (with the corrected cross-validation, Section 3.5) "
     "performed better than TACT in 19 of 20 draws at n = 50 and in all 20 draws at every larger budget (by "
     "0.033 ± 0.020 at n = 50 and 0.054 ± 0.007 at n = 500). At n = 25 the two were similar (0.864 ± 0.066 vs "
     "0.869 ± 0.039; TACT higher in 12 of 20 draws), with TACT less variable. Compared with the procedure used in the "
     "first two revisions, the correction changed the selected $C$ in 12 of 100 draws and the mean AUROC of the "
     "reference by at most 0.001 at any budget."),
    ("| *Logistic regression trained on the n labels* | 0.863 ± 0.065 [0.709–0.943] | 0.922 ± 0.024 [0.846–0.946] | "
     "0.948 ± 0.010 [0.922–0.964] | 0.960 ± 0.005 [0.949–0.971] | 0.964 ± 0.004 [0.955–0.974] |",
     "| *Logistic regression trained on the n labels* | 0.864 ± 0.066 [0.709–0.943] | 0.921 ± 0.025 [0.846–0.947] | "
     "0.948 ± 0.010 [0.922–0.964] | 0.960 ± 0.005 [0.949–0.971] | 0.964 ± 0.004 [0.955–0.974] |"),
    ("The same $n$ labels train the logistic-regression reference.\n",
     "The same $n$ labels train the logistic-regression reference (scaler fitted within each cross-validation fold).\n"),
    # ---- nuclear-graph mechanism (comment 4)
    ("In these formulations, the nuclear-graph features that separate OSCC from normal mucosa, such as density and "
     "arrangement, pointed the wrong way in lymph nodes, whose benign tissue is crowded with small lymphocytes.",
     "In these formulations, the nuclear-graph features that separate OSCC from normal mucosa pointed the wrong way in "
     "lymph nodes. A plausible interpretation, which we did not test directly, is that nuclear density and "
     "arrangement mean different things in the two tissues, because benign lymph node tissue is crowded with small "
     "lymphocytes."),
    # ---- Discussion (comments 2, 4, 3)
    ("the student, fitted on target embeddings, had a higher AUROC than its teacher, and confirmation bias [31] was "
     "limited by keeping only the most confident tails.",
     "the student, fitted on target embeddings, had a higher AUROC than its teacher. Selecting the most confident tails "
     "was intended to reduce confirmation bias [31]; we did not measure pseudo-label quality or confirmation bias "
     "directly."),
    ("The 2 × 2 design attributes this to the text anchor rather than to the second view: both text-anchored variants, "
     "with one view or two, were about three to four times less variable at n = 500 than both DANN-only variants, "
     "whereas adding the second view changed little.",
     "In the 2 × 2 design this lower variability was associated with the text-containing anchor rather than with the "
     "second view: both text-anchored variants, with one view or two, showed about a third to a quarter of the "
     "standard deviation of both DANN-only variants at n = 500, whereas adding the second view changed little."),
    ("logistic regression trained on the drawn labels performed better than TACT from 50 labels upward (in all 20 "
     "draws at each of these budgets);",
     "logistic regression trained on the drawn labels performed better than TACT from 50 labels upward (in 19 of 20 "
     "draws at 50 labels and in all draws at larger budgets);"),
    # ---- Conclusions (comments 2, 6)
    ("On a cross-tissue, cross-cancer patch-level benchmark, oral supervision becomes useful",
     "In this controlled benchmark study on a cross-tissue, cross-cancer patch-level task, oral supervision became "
     "useful"),
    ("reached an AUROC of 0.920 on held-out slides and 0.922 on the official test split of the same benchmark, above "
     "thirteen standard methods.",
     "reached an AUROC of 0.920 on held-out slides and 0.922 on the official test split of the same benchmark (also "
     "without the slide that duplicates an adaptation slide), above thirteen standard methods."),
    ("Text prompts are a useful seed when no source classifier is available, and in repeated selections the text "
     "anchor, not the second view, made the results less sensitive to which labelled patches were used for selection.",
     "The complete TACT architecture therefore did not demonstrate an additional AUROC benefit over the simpler "
     "procedure. Text prompts are a useful seed when no source classifier is available. In the descriptive "
     "repeated-selection analysis, text-containing anchors showed lower AUROC variability across labelled selection "
     "samples, with little corresponding effect from adding a second view; this finding awaits independent "
     "confirmation."),
    ("Validation on whole slides of cervical lymph nodes from OSCC patients, and on other centres, is needed before any "
     "clinical use.",
     "The study does not establish clinical utility; validation on whole slides of cervical lymph nodes from OSCC "
     "patients, and on other centres, is needed before any clinical use."),
    # ---- Supplementary list and availability (comments 1, 5)
    ("Table S10: per-draw contrasts of the 2 × 2 repeated-draw design;",
     "Table S10: per-draw contrasts of the 2 × 2 repeated-draw design; Table S11: fresh confirmation without the "
     "duplicated slide, all methods; Table S12: reference cross-validation with and without the scaler fitted within "
     "folds;"),
]
apply(MS, ms)

apply(SUP, [("Summary in Table 7 and Figure 7 of the manuscript", "Summary in Table 8 and Figure 7 of the manuscript")])
print("edits applied")
