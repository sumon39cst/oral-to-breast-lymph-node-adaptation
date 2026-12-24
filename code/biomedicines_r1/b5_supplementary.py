"""Supplementary Tables S13-S21 and Figure S1 of the Biomedicines revision, written to one Word file from the result
files of b1-b3 (numbers rounded once to three decimals)."""
import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.shared import Cm, Pt

RB = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\biomedicines_r1\results")
OUT = Path(r"C:\Users\Imtiyaj\OneDrive - 인제대학교\Desktop\kuddos_mdpi\Supplementary_Tables_S13-S21_Figure_S1.docx")
doc = Document()
st = doc.styles["Normal"]
st.font.name = "Palatino Linotype"
st.font.size = Pt(9)
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, m, Cm(1.8))


def f(x):
    if isinstance(x, (int,)) or (isinstance(x, float) and x.is_integer() and abs(x) > 1.5):
        return f"{int(x):,}" if abs(x) >= 1000 else str(int(x))
    if isinstance(x, float):
        return f"{x:.3f}".replace("-", "−")
    return str(x)


def table(title, df, note=None):
    doc.add_paragraph().add_run(title).bold = True
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    for k, c in enumerate(df.columns):
        cell = t.rows[0].cells[k]
        cell.text = str(c)
        cell.paragraphs[0].runs[0].bold = True
    for _, r in df.iterrows():
        cells = t.add_row().cells
        for k, v in enumerate(r):
            cells[k].text = "" if pd.isna(v) else f(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
    if note:
        doc.add_paragraph(note).runs[0].italic = True
    doc.add_paragraph()


def ci_cols(df):
    df = df.copy()
    df["AUROC [95% CI]"] = [f"{f(a)} [{f(l)}–{f(h)}]" for a, l, h in zip(df.auroc, df.lo, df.hi)]
    return df.drop(columns=["auroc", "lo", "hi"])


doc.add_heading("Supplementary Materials (revision): Tables S13–S21 and Figure S1", level=1)
doc.add_paragraph("Adapting Oral Cancer Histopathology Models to Breast Cancer Lymph Node Metastases Using Unlabelled "
                  "Target Patches and a Small Labelled Selection Set. Test set: official PatchCamelyon test split "
                  "without CAMELYON16 test slide 049 (32,325 patches, 128 slides). Intervals: slide-cluster bootstrap, "
                  "2,000 resamples, seed 2026.")

# S13 label-free
g = pd.read_csv(RB / "b1_label_free_grid.csv")
g = g.rename(columns={"method": "Method", "frac": "Starting fraction", "rounds": "Rounds",
                      "eval_auroc": "Evaluation AUROC", "fresh128_auroc": "Test AUROC (128 slides)"})
table("Table S13. Label-free protocol: TACT, C1 and C2 for every retraining setting (DANN: last epoch of each seed; "
      "text anchor: five-pair ensemble, λ = 1, no centring). The setting used in Table 9 is starting fraction 0.2, "
      "C = 0.01, two rounds.", g)
lo = pd.read_csv(RB / "b1_label_free_operating.csv")
table("Table S13 (continued). Operating point at the label-free threshold (zero on the pool-standardised output; logit "
      "zero for DANN).", lo.rename(columns={"set": "Set", "method": "Method", "sensitivity": "Sensitivity",
                                             "specificity": "Specificity"}))
# S14 angles
a = pd.read_csv(RB / "b1_text_angles.csv")
s = json.loads((RB / "b1_summary.json").read_text())
table("Table S14. Geometry of the oral-refined text direction (five-pair ensemble, no centring) for each refinement "
      "strength λ: fitted scale a, bias b, norm of the correction δ, cosine and angle to the zero-shot direction, and "
      "cosine to a class-weighted logistic regression (C = 1) on the same oral PLIP embeddings. λ = 1 was selected.",
      a.rename(columns={"lam": "λ", "scale_a": "Scale a", "bias_b": "Bias b", "delta_norm": "‖δ‖",
                        "cos_to_text": "Cosine to text direction", "angle_to_text_deg": "Angle to text (degrees)",
                        "cos_to_oral_classifier": "Cosine to oral classifier"}),
      f"Cosine between the zero-shot text direction and the oral classifier: "
      f"{f(s['text_angles']['cos_text_vs_oral_classifier'])}.")
# S15 pseudo-labels
pl = pd.read_csv(RB / "b1_pseudo_label_precision.csv")
table("Table S15a. Pseudo-label precision by round in the main analysis (labels of the adaptation pool read only for "
      "this table). Selected = round used by the selected setting.",
      pl[["method", "round", "selected", "n_per_class", "precision_pseudo_positive", "precision_pseudo_negative",
          "eval_auroc"]].rename(columns={"method": "Method", "round": "Round", "selected": "Selected",
                                         "n_per_class": "Patches per class", "precision_pseudo_positive":
                                         "Precision, pseudo-positive", "precision_pseudo_negative":
                                         "Precision, pseudo-negative", "eval_auroc": "Evaluation AUROC"}))
ib = pd.read_csv(RB / "b2_imbalance.csv")
table("Table S15b. Unlabelled pool with reduced metastatic prevalence (all normal patches kept, metastatic patches "
      "subsampled); DANN re-trained on each pool, epochs chosen on the validation fold.",
      ib[["analysis", "method", "val_auroc", "eval_auroc", "fresh128_auroc", "epochs", "setting"]].rename(
          columns={"analysis": "Pool", "method": "Method", "val_auroc": "Validation AUROC",
                   "eval_auroc": "Evaluation AUROC", "fresh128_auroc": "Test AUROC (128 slides)",
                   "epochs": "DANN epochs", "setting": "Re-selected (fraction, rounds, C)"}))
ip = pd.read_csv(RB / "b2_imbalance_pseudo_labels.csv")
table("Table S15c. Pseudo-label precision by round under reduced pool prevalence (main retraining settings).",
      ip.rename(columns={"analysis": "Pool", "method": "Method", "round": "Round", "n_per_class": "Patches per class",
                         "precision_pseudo_positive": "Precision, pseudo-positive",
                         "precision_pseudo_negative": "Precision, pseudo-negative"}))
# S16 agreement
ag = pd.read_csv(RB / "b1_student_agreement.csv")
table("Table S16. Agreement of the students at their own validation (Youden) thresholds: rank correlation of the "
      "scores, agreement, Cohen’s κ, error rates, share of patches both students got wrong, error correlation and the "
      "share of student A’s errors that student B avoided.",
      ag[["set", "pair", "spearman", "agreement", "kappa", "error_a", "error_b", "both_wrong", "error_correlation",
          "share_errors_a_corrected_by_b", "auroc_a", "auroc_b"]].rename(
          columns={"set": "Set", "pair": "Student A | student B", "spearman": "Spearman", "agreement": "Agreement",
                   "kappa": "κ", "error_a": "Error A", "error_b": "Error B", "both_wrong": "Both wrong",
                   "error_correlation": "Error correlation", "share_errors_a_corrected_by_b": "A’s errors avoided by B",
                   "auroc_a": "AUROC A", "auroc_b": "AUROC B"}))
# S17 pixel repeats
px = ci_cols(pd.read_csv(RB / "b1_pixel_dedup.csv"))
table("Table S17a. Pixel-identical repeats (MD5 of raw pixels; first copy kept within each partition).",
      px[["analysis", "set", "method", "AUROC [95% CI]"]].rename(columns={"analysis": "Analysis", "set": "Set",
                                                                         "method": "Method"}),
      "Removed copies: " + ", ".join(f"{k} {v}" for k, v in s["pixel_dedup"].items()))
pp = pd.read_csv(RB / "b1_pixel_dedup_paired.csv")
pp["Difference [95% CI]"] = [f"{f(d)} [{f(l)}, {f(h)}]" for d, l, h in zip(pp["diff"], pp.lo, pp.hi)]
table("Table S17b. Paired differences (A minus B) on complete and de-duplicated sets.",
      pp[["analysis", "set", "a", "b", "Difference [95% CI]", "p"]].rename(
          columns={"analysis": "Analysis", "set": "Set", "a": "A", "b": "B", "p": "p (unadjusted)"}))
# S18 calibration
cal = pd.read_csv(RB / "b1_calibration.csv")
table("Table S18. Calibration on the evaluation pool and the 128-slide test set: expected calibration error (ten "
      "equal-width bins), Brier score, calibration slope and intercept, and share of scores below 0.05 or above 0.95. "
      "Platt scaling was fitted on the 500 validation patches.",
      cal.rename(columns={"set": "Set", "method": "Method", "score": "Score", "ece": "ECE", "brier": "Brier",
                          "slope": "Slope", "intercept": "Intercept", "share_extreme": "Share < 0.05 or > 0.95"}))
# S19 collections
co = pd.read_csv(RB / "b2_collections.csv")
table("Table S19a. Oral source data without one collection, or class-balanced within each collection; DANN epochs "
      "chosen per seed on the validation fold, refined anchor re-fitted, TACT, C1 and C2 re-selected.",
      co[["analysis", "method", "val_auroc", "eval_auroc", "fresh128_auroc", "epochs", "n_images", "malignant_share",
          "setting"]].rename(columns={"analysis": "Source data", "method": "Method", "val_auroc": "Validation AUROC",
                                      "eval_auroc": "Evaluation AUROC", "fresh128_auroc": "Test AUROC (128 slides)",
                                      "epochs": "DANN epochs", "n_images": "Oral images",
                                      "malignant_share": "Malignant share", "setting": "Selected (fraction, rounds, C)"}))
cc = ci_cols(pd.read_csv(RB / "b2_collections_ci.csv"))
table("Table S19b. The same models with 95% intervals.", cc.rename(columns={"set": "Set", "method": "Source data | method"}))
# S20 draws
files = sorted(RB.glob("b3_draws_n*_dann-*.csv"))
if files:
    dr = pd.concat([pd.read_csv(x) for x in files])
    rows = []
    for (dset, n, m), x in dr.groupby(["dann_set", "budget", "method"]):
        rows.append(dict(DANN_runs="main" if dset == "main" else f"independent set {dset}", budget=n, method=m,
                         draws=len(x),
                         evaluation=f"{f(x.eval_auroc.mean())} ± {f(x.eval_auroc.std(ddof=1))} [{f(x.eval_auroc.min())}–{f(x.eval_auroc.max())}]",
                         test128=f"{f(x.fresh128_auroc.mean())} ± {f(x.fresh128_auroc.std(ddof=1))} [{f(x.fresh128_auroc.min())}–{f(x.fresh128_auroc.max())}]"))
    table("Table S20. Repeated selection with each draw’s labelled patches excluded from its unlabelled pool: AUROC "
          "mean ± standard deviation [minimum–maximum] over 20 draws per budget, on the evaluation pool and the "
          "128-slide test set. Main DANN runs at all budgets; three independently trained DANN seed triplets at 100 "
          "and 500 labels. Per-draw results are in the repository.",
          pd.DataFrame(rows).rename(columns={"DANN_runs": "DANN runs", "budget": "n", "method": "Method",
                                             "draws": "Draws", "evaluation": "Evaluation pool",
                                             "test128": "Test set (128 slides)"}))
# S21 compute
b2s = json.loads((RB / "b2_summary.json").read_text())
tim = s["timing_seconds_cpu"]
comp = [dict(Item=k, Value=f"{v:.2f} s", Hardware="CPU (cached embeddings)") for k, v in tim.items()]
comp.append(dict(Item="DANN training, one seed (30 epochs)", Value=f"{b2s['dann_seconds_per_seed']:.1f} s",
                 Hardware="NVIDIA RTX 3060"))
for k, v in b2s["encoders"].items():
    comp.append(dict(Item=f"{k}: parameters", Value=f"{v['params_million']} million", Hardware="—"))
    comp.append(dict(Item=f"{k}: embedding throughput", Value=f"{v['images_per_second']} patches/s",
                     Hardware="NVIDIA RTX 3060, batch 64, FP32"))
table("Table S21. Computational cost.", pd.DataFrame(comp),
      "The PLIP throughput was measured with the PLIP architecture and configuration (vinid/plip); run time does not "
      "depend on the weight values.")
# Figure S1
doc.add_paragraph().add_run("Figure S1.").bold = True
doc.add_picture(str(RB / "FigureS1_score_distribution_calibration.png"), width=Cm(22))
doc.add_paragraph("Figure S1. Prediction scores of TACT. (a,d) Distribution by true class on the evaluation pool and "
                  "the 128-slide test set; the score maps the raw output so that the validation threshold is 0.5 and is "
                  "not a calibrated probability. (b,e) Reliability diagrams of this score (ten equal-width bins; numbers: "
                  "patches per bin; dotted: perfect calibration). (c,f) The same after Platt scaling fitted on the 500 "
                  "validation patches. ECE: expected calibration error.")
doc.save(OUT)
print("written", OUT)
