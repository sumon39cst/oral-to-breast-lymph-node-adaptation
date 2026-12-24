# Adapting Oral Cancer Histopathology Models to Breast Cancer Lymph-Node Metastases Using Unlabeled Target Patches and a Small Labeled Selection Set

Code, data splits, per-patch predictions, result tables and supplementary materials for the article of the same title
(*Biomedicines*, manuscript biomedicines-4787842).

## Contents

| Folder | What it holds |
|:--|:--|
| `code/study` | Feature caching, comparators and the original TACT implementation |
| `code/revision1` | Revised pipeline: components (`r1`), selection (`r2`, `protocol.py`), evaluation and bootstrap statistics (`r3`), repeated draws (`r4`), audits (`r5`), figures; `run_all.sh` runs everything |
| `code/revision4` | Fourth revision: audit of every reported interval against the final exports (`r16_audit_numbers.py`; output in `results/revision4/number_audit.txt`) |
| `code/revision3` | Third revision: fresh confirmation without the duplicated slide 049 (`r11`), reference cross-validation with the scaler fitted within folds (`r12`, `r13`), text edits (`r14`), this update (`r15`) |
| `code/revision2` | Second revision: 2 x 2 repeated-draw analysis (`r8`), Figure 2 with the corrected objective (`r7`), this repository (`r10`) |
| `code/biomedicines_r1` | Sensitivity analyses of the *Biomedicines* revision (Sections 3.9 and 4.10; Tables S13–S21, Figure S1): label-free protocol (`b1`), retraining variants, source-collection exclusion and class imbalance (`b2`), repeated draws with the drawn labels excluded from the pool (`b3`), Figure S1 (`b4`), supplementary tables (`b5`), timing (`t_timing.py`) |
| `code/upstream_feature_extraction` | Image preparation and Phikon-v2 / PLIP embedding scripts from the earlier study |
| `manifests` | Patch lists of the adaptation pool, evaluation pool and fresh split with slide identifiers and labels; validation-fold indices; slide- and pixel-level overlap checks; indices and composition of all 100 repeated draws |
| `fresh_confirmation` | Dated analysis plan and the frozen configuration (selected settings, thresholds, code hashes and file times) |
| `predictions` | Per-patch scores of all 30 methods and variants on all three sets (raw scores; the validation thresholds are in `validation_thresholds.json`) |
| `results` | Every result table of revision 1 and the new tables of revisions 2 and 3 (`results/revision3`: overlap-excluded confirmation, corrected reference, repeated draws with the corrected reference) |
| `results/biomedicines_r1` | Result tables, per-patch scores (`.npz`) and run logs of the *Biomedicines* sensitivity analyses |
| `supplementary` | Supplementary tables of the earlier versions |
| `supplementary/biomedicines_r1` | Supplementary materials of the article: Tables S1–S12 with Files S1–S2, Tables S13–S21 with Figure S1, full Tables S3 and S7 as CSV, Figure S1 as PNG/PDF |

## Data

All images are public and are not redistributed here. Download them from the original sources:

| Dataset | Role in the study | Link |
|:--|:--|:--|
| Oral cancer histopathology (ashenafifasilkebede/dataset) | Labeled source domain (oral squamous cell carcinoma vs. normal) | https://www.kaggle.com/datasets/ashenafifasilkebede/dataset |
| Oral cancer histopathology (maestroalert/cancer) | Labeled source domain | https://www.kaggle.com/datasets/maestroalert/cancer |
| Oral cancer histopathology (mohitkumarhalder/oralnew) | Labeled source domain | https://www.kaggle.com/datasets/mohitkumarhalder/oralnew |
| PatchCamelyon (PCam) | Target domain: unlabeled adaptation pool, evaluation pool and fresh split (official test split) | https://zenodo.org/records/2546921 (description: https://github.com/basveeling/pcam) |
| CAMELYON16 | Source whole-slide images of PatchCamelyon (slide identifiers used in the overlap checks) | https://camelyon16.grand-challenge.org/ |

`pcam_train_index` and `pcam_test_index` refer to rows of the official PatchCamelyon training and test
files; `row` is the position used in the code and in `predictions`.

## Reproducing

1. Download the datasets and run `code/upstream_feature_extraction` to cache images and embeddings.
2. Run `code/revision1/run_all.sh` (fresh-split preparation, components, selection, evaluation, draws, audits, figures).
3. Run `code/revision2/r8_repeated_draws_factorial.py` (optionally one budget per process) for the 2 x 2 draws.

4. Run `code/biomedicines_r1/b1_main_fold.py`, `b2_retrain.py`, `b3_draws.py`, `b4_figure_calibration.py` and `b5_supplementary.py` for the sensitivity analyses. These scripts use absolute paths of the original workstation (`sys.path` and `OUT` in `b0_common.py`); change them to your local copy.

Software: Python 3.12.4, PyTorch 2.5.1, scikit-learn 1.9.0; one NVIDIA GeForce RTX 3060 GPU.

Paired statistics use a slide-cluster bootstrap with B = 2,000 (`code/revision1/r3_evaluate.py`).

## Version

The tag `biomedicines-r1` marks the version that accompanies the *Biomedicines* article (all analyses, including the sensitivity analyses). Earlier tags: the manuscript's fourth revision refers to the git tag `revision-4` of this repository (earlier submissions: `revision-3`, `revision-2`). No analysis changed between `revision-3` and `revision-4`; the fourth revision corrected rounding in the manuscript text and added the audit script. Results in
`results/revision3` supersede the reference rows of `results/revision2` (the reference's cross-validation now fits
the scaler within each fold; all other values are unchanged).
