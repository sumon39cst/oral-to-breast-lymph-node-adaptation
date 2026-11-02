# TACT: oral-to-lymph-node transfer — code, splits and predictions

Reviewer repository for the manuscript *"Transferring Oral Cancer Histopathology Models to Lymph Node Metastasis
Detection: A Controlled Evaluation of Text-Anchored Co-Training and Target-Pool Retraining"*.

## Contents

| Folder | What it holds |
|:--|:--|
| `code/study` | Feature caching, comparators and the original TACT implementation |
| `code/revision1` | Revised pipeline: components (`r1`), selection (`r2`, `protocol.py`), evaluation and bootstrap statistics (`r3`), repeated draws (`r4`), audits (`r5`), figures; `run_all.sh` runs everything |
| `code/revision4` | Fourth revision: audit of every reported interval against the final exports (`r16_audit_numbers.py`; output in `results/revision4/number_audit.txt`) |
| `code/revision3` | Third revision: fresh confirmation without the duplicated slide 049 (`r11`), reference cross-validation with the scaler fitted within folds (`r12`, `r13`), text edits (`r14`), this update (`r15`) |
| `code/revision2` | Second revision: 2 x 2 repeated-draw analysis (`r8`), Figure 2 with the corrected objective (`r7`), this repository (`r10`) |
| `code/upstream_feature_extraction` | Image preparation and Phikon-v2 / PLIP embedding scripts from the earlier study |
| `manifests` | Patch lists of the adaptation pool, evaluation pool and fresh split with slide identifiers and labels; validation-fold indices; slide- and pixel-level overlap checks; indices and composition of all 100 repeated draws |
| `fresh_confirmation` | Dated analysis plan and the frozen configuration (selected settings, thresholds, code hashes and file times) |
| `predictions` | Per-patch scores of all 30 methods and variants on all three sets (raw scores; the validation thresholds are in `validation_thresholds.json`) |
| `results` | Every result table of revision 1 and the new tables of revisions 2 and 3 (`results/revision3`: overlap-excluded confirmation, corrected reference, repeated draws with the corrected reference) |
| `supplementary` | Supplementary tables of the manuscript |

## Data

All images are public and are not redistributed here: the oral collections on Kaggle
(ashenafifasilkebede/dataset; maestroalert/cancer; mohitkumarhalder/oralnew) and PatchCamelyon on Zenodo
(record 2546921). `pcam_train_index` and `pcam_test_index` refer to rows of the official PatchCamelyon training and test
files; `row` is the position used in the code and in `predictions`.

## Reproducing

1. Download the datasets and run `code/upstream_feature_extraction` to cache images and embeddings.
2. Run `code/revision1/run_all.sh` (fresh-split preparation, components, selection, evaluation, draws, audits, figures).
3. Run `code/revision2/r8_repeated_draws_factorial.py` (optionally one budget per process) for the 2 x 2 draws.

Paired statistics use a slide-cluster bootstrap with B = 2,000 (`code/revision1/r3_evaluate.py`).

## Version

The manuscript's fourth revision refers to the git tag `revision-4` of this repository (earlier submissions: `revision-3`, `revision-2`). No analysis changed between `revision-3` and `revision-4`; the fourth revision corrected rounding in the manuscript text and added the audit script. Results in
`results/revision3` supersede the reference rows of `results/revision2` (the reference's cross-validation now fits
the scaler within each fold; all other values are unchanged).
