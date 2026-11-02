---
title: "Supplementary Materials: Transferring Oral Cancer Histopathology Models to Lymph Node Metastasis Detection: A Controlled Evaluation of Text-Anchored Co-Training and Target-Pool Retraining"
---

# Table S1. Nuclear-graph design under the zero-label protocol (step 1 of Table 3)

Protocol: oral labels for training, unlabelled lymph node patches for adaptation, model selection on the oral validation fold only; no lymph node label used. Nuclei were segmented with StarDist (2D_versatile_he) on 4× upsampled patches; oral images were rescaled to about 1 µm per pixel (lymphocyte-diameter calibration for 100× fields, physical magnification ratios for 400× fields), giving 60,040 oral tiles of 96 × 96 pixels. Graph transformer: 15 nuclear features per node, distance-biased attention, three layers, centre-weighted pooling, three seeds. Atypia score: mean of the top quartile of negative log-likelihoods under a 10-component Gaussian mixture of lymph node nuclear shape features, central 64 × 64 pixels. AUROC on the evaluation pool (20,000 patches) with 95% slide-cluster bootstrap intervals, computed on raw scores.

| Variant | Oral validation AUROC | Evaluation AUROC [95% CI] |
|:--|--:|:--|
| Graph branch, no adversaries (3-seed mean) | 0.817–0.821 | 0.372 [0.336–0.414] |
| Graph branch with density and domain adversaries | 0.712–0.724 | 0.441 [0.389–0.491] |
| Atypia score alone (label-free) | — | 0.577 [0.546–0.610] |
| Fusion of debiased graph branch and atypia score | — | 0.461 [0.412–0.511] |
| Nuclear morphometry + logistic regression (patch statistics) | 0.712 | 0.589 [0.538–0.635] |


# Table S2. Settings searched and selected on the 500-patch validation fold (revised pipeline)

Prompt pairs are numbered 1–5 as in Section 3.4 ("pair k" in the table is pair k + 1 in the text). DANN epochs are 1-based; SHOT-IM adaptation epoch 0 is the source model.

| Method | Search space | Selected | Validation AUROC |
|:--|:--|:--|--:|
| DANN (Phikon-v2) | epoch 1–30 per seed, 3 seeds | epochs (1-based) per seed [30, 8, 4] | 0.880 |
| Direct transfer (Phikon-v2) | C ∈ {0.001, 0.01, 0.1, 1} | C=0.001 | 0.634 |
| Target standardisation (Phikon-v2) | C ∈ {0.001, 0.01, 0.1, 1} | C=0.001 | 0.623 |
| CORAL (Phikon-v2) | ε ∈ {0.1, 1, 10} × C | eps=10.0,C=0.001 | 0.638 |
| Self-training (Phikon-v2) | C × fraction {0.1, 0.2, 0.3} × rounds {1, 2, 3} | C=1.0,frac=0.3,rounds=1 | 0.615 |
| SHOT-IM (Phikon-v2) | adaptation epoch 0–15 per seed (0 = source model), 3 seeds | adaptation epochs per seed [0, 0, 0] (0 = source model) | 0.629 |
| DANN (PLIP) | epoch 1–30 per seed, 3 seeds | epochs (1-based) per seed [2, 30, 2] | 0.840 |
| Direct transfer (PLIP) | C ∈ {0.001, 0.01, 0.1, 1} | C=1.0 | 0.515 |
| Target standardisation (PLIP) | C ∈ {0.001, 0.01, 0.1, 1} | C=1.0 | 0.593 |
| CORAL (PLIP) | ε ∈ {0.1, 1, 10} × C | eps=10.0,C=1.0 | 0.614 |
| Self-training (PLIP) | C × fraction {0.1, 0.2, 0.3} × rounds {1, 2, 3} | C=1.0,frac=0.2,rounds=1 | 0.594 |
| SHOT-IM (PLIP) | adaptation epoch 0–15 per seed (0 = source model), 3 seeds | adaptation epochs per seed [0, 1, 0] (0 = source model) | 0.534 |
| PLIP zero-shot | 5 prompt pairs or their ensemble | pair 1 | 0.786 |
| Text anchor (PLIP prompts) | 6 prompt choices × centring | text only / pair 1 / center=False | 0.786 |
| Oral-refined text anchor | 6 prompt choices × centring × λ ∈ {0.01, 0.1, 1, 10} | oral-refined / all five pairs / center=False / lam=1.0 | 0.800 |
| Dual anchor (refined text + DANN), no iteration | none (mean of z-scores) | mean of z-scores | 0.884 |
| Ensemble: unrefined text + DANN, no iteration | none (mean of z-scores) | mean of z-scores | 0.878 |
| TACT (full) | f₀ ∈ {0.1, 0.2, 0.3} × rounds {1, 2, 3} × C ∈ {0.001, 0.01, 0.1} | dual anchor, frac=0.1,rounds=2,C=0.1 | 0.903 |
| TACT: Phikon-v2 student alone | inherits the run above | student of the selected TACT run | 0.914 |
| TACT: PLIP student alone | inherits the run above | student of the selected TACT run | 0.892 |
| Co-training from the refined text anchor only | f₀ ∈ {0.1, 0.2, 0.3} × rounds {1, 2, 3} × C ∈ {0.001, 0.01, 0.1} | frac=0.1,rounds=3,C=0.001 | 0.870 |
| Co-training from the unrefined text anchor only | f₀ ∈ {0.1, 0.2, 0.3} × rounds {1, 2, 3} × C ∈ {0.001, 0.01, 0.1} | frac=0.1,rounds=3,C=0.001 | 0.854 |
| Dual anchor, single-view co-training (Phikon-v2) | f₀ ∈ {0.1, 0.2, 0.3} × rounds {1, 2, 3} × C ∈ {0.001, 0.01, 0.1} | frac=0.1,rounds=2,C=0.1 | 0.907 |
| Control: DANN-seeded self-training (Phikon-v2) | f₀ ∈ {0.1, 0.2, 0.3} × rounds {1, 2, 3} × C ∈ {0.001, 0.01, 0.1} | frac=0.1,rounds=2,C=0.1 | 0.901 |
| Control: DANN-seeded self-training, student alone | inherits the run above | frac=0.1,rounds=2,C=0.1 | 0.911 |
| Control: DANN-seeded two-view training, no text | f₀ ∈ {0.1, 0.2, 0.3} × rounds {1, 2, 3} × C ∈ {0.001, 0.01, 0.1} | frac=0.1,rounds=1,C=0.001 | 0.905 |
| Control: unrefined text + DANN, TACT procedure | f₀ ∈ {0.1, 0.2, 0.3} × rounds {1, 2, 3} × C ∈ {0.001, 0.01, 0.1} | frac=0.1,rounds=3,C=0.001 | 0.900 |
| Control: unrefined text + DANN, single view (Phikon-v2) | f₀ ∈ {0.1, 0.2, 0.3} × rounds {1, 2, 3} × C ∈ {0.001, 0.01, 0.1} | frac=0.1,rounds=3,C=0.001 | 0.900 |
| Reference: LR on the 500 validation labels (Phikon-v2) | C ∈ {0.001, 0.01, 0.1, 1} by 5-fold CV on the 500 labels | trained on the validation labels | — |
| Reference: LR on the 500 validation labels (PLIP) | C ∈ {0.001, 0.01, 0.1, 1} by 5-fold CV on the 500 labels | trained on the validation labels | — |

# Table S3. Configuration-level validation log of TACT

Provided as a separate file (Table_S3_tact_validation_log.csv, 87 rows): every anchor candidate (text only and oral-refined, with and without centring) and every retraining setting from the dual anchor, with its validation AUROC. This is a configuration-level log of the final pipeline, not a chronological audit trail; the development chronology is Table 3 of the manuscript.

# Table S4. Centring check (validation AUROC of the text-only score)

| Prompt choice | Raw embeddings | Mean subtracted | Mean subtracted, then re-normalised |
|:--|--:|--:|--:|
| pair 1 | 0.6237 | 0.6237 | 0.6388 |
| pair 2 | 0.7861 | 0.7861 | 0.7824 |
| pair 3 | 0.7206 | 0.7206 | 0.7112 |
| pair 4 | 0.6725 | 0.6725 | 0.6769 |
| pair 5 | 0.7645 | 0.7645 | 0.7641 |
| all five pairs | 0.7553 | 0.7553 | 0.7636 |

# Table S5. Source-data audits

| Quantity | Value |
|:--|--:|
| Oral training images | 19,101 |
| Near-duplicate pairs within the training folders (hash distance ≤ 6 and cosine ≥ 0.90) | 851 |
| Images involved | 1,218 |
| Pairs with identical hash | 255 |
| Pairs across collections | 150 |
| Pairs with conflicting labels | 16 |
| Connected duplicate groups (pairs / groups of 3 / larger groups; largest group) | 531 (458 / 49 / 24; 38 images) |
| Images removed for the deduplication sensitivity analysis (greedy rule, see below) | 644 |
| Images that keeping exactly one image per group would have removed | 687 |
| Near-duplicate pairs linking the oral training and validation folders (validation images involved) | 156 (114 of 2,206) |
| Malignant share in DS1 / DS2 / DS3 training folders | 0.508 / 0.500 / 0.871 |
| Collection predicted from Phikon-v2 features (accuracy, oral validation folder) | 0.994 |
| AUROC of the collection class prior alone (oral validation folder) | 0.718 |
| Oral classifier AUROC, pooled / DS1 / DS2 / DS3 (oral validation folder) | 0.986 / 0.911 / 0.968 / 0.999 |
| Lymph node evaluation pool assigned to DS1 / DS2 / DS3 | 0.016 / 0.984 / 0.000 |
| AUROC for metastasis of P(DS1) / P(DS2) / P(DS3) | 0.563 / 0.448 / 0.516 |

Removal rule: the 851 pairs were processed in a fixed order (sorted by the index of the first and then the second image); for every pair whose two members were both still present, the image with the higher index was removed. No listed pair keeps both members, and every group keeps at least one image.

Deduplication sensitivity, a retraining with checkpoint reselection: DANN was retrained on the deduplicated data (three seeds, 30 epochs) and its epoch per seed re-selected on the original validation fold (main analysis 30, 8, 4; deduplicated 15, 7, 10); the refined anchor was re-fitted with its selected prompt, λ and centring; the seed type and the retraining settings of TACT (f₀, R, C) were kept as selected in the main analysis.

| Model | Validation AUROC | Evaluation AUROC (main → deduplicated) | Fresh AUROC (main → deduplicated) |
|:--|--:|:--|:--|
| DANN (Phikon-v2) | 0.858 | 0.897 → 0.864 | 0.886 → 0.858 |
| TACT | 0.899 | 0.920 → 0.911 | 0.922 → 0.920 |

# Table S6. Share of patches called positive at the validation threshold, by patch type

The fresh split's metadata do not distinguish normal from tumour slides, so its negatives without tumour form one group.

| Set | Method | Patch type | n | Called positive |
|:--|:--|:--|--:|--:|
| evaluation pool | TACT (full) | negatives from normal slides | 6,075 | 0.185 |
| evaluation pool | TACT (full) | negatives from tumour slides, no tumour in patch | 3,794 | 0.209 |
| evaluation pool | TACT (full) | negatives with tumour outside the central region | 64 | 0.719 |
| evaluation pool | TACT (full) | positives | 10,067 | 0.880 |
| evaluation pool | DANN (Phikon-v2) | negatives from normal slides | 6,075 | 0.171 |
| evaluation pool | DANN (Phikon-v2) | negatives from tumour slides, no tumour in patch | 3,794 | 0.202 |
| evaluation pool | DANN (Phikon-v2) | negatives with tumour outside the central region | 64 | 0.562 |
| evaluation pool | DANN (Phikon-v2) | positives | 10,067 | 0.829 |
| evaluation pool | Control: DANN-seeded self-training (Phikon-v2) | negatives from normal slides | 6,075 | 0.242 |
| evaluation pool | Control: DANN-seeded self-training (Phikon-v2) | negatives from tumour slides, no tumour in patch | 3,794 | 0.282 |
| evaluation pool | Control: DANN-seeded self-training (Phikon-v2) | negatives with tumour outside the central region | 64 | 0.750 |
| evaluation pool | Control: DANN-seeded self-training (Phikon-v2) | positives | 10,067 | 0.907 |
| fresh test split | TACT (full) | negatives from tumour slides, no tumour in patch | 16,294 | 0.162 |
| fresh test split | TACT (full) | negatives with tumour outside the central region | 97 | 0.608 |
| fresh test split | TACT (full) | positives | 16,377 | 0.863 |
| fresh test split | DANN (Phikon-v2) | negatives from tumour slides, no tumour in patch | 16,294 | 0.151 |
| fresh test split | DANN (Phikon-v2) | negatives with tumour outside the central region | 97 | 0.629 |
| fresh test split | DANN (Phikon-v2) | positives | 16,377 | 0.763 |
| fresh test split | Control: DANN-seeded self-training (Phikon-v2) | negatives from tumour slides, no tumour in patch | 16,294 | 0.224 |
| fresh test split | Control: DANN-seeded self-training (Phikon-v2) | negatives with tumour outside the central region | 97 | 0.722 |
| fresh test split | Control: DANN-seeded self-training (Phikon-v2) | positives | 16,377 | 0.890 |

# Table S7. Repeated validation draws

Provided as a separate file (Table_S7_repeated_draws.csv): for each budget (25, 50, 100, 200, 500), draw (20 per budget, 100 overall) and method, the AUROC on the drawn labels, the evaluation-pool AUROC and the selected setting. The second revision added two variants to complete the 2 × 2 design of DANN-seeded retraining (one or two views, with or without the text anchor): C2, DANN-seeded two-view retraining without text, and the dual anchor with single-view retraining. They were obtained by re-running the same 100 draws (same seeds, same frozen components); every row of the first revision was reproduced exactly. The drawn indices (repeated_draw_indices.json) and the composition of each draw (class counts, overlap with the original 500-patch fold, cross-validation folds of the reference; repeated_draws_meta.csv) are in the repository. Summary in Table 8 and Figure 7 of the manuscript; per-draw contrasts of the 2 × 2 design in Table S10.

# Table S8. Confusion matrices at the validation threshold (Youden point)

TP, FN, FP, TN: true positives, false negatives, false positives, true negatives. PPV and NPV: positive and negative predictive value (prevalence about 50% in both sets). The reference is trained on the 500 validation labels and thresholded on the same labels.

| Set | Method | TP | FN | FP | TN | Sensitivity | Specificity | PPV | NPV |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| evaluation pool | TACT | 8,858 | 1,209 | 1,962 | 7,971 | 0.880 | 0.802 | 0.819 | 0.868 |
| evaluation pool | DANN (Phikon-v2) | 8,347 | 1,720 | 1,840 | 8,093 | 0.829 | 0.815 | 0.819 | 0.825 |
| evaluation pool | C2: DANN-seeded, no text | 8,803 | 1,264 | 1,897 | 8,036 | 0.874 | 0.809 | 0.823 | 0.864 |
| evaluation pool | PLIP zero-shot | 7,068 | 2,999 | 2,361 | 7,572 | 0.702 | 0.762 | 0.750 | 0.716 |
| evaluation pool | Reference: trained on 500 target labels (Phikon-v2) | 9,035 | 1,032 | 872 | 9,061 | 0.897 | 0.912 | 0.912 | 0.898 |
| fresh test split | TACT | 14,136 | 2,241 | 2,692 | 13,699 | 0.863 | 0.836 | 0.840 | 0.859 |
| fresh test split | DANN (Phikon-v2) | 12,503 | 3,874 | 2,526 | 13,865 | 0.763 | 0.846 | 0.832 | 0.782 |
| fresh test split | C2: DANN-seeded, no text | 13,958 | 2,419 | 2,530 | 13,861 | 0.852 | 0.846 | 0.847 | 0.851 |
| fresh test split | PLIP zero-shot | 11,334 | 5,043 | 3,683 | 12,708 | 0.692 | 0.775 | 0.755 | 0.716 |
| fresh test split | Reference: trained on 500 target labels (Phikon-v2) | 12,978 | 3,399 | 979 | 15,412 | 0.792 | 0.940 | 0.930 | 0.819 |

# Table S9. Overlap checks between the PatchCamelyon sets

Slide identifiers are those of the PatchCamelyon metadata. Pixel-level identity was tested by MD5 hashes of the raw 96 × 96 × 3 patch arrays. Full lists: manifests/slide_overlap_check.json and manifests/patch_overlap_check.json in the repository.

| Check | Adaptation pool vs evaluation pool | Adaptation pool vs fresh split | Evaluation pool vs fresh split |
|:--|--:|--:|--:|
| Slides (108 / 108 / 129) shared | 0 | 0 | 0 |
| Pixel-identical patches shared | 0 | 4 | 0 |

The four identical patches all come from CAMELYON16 test slide 049, which duplicates training slide tumour 036 (381 unlabelled adaptation-pool patches, none in the 500-patch validation fold; no evaluation-pool patch). Sensitivity of the fresh results to excluding all 443 fresh patches of test slide 049:

| Model | Fresh AUROC, complete split | Without test slide 049 |
|:--|--:|--:|
| TACT | 0.9219 | 0.9224 |
| DANN (Phikon-v2) | 0.8857 | 0.8864 |
| C1: DANN-seeded self-training | 0.9149 | 0.9155 |
| C2: DANN-seeded two-view retraining, no text | 0.9198 | 0.9203 |
| Reference: trained on the 500 validation labels | 0.9403 | 0.9400 |

Within each set, PatchCamelyon contains pixel-identical repeated patches: 877 extra copies in the evaluation pool (4.4%), 1,763 in the adaptation pool (8.8%) and 3,385 in the fresh split (10.3%). They were left unchanged.

# Table S10. Per-draw contrasts of the 2 × 2 repeated-draw design

Differences in evaluation-pool AUROC computed within each draw (same drawn labels for both variants), summarised over the 20 draws of each budget (reference with the scaler fitted within cross-validation folds, Table S12): mean ± standard deviation [minimum, maximum] (number of draws with a positive difference). These contrasts are descriptive; the draws share one set of DANN runs and are scored on the evaluation pool.

| Contrast | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|:--|--:|--:|--:|--:|--:|
| Text anchor, two views: TACT − C2 | +0.020 ± 0.052 [-0.111, +0.113] (13/20) | +0.013 ± 0.030 [-0.032, +0.083] (15/20) | +0.031 ± 0.034 [-0.007, +0.124] (16/20) | +0.014 ± 0.021 [-0.030, +0.059] (15/20) | +0.019 ± 0.024 [-0.005, +0.064] (15/20) |
| Text anchor, one view: dual-anchor single-view − C1 | +0.026 ± 0.049 [-0.114, +0.106] (15/20) | +0.022 ± 0.027 [-0.022, +0.081] (16/20) | +0.041 ± 0.028 [+0.001, +0.103] (20/20) | +0.025 ± 0.022 [-0.027, +0.064] (19/20) | +0.029 ± 0.020 [+0.003, +0.065] (20/20) |
| Second view, with text: TACT − dual-anchor single-view | -0.002 ± 0.006 [-0.014, +0.009] (8/20) | -0.003 ± 0.005 [-0.013, +0.007] (5/20) | -0.003 ± 0.003 [-0.008, +0.003] (5/20) | -0.003 ± 0.001 [-0.006, +0.000] (1/20) | -0.002 ± 0.002 [-0.006, +0.001] (2/20) |
| Second view, no text: C2 − C1 | +0.004 ± 0.009 [-0.010, +0.023] (11/20) | +0.006 ± 0.009 [-0.006, +0.030] (15/20) | +0.007 ± 0.011 [-0.025, +0.026] (18/20) | +0.008 ± 0.006 [+0.001, +0.019] (20/20) | +0.007 ± 0.007 [-0.002, +0.019] (18/20) |
| TACT − C1 | +0.024 ± 0.051 [-0.113, +0.113] (15/20) | +0.019 ± 0.028 [-0.029, +0.082] (16/20) | +0.039 ± 0.028 [-0.004, +0.099] (18/20) | +0.023 ± 0.021 [-0.027, +0.062] (18/20) | +0.026 ± 0.021 [-0.001, +0.063] (18/20) |
| Logistic regression on the n labels − TACT | -0.005 ± 0.074 [-0.157, +0.164] (8/20) | +0.033 ± 0.020 [-0.009, +0.083] (19/20) | +0.047 ± 0.020 [+0.009, +0.092] (20/20) | +0.051 ± 0.011 [+0.034, +0.082] (20/20) | +0.054 ± 0.007 [+0.044, +0.066] (20/20) |

Standard deviation of evaluation-pool AUROC across the 20 draws:

| Variant | n = 25 | n = 50 | n = 100 | n = 200 | n = 500 |
|:--|--:|--:|--:|--:|--:|
| TACT (text anchor, two views) | 0.039 | 0.023 | 0.018 | 0.009 | 0.007 |
| Dual anchor, single-view retraining (text anchor, one view) | 0.040 | 0.024 | 0.018 | 0.009 | 0.008 |
| C2 (no text, two views) | 0.054 | 0.037 | 0.045 | 0.024 | 0.030 |
| C1 (no text, one view) | 0.052 | 0.034 | 0.039 | 0.024 | 0.027 |
| DANN (Phikon-v2) | 0.041 | 0.027 | 0.032 | 0.017 | 0.019 |

# Table S11. Fresh confirmation without CAMELYON16 test slide 049, all methods

Complete split: 32,768 patches, 129 slides. Without test slide 049 (duplicate of adaptation-pool slide tumour 036): 32,325 patches (16,108 metastatic), 128 slides. Same frozen models, validation thresholds and slide-cluster bootstrap (B = 2,000). Δ: TACT minus the method, paired, without slide 049; *p*: unadjusted, Holm-adjusted within its family in brackets. Full results: results/revision3/fresh_overlap_excluded_*.csv in the repository.

| Method | AUROC, complete | AUROC without slide 049 | BA without slide 049 | Δ without slide 049 [95% CI] | *p* (Holm) |
|:--|--:|--:|--:|:--|:--|
| TACT (full) | 0.9219 | 0.9224 | 0.850 | — | — |
| Direct transfer (Phikon-v2) | 0.6440 | 0.6425 | 0.621 | 0.280 [0.234, 0.331] | 0.001 (0.013) |
| Direct transfer (PLIP) | 0.5481 | 0.5490 | 0.606 | 0.373 [0.331, 0.420] | 0.001 (0.013) |
| Target standardisation (Phikon-v2) | 0.6219 | 0.6203 | 0.606 | 0.302 [0.254, 0.355] | 0.001 (0.013) |
| Target standardisation (PLIP) | 0.6188 | 0.6198 | 0.618 | 0.303 [0.260, 0.350] | 0.001 (0.013) |
| CORAL (Phikon-v2) | 0.6675 | 0.6658 | 0.622 | 0.257 [0.208, 0.313] | 0.001 (0.013) |
| CORAL (PLIP) | 0.6406 | 0.6411 | 0.558 | 0.281 [0.239, 0.329] | 0.001 (0.013) |
| Self-training (Phikon-v2) | 0.5592 | 0.5587 | 0.544 | 0.364 [0.306, 0.425] | 0.001 (0.013) |
| Self-training (PLIP) | 0.6359 | 0.6368 | 0.622 | 0.286 [0.238, 0.337] | 0.001 (0.013) |
| DANN (Phikon-v2) | 0.8857 | 0.8864 | 0.806 | 0.036 [0.018, 0.056] | 0.001 (0.013) |
| DANN (PLIP) | 0.8365 | 0.8370 | 0.768 | 0.085 [0.063, 0.111] | 0.001 (0.013) |
| SHOT-IM (Phikon-v2) | 0.6126 | 0.6107 | 0.593 | 0.312 [0.263, 0.361] | 0.001 (0.013) |
| SHOT-IM (PLIP) | 0.5717 | 0.5738 | 0.633 | 0.349 [0.308, 0.392] | 0.001 (0.013) |
| PLIP zero-shot | 0.8090 | 0.8094 | 0.734 | 0.113 [0.083, 0.144] | 0.001 (0.013) |
| Reference: LR on the 500 validation labels (Phikon-v2) | 0.9403 | 0.9400 | 0.865 | — | — |
| Reference: LR on the 500 validation labels (PLIP) | 0.9259 | 0.9260 | 0.850 | — | — |
| Text anchor (PLIP prompts) | 0.8090 | 0.8094 | 0.734 | 0.113 [0.083, 0.144] | 0.001 (0.014) |
| Oral-refined text anchor | 0.8337 | 0.8346 | 0.760 | 0.088 [0.066, 0.110] | 0.001 (0.014) |
| Dual anchor (refined text + DANN), no iteration | 0.9005 | 0.9010 | 0.812 | 0.021 [0.015, 0.029] | 0.001 (0.014) |
| Co-training from the unrefined text anchor only | 0.8713 | 0.8718 | 0.794 | 0.051 [0.034, 0.068] | 0.001 (0.014) |
| Co-training from the refined text anchor only | 0.8823 | 0.8829 | 0.810 | 0.039 [0.024, 0.056] | 0.001 (0.014) |
| Dual anchor, single-view co-training (Phikon-v2) | 0.9230 | 0.9234 | 0.841 | −0.001 [−0.004, 0.002] | 0.541 (1.000) |
| TACT: Phikon-v2 student alone | 0.9263 | 0.9266 | 0.852 | −0.004 [−0.010, 0.001] | 0.140 (0.840) |
| TACT: PLIP student alone | 0.9126 | 0.9133 | 0.839 | 0.009 [0.004, 0.014] | 0.001 (0.014) |
| Control: DANN-seeded self-training (Phikon-v2) | 0.9149 | 0.9155 | 0.832 | 0.007 [−0.007, 0.021] | 0.280 (1.000) |
| Control: DANN-seeded self-training, student alone | 0.9269 | 0.9275 | 0.852 | −0.005 [−0.015, 0.004] | 0.321 (1.000) |
| Control: DANN-seeded two-view training, no text | 0.9198 | 0.9203 | 0.849 | 0.002 [−0.009, 0.014] | 0.691 (1.000) |
| Ensemble: unrefined text + DANN, no iteration | 0.8947 | 0.8949 | 0.819 | 0.027 [0.016, 0.040] | 0.001 (0.014) |
| Control: unrefined text + DANN, TACT procedure | 0.9171 | 0.9174 | 0.847 | 0.005 [−0.001, 0.011] | 0.093 (0.651) |
| Control: unrefined text + DANN, single view (Phikon-v2) | 0.9173 | 0.9175 | 0.845 | 0.005 [−0.002, 0.013] | 0.218 (1.000) |

Reference (Phikon−v2) minus TACT without slide 049: 0.018 [−0.010, 0.041], unadjusted *p* = 0.181.

# Table S12. Reference cross-validation with the scaler fitted within folds

Revisions 1–2 standardised the labelled patches once and then chose C by stratified k-fold cross-validation. The corrected procedure fits a StandardScaler + LogisticRegression pipeline within each training fold (same folds, no shuffling). The final model is fitted on all labelled patches in both cases.

| Analysis | C, original procedure | C, corrected | Evaluation AUROC (corrected) | Fresh AUROC (corrected) |
|:--|--:|--:|--:|--:|
| Main fold, Phikon-v2 | 0.01 | 0.01 | 0.9591 | 0.9403 |
| Main fold, PLIP | 0.1 | 0.1 | 0.9345 | 0.9259 |

Repeated draws (Phikon-v2):

| Budget | Draws with changed C | Mean evaluation AUROC, original | Mean evaluation AUROC, corrected |
|--:|--:|--:|--:|
| 25 | 3 of 20 | 0.8634 | 0.8642 |
| 50 | 5 of 20 | 0.9218 | 0.9209 |
| 100 | 1 of 20 | 0.9478 | 0.9477 |
| 200 | 1 of 20 | 0.9597 | 0.9596 |
| 500 | 2 of 20 | 0.9641 | 0.9641 |

# File S1. Reviewer repository

https://github.com/sumon39cst/TACT-oral-to-lymph-node (git tag revision-4 identifies the exact version behind this revision; revision-3 and revision-2 those behind the two previous revisions) contains: all analysis code (study, first and second revision, and the upstream feature-extraction scripts); patch manifests of the three PatchCamelyon sets with slide identifiers and labels; the validation-fold indices; the slide- and pixel-level overlap checks (Table S9); the indices, composition and results of all 100 repeated draws (Tables S7 and S10); per-patch scores of every method and variant on every set with the validation thresholds; the overlap-excluded confirmation and the corrected reference (results/revision3); all result tables; and the supplementary tables. Images and embeddings are not redistributed; all datasets are public.

# File S2. Fresh-split analysis plan and frozen configuration

The dated analysis plan (analysis_plan_2026-11-02.md) and a frozen-configuration record (frozen_configuration.json) are in the folder fresh_confirmation of the repository. The record lists the selected settings and validation thresholds of every method, the SHA-256 hash and modification time of every analysis script, the hash of the validation-fold indices, and the creation times of the plan (15:30), of the fresh-split features (16:00–16:21) and of the scored results (16:28) on 2 November 2026.
