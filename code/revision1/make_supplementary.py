"""Builds TACT_supplementary_revised.md (Tables S1-S7) and the CSV supplements from the revision results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import rcfg
from common import target_val

R = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_1")
T = R / "results" / "tables"
OLD = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\TACT_supplementary.md").read_text(encoding="utf-8")
s1 = OLD[OLD.index("# Table S1"):OLD.index("# Table S2")].replace("# Table S1. Nuclear-graph design under the zero-label protocol",
                                                                  "# Table S1. Nuclear-graph design under the zero-label protocol (step 1 of Table 3)")

sel = pd.read_csv(T / "selected_settings.csv")
space = {"Direct transfer": "C ∈ {0.001, 0.01, 0.1, 1}", "Target standardisation": "C ∈ {0.001, 0.01, 0.1, 1}",
         "CORAL": "ε ∈ {0.1, 1, 10} × C", "Self-training": "C × fraction {0.1, 0.2, 0.3} × rounds {1, 2, 3}",
         "DANN": "epoch 1–30 per seed, 3 seeds", "SHOT-IM": "adaptation epoch 0–15 per seed (0 = source model), 3 seeds",
         "PLIP zero-shot": "5 prompt pairs or their ensemble", "Text anchor": "6 prompt choices × centring",
         "Oral-refined": "6 prompt choices × centring × λ ∈ {0.01, 0.1, 1, 10}",
         "retrain": "f₀ ∈ {0.1, 0.2, 0.3} × rounds {1, 2, 3} × C ∈ {0.001, 0.01, 0.1}"}


def sp(m):
    for k, v in space.items():
        if m.startswith(k):
            return v
    if m.startswith("Reference"):
        return "C ∈ {0.001, 0.01, 0.1, 1} by 5-fold CV on the 500 labels"
    if "ensemble" in m.lower() or "no iteration" in m:
        return "none (mean of z-scores)"
    if "student" in m:
        return "inherits the run above"
    return space["retrain"]


rows = ["| Method | Search space | Selected | Validation AUROC |", "|:--|:--|:--|--:|"]
for _, r in sel.iterrows():
    v = "—" if np.isnan(r.val_auroc) else f"{r.val_auroc:.3f}"
    rows.append(f"| {r.method} | {sp(r.method)} | {str(r.setting).replace('|', ' / ')} | {v} |")
s2 = ("# Table S2. Settings searched and selected on the 500-patch validation fold (revised pipeline)\n\n"
      "Prompt pairs are numbered 1–5 as in Section 3.4 (\"pair k\" in the table is pair k + 1 in the text). "
      "DANN epochs are 1-based; SHOT-IM adaptation epoch 0 is the source model.\n\n" + "\n".join(rows) + "\n")

# Table S3: configuration-level validation log of TACT (anchors + retraining grid)
V, yV, _ = target_val()
z = np.load(R / "results" / "components" / "plip_anchors.npz")
alog = pd.DataFrame(dict(stage="anchor", setting=[str(n) for n in z["names"]],
                         val_auroc=[roc_auc_score(yV, s[V]) for s in z["s"]]))
glog = pd.read_csv(T / "tact_cotraining_grid_validation.csv").assign(stage="retraining from the dual anchor")
log = pd.concat([alog, glog[["stage", "setting", "val_auroc"]]])
log.to_csv(R / "Table_S3_tact_validation_log.csv", index=False)
s3 = ("# Table S3. Configuration-level validation log of TACT\n\n"
      f"Provided as a separate file (Table_S3_tact_validation_log.csv, {len(log)} rows): every anchor candidate "
      "(text only and oral-refined, with and without centring) and every retraining setting from the dual anchor, with "
      "its validation AUROC. This is a configuration-level log of the final pipeline, not a chronological audit trail; "
      "the development chronology is Table 3 of the manuscript.\n")

c = pd.read_csv(T / "audit_centring.csv")
c["prompt"] = [f"pair {int(p.split()[1]) + 1}" if p.startswith("pair") else p for p in c.prompt]
s4 = ("# Table S4. Centring check (validation AUROC of the text-only score)\n\n"
      "| Prompt choice | Raw embeddings | Mean subtracted | Mean subtracted, then re-normalised |\n|:--|--:|--:|--:|\n" +
      "\n".join(f"| {r.prompt} | {r.raw:.4f} | {r.mean_subtracted:.4f} | {r.mean_subtracted_then_renormalised:.4f} |"
                for _, r in c.iterrows()) + "\n")

a = json.loads((T / "audit_source.json").read_text())
mix = pd.read_csv(T / "audit_collection_class_mix.csv", index_col=0)
d = a["dedup_sensitivity"]
s5 = f"""# Table S5. Source-data audits

| Quantity | Value |
|:--|--:|
| Oral training images | {a['oral_training_images']:,} |
| Near-duplicate pairs within the training folders (hash distance ≤ 6 and cosine ≥ 0.90) | {a['near_duplicate_pairs_in_training']:,} |
| Images involved | {a['images_involved']:,} |
| Pairs with identical hash | {a['exact_hash_pairs']} |
| Pairs across collections | {a['cross_collection_pairs']} |
| Pairs with conflicting labels | {a['pairs_with_conflicting_labels']} |
| Images removed for the deduplication sensitivity analysis | {a['images_removed_for_dedup']} |
| Malignant share in DS1 / DS2 / DS3 training folders | {mix.loc['ds1', 'malignant']:.3f} / {mix.loc['ds2', 'malignant']:.3f} / {mix.loc['ds3', 'malignant']:.3f} |
| Collection predicted from Phikon-v2 features (accuracy, oral validation folder) | {a['collection_accuracy_on_oral_validation']:.3f} |
| AUROC of the collection class prior alone (oral validation folder) | {a['auroc_collection_prior_only_oral_validation']:.3f} |
| Oral classifier AUROC, pooled / DS1 / DS2 / DS3 (oral validation folder) | {a['oral_classifier_auroc_oral_validation_pooled']:.3f} / {a['oral_classifier_auroc_oral_validation_ds1']:.3f} / {a['oral_classifier_auroc_oral_validation_ds2']:.3f} / {a['oral_classifier_auroc_oral_validation_ds3']:.3f} |
| Lymph node evaluation pool assigned to DS1 / DS2 / DS3 | {a['lymph_node_eval_share_assigned_ds1']:.3f} / {a['lymph_node_eval_share_assigned_ds2']:.3f} / {a['lymph_node_eval_share_assigned_ds3']:.3f} |
| AUROC for metastasis of P(DS1) / P(DS2) / P(DS3) | {a['lymph_node_eval_auroc_of_p(ds1)']:.3f} / {a['lymph_node_eval_auroc_of_p(ds2)']:.3f} / {a['lymph_node_eval_auroc_of_p(ds3)']:.3f} |

Deduplication sensitivity (settings as selected in the main analysis; DANN epochs re-chosen per seed on the validation fold: {', '.join(map(str, d['dedup_dann_epochs']))}):

| Model | Validation AUROC | Evaluation AUROC (main → deduplicated) | Fresh AUROC (main → deduplicated) |
|:--|--:|:--|:--|
| DANN (Phikon-v2) | {d['DANN (Phikon-v2), deduplicated oral data']['val_auroc']:.3f} | 0.897 → {d['DANN (Phikon-v2), deduplicated oral data']['eval_auroc']:.3f} | 0.886 → {d['DANN (Phikon-v2), deduplicated oral data']['fresh_auroc']:.3f} |
| TACT | {d['TACT (full), deduplicated oral data']['val_auroc']:.3f} | 0.920 → {d['TACT (full), deduplicated oral data']['eval_auroc']:.3f} | 0.922 → {d['TACT (full), deduplicated oral data']['fresh_auroc']:.3f} |
"""

e = pd.read_csv(T / "audit_errors.csv").dropna()
s6 = ("# Table S6. Share of patches called positive at the validation threshold, by patch type\n\n"
      "The fresh split's metadata do not distinguish normal from tumour slides, so its negatives without tumour form one "
      "group.\n\n| Set | Method | Patch type | n | Called positive |\n|:--|:--|:--|--:|--:|\n" +
      "\n".join(f"| {r.set} | {r.method} | {r.group} | {r.n:,} | {r.called_positive:.3f} |" for _, r in e.iterrows()) + "\n")

s7 = ("# Table S7. Repeated validation draws\n\n"
      "Provided as a separate file (Table_S7_repeated_draws.csv): for each budget (25, 50, 100, 200, 500), draw (20 each) "
      "and method, the AUROC on the drawn labels, the evaluation-pool AUROC and the selected setting. Summary in Table 7 "
      "of the manuscript.\n")
pd.read_csv(T / "repeated_draws.csv").to_csv(R / "Table_S7_repeated_draws.csv", index=False)

cm = pd.read_csv(T / "confusion_matrices.csv")
s8 = ("# Table S8. Confusion matrices at the validation threshold (Youden point)\n\n"
      "TP, FN, FP, TN: true positives, false negatives, false positives, true negatives. PPV and NPV: positive and "
      "negative predictive value (prevalence about 50% in both sets). The reference is trained on the 500 validation "
      "labels and thresholded on the same labels.\n\n"
      "| Set | Method | TP | FN | FP | TN | Sensitivity | Specificity | PPV | NPV |\n"
      "|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|\n" +
      "\n".join(f"| {r.set} | {r.method} | {r.TP:,} | {r.FN:,} | {r.FP:,} | {r.TN:,} | {r.sensitivity:.3f} | "
                f"{r.specificity:.3f} | {r.PPV:.3f} | {r.NPV:.3f} |" for _, r in cm.iterrows()) + "\n")

head = ('---\ntitle: "Supplementary Materials: Transferring Oral Cancer Histopathology Models to Lymph Node '
        'Metastasis Detection: A Controlled Evaluation of Text-Anchored Co-Training and Target-Pool Retraining"'
        '\n---\n\n')
(R / "TACT_supplementary_revised.md").write_text(head + "\n".join([s1, s2, s3, s4, s5, s6, s7, s8]), encoding="utf-8")
print("written", len(log), "log rows")
