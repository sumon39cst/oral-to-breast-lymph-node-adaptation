# Analysis plan for the fresh confirmation set (written before any fresh-set result was computed)

Date: 2026-11-02 (written before r0_fresh.py had produced fresh-set features; no fresh-set label or score had been read).

Fresh set: official PatchCamelyon test split (Zenodo record 2546921), 32,768 patches from CAMELYON16 slides
that contribute to neither the adaptation pool nor the evaluation pool. Labels are read only by r3_evaluate.py.

Frozen before scoring: all code in revised_1/code; settings selected on the original 500-patch validation fold
(seed 2026); thresholds from that fold. Nothing is re-selected after the fresh set is scored.

Framing decided before scoring (author decision, 2026-11-02): the paper reports TACT as the evaluated pipeline,
and its main claim is about what drives the gain (target-pool retraining seeded by a domain-adversarial oral
teacher), not about the text components.

Confirmatory questions on the fresh set (paired slide-cluster bootstrap, B = 2000):
1. Does TACT (full) exceed DANN (Phikon-v2)?  (replicates the main evaluation-pool comparison)
2. Is TACT (full) different from DANN-seeded self-training (Phikon-v2) and from DANN-seeded two-view training
   without text?  (tests whether the text components add anything beyond target-pool retraining)
3. Does the 500-label logistic-regression reference exceed TACT?

All other fresh-set comparisons are descriptive.
