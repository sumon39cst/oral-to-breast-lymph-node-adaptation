"""Second revision, comment 6: assemble the reviewer repository (pushed to GitHub as TACT-oral-to-lymph-node).

Contents: all analysis code, split manifests with slide identifiers and the overlap checks, the indices and results of
all repeated draws, the dated fresh-split analysis plan with a frozen-configuration record, per-patch scores of every
method on every set with the validation thresholds, all result tables and the supplementary tables.
Images and embeddings are not redistributed (public datasets; see README)."""
import gzip
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"E:\JOURNAL WORK MDPI\second paper")
R1, R2 = ROOT / "paper" / "revised_1", ROOT / "paper" / "revised_2"
FIRST = Path(r"E:\JOURNAL WORK MDPI\cancer_Cross-Domain")
REPO = R2 / "repository"
sys.path.insert(0, str(R1 / "code"))
import rcfg  # noqa: E402
from common import target_val  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mtime(p):
    return datetime.fromtimestamp(Path(p).stat().st_mtime).isoformat(timespec="seconds")


def copy_py(src, dst, pattern=("*.py", "*.sh", "*.ps1")):
    dst.mkdir(parents=True, exist_ok=True)
    for pat in pattern:
        for f in sorted(Path(src).glob(pat)):
            shutil.copy2(f, dst / f.name)


def main():
    if (REPO / ".git").exists():
        for p in REPO.iterdir():                     # refresh contents, keep the git history
            if p.name != ".git":
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    else:
        shutil.rmtree(REPO, ignore_errors=True)
        REPO.mkdir(parents=True)

    # ------------------------------------------------------------------ code
    copy_py(ROOT / "code", REPO / "code" / "study")
    copy_py(R1 / "code", REPO / "code" / "revision1")
    copy_py(R2 / "code", REPO / "code" / "revision2")
    up = REPO / "code" / "upstream_feature_extraction"
    up.mkdir(parents=True)
    for f in ("config.py", "prepare_data.py", "extract_features.py", "plip_zero_shot.py", "models.py", "metrics.py",
              "requirements.txt"):
        if (FIRST / "code" / f).exists():
            shutil.copy2(FIRST / "code" / f, up / f)

    # ------------------------------------------------------------------ manifests
    M = REPO / "manifests"
    M.mkdir()
    a = pd.read_csv(str(rcfg.cfg.PCAM["adapt"]) + "_index.csv")
    e = pd.read_csv(str(rcfg.cfg.PCAM["test"]) + "_index.csv")
    f = pd.read_csv(rcfg.FRESH / "fresh_index.csv")
    v0, _, pool = target_val()
    a.insert(0, "row", np.arange(len(a)))
    a["in_validation_fold"] = np.isin(a.row, v0)
    a.rename(columns={"pcam_index": "pcam_train_index", "wsi": "slide"}).to_csv(M / "adaptation_pool.csv", index=False)
    e.insert(0, "row", np.arange(len(e)))
    e.rename(columns={"pcam_index": "pcam_train_index", "wsi": "slide"}).to_csv(M / "evaluation_pool.csv", index=False)
    f.insert(0, "pcam_test_index", np.arange(len(f)))
    f.rename(columns={"wsi": "slide"}).to_csv(M / "fresh_split.csv", index=False)
    pd.DataFrame({"adaptation_row": np.sort(v0)}).to_csv(M / "validation_fold_indices.csv", index=False)
    sa, se, sf = set(a.wsi), set(e.wsi), set(f.slide if "slide" in f else f.wsi)
    overlap = dict(slides=dict(adaptation=len(sa), evaluation=len(se), fresh=len(sf)),
                   shared_slides=dict(adaptation_evaluation=sorted(sa & se), adaptation_fresh=sorted(sa & sf),
                                      evaluation_fresh=sorted(se & sf)),
                   shared_pcam_train_indices_adaptation_evaluation=int(len(set(a.pcam_index) & set(e.pcam_index))))
    (M / "slide_overlap_check.json").write_text(json.dumps(overlap, indent=1))
    shutil.copy2(R2 / "results" / "patch_overlap_check.json", M / "patch_overlap_check.json")
    shutil.copy2(R2 / "results" / "repeated_draws_indices.json", M / "repeated_draw_indices.json")
    shutil.copy2(R2 / "results" / "repeated_draws_meta.csv", M / "repeated_draws_meta.csv")

    # ------------------------------------------------------------------ plan and frozen configuration
    P = REPO / "fresh_confirmation"
    P.mkdir()
    shutil.copy2(R1 / "PREREGISTRATION_fresh_set.md", P / "analysis_plan_2026-11-02.md")
    analysis = ["protocol.py", "rcfg.py", "r0_fresh.py", "r0_fresh_plip.py", "r1_components.py", "r2_select_main.py",
                "r3_evaluate.py", "r4_repeated_draws.py", "r5_audits.py"]
    frozen = dict(
        note=("Record of the configuration frozen before the fresh split was scored. File times are local "
              "modification times on the analysis workstation; hashes are of the files as deposited."),
        analysis_plan=dict(file="analysis_plan_2026-11-02.md", modified=mtime(R1 / "PREREGISTRATION_fresh_set.md")),
        fresh_split_feature_files={p.name: mtime(p) for p in sorted(rcfg.FRESH.glob("fresh_*.npy"))},
        fresh_split_scored=mtime(R1 / "results" / "tables" / "paired_tests.csv"),
        analysis_code={n: dict(sha256=sha(R1 / "code" / n), modified=mtime(R1 / "code" / n)) for n in analysis},
        validation_fold=dict(seed=2026, size=int(len(v0)), sha256_of_sorted_indices=hashlib.sha256(
            np.sort(v0).astype(np.int64).tobytes()).hexdigest()),
        selected_settings=pd.read_csv(R1 / "results" / "tables" / "selected_settings.csv").to_dict("records"),
        thresholds=json.loads((R1 / "results" / "predictions" / "main_thresholds.json").read_text()))
    (P / "frozen_configuration.json").write_text(json.dumps(frozen, indent=1))

    # ------------------------------------------------------------------ predictions
    D = REPO / "predictions"
    D.mkdir()
    z = np.load(R1 / "results" / "predictions" / "main_scores.npz")
    names, S = list(z["names"]), z["s"]
    sets = (("adaptation_pool", slice(0, 20000), a.label.to_numpy()), ("evaluation_pool", slice(20000, 40000),
            e.label.to_numpy()), ("fresh_split", slice(40000, None), f.label.to_numpy()))
    for tag, sl, y in sets:
        df = pd.DataFrame({"row": np.arange(len(y)), "label": y})
        for n, s in zip(names, S):
            df[n] = np.round(s[sl], 6)
        with gzip.open(D / f"scores_{tag}.csv.gz", "wt", encoding="utf-8") as fh:
            df.to_csv(fh, index=False)
    shutil.copy2(R1 / "results" / "predictions" / "main_thresholds.json", D / "validation_thresholds.json")

    # ------------------------------------------------------------------ results and supplementary tables
    T = REPO / "results"
    shutil.copytree(R1 / "results" / "tables", T / "revision1_tables")
    T2 = T / "revision2"
    T2.mkdir()
    for p in (R2 / "results").glob("*.csv"):
        shutil.copy2(p, T2 / p.name)
    for p in (R2 / "results").glob("*.json"):
        if p.name != "repeated_draws_indices.json":
            shutil.copy2(p, T2 / p.name)
    S_ = REPO / "supplementary"
    S_.mkdir()
    for p in list(R2.glob("Table_S*.csv")) + [R2 / "TACT_supplementary_revised2.md"]:
        if p.exists():
            shutil.copy2(p, S_ / p.name)

    (REPO / ".gitignore").write_text("__pycache__/\n*.pyc\n")
    (REPO / "README.md").write_text(README, encoding="utf-8")
    n = sum(1 for p in REPO.rglob("*") if p.is_file() and ".git" not in p.parts)
    size = sum(p.stat().st_size for p in REPO.rglob("*") if p.is_file() and ".git" not in p.parts)
    print(n, "files", round(size / 1e6, 1), "MB")


README = """# TACT: oral-to-lymph-node transfer — code, splits and predictions

Reviewer repository for the manuscript *"Transferring Oral Cancer Histopathology Models to Lymph Node Metastasis
Detection: A Controlled Evaluation of Text-Anchored Co-Training and Target-Pool Retraining"*.

## Contents

| Folder | What it holds |
|:--|:--|
| `code/study` | Feature caching, comparators and the original TACT implementation |
| `code/revision1` | Revised pipeline: components (`r1`), selection (`r2`, `protocol.py`), evaluation and bootstrap statistics (`r3`), repeated draws (`r4`), audits (`r5`), figures; `run_all.sh` runs everything |
| `code/revision2` | Second revision: 2 x 2 repeated-draw analysis (`r8`), Figure 2 with the corrected objective (`r7`), this repository (`r10`) |
| `code/upstream_feature_extraction` | Image preparation and Phikon-v2 / PLIP embedding scripts from the earlier study |
| `manifests` | Patch lists of the adaptation pool, evaluation pool and fresh split with slide identifiers and labels; validation-fold indices; slide- and pixel-level overlap checks; indices and composition of all 100 repeated draws |
| `fresh_confirmation` | Dated analysis plan and the frozen configuration (selected settings, thresholds, code hashes and file times) |
| `predictions` | Per-patch scores of all 30 methods and variants on all three sets (raw scores; the validation thresholds are in `validation_thresholds.json`) |
| `results` | Every result table of revision 1 and the new tables of revision 2 |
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
"""

if __name__ == "__main__":
    main()
