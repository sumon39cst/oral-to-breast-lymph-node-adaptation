"""Third revision, comment 5: refresh the reviewer repository (a clone of the revision-2 repository in
revised_3/repository) with the revision-3 code, results and supplementary tables. Tagging and pushing are done
with git afterwards; the tag identifies the exact version behind the manuscript."""
import importlib.util
import shutil
from pathlib import Path

R2 = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_2")
R3 = Path(r"E:\JOURNAL WORK MDPI\second paper\paper\revised_3")

spec = importlib.util.spec_from_file_location("r10", R2 / "code" / "r10_build_repository.py")
r10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r10)
r10.REPO = R3 / "repository"
r10.main()                                   # rebuilds code/study, revision1, revision2, manifests, predictions, ...

REPO = r10.REPO
r10.copy_py(R3 / "code", REPO / "code" / "revision3")
(REPO / "code" / "revision3" / "_ms_before_r14.md").unlink(missing_ok=True)
T3 = REPO / "results" / "revision3"
T3.mkdir(parents=True, exist_ok=True)
for p in list((R3 / "results").glob("*.csv")) + list((R3 / "results").glob("*.json")):
    shutil.copy2(p, T3 / p.name)
S = REPO / "supplementary"                    # supplementary tables of the third revision replace those of the second
shutil.rmtree(S)
S.mkdir()
for p in [R3 / "Table_S3_tact_validation_log.csv", R3 / "Table_S7_repeated_draws.csv", R3 / "TACT_supplementary_revised3.md"]:
    shutil.copy2(p, S / p.name)

readme = (REPO / "README.md").read_text(encoding="utf-8")
readme = readme.replace(
    "| `code/revision2` |",
    "| `code/revision3` | Third revision: fresh confirmation without the duplicated slide 049 (`r11`), reference "
    "cross-validation with the scaler fitted within folds (`r12`, `r13`), text edits (`r14`), this update (`r15`) |\n"
    "| `code/revision2` |")
readme = readme.replace(
    "| `results` | Every result table of revision 1 and the new tables of revision 2 |",
    "| `results` | Every result table of revision 1 and the new tables of revisions 2 and 3 (`results/revision3`: "
    "overlap-excluded confirmation, corrected reference, repeated draws with the corrected reference) |")
readme += """
## Version

The manuscript's third revision refers to the git tag `revision-3` of this repository. Results in
`results/revision3` supersede the reference rows of `results/revision2` (the reference's cross-validation now fits
the scaler within each fold; all other values are unchanged).
"""
(REPO / "README.md").write_text(readme, encoding="utf-8")
print("repository updated")
