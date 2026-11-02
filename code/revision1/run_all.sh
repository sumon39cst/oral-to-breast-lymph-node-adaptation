#!/usr/bin/env bash
# Full revision pipeline (real fresh set). Run from revised_1/code with Git Bash.
set -e
unset REV_DEBUG
F="/e/JOURNAL WORK MDPI/second paper/data/pcam_fresh"
python - <<'EOF'
from pathlib import Path
F = Path(r"E:\JOURNAL WORK MDPI\second paper\data\pcam_fresh")
parts = sorted((F / "parts_fix").glob("part_*"))
fix = {p.name: p for p in (F / "parts_fix").glob("part_*")}          # re-downloaded parts replace damaged ones
parts = [fix.get(p.name, p) for p in parts]
assert len(parts) == 16 and sum(p.stat().st_size for p in parts) == 800875929, "download incomplete"
with open(F / "test_x.h5.gz", "wb") as out:
    for p in parts:
        out.write(p.read_bytes())
print("joined", (F / "test_x.h5.gz").stat().st_size)
EOF
gzip -t "$F/test_x.h5.gz" && echo "gzip ok"
python r0_fresh.py
"/e/JOURNAL WORK MDPI/cancer_Cross-Domain/code/.venv_plip/Scripts/python.exe" r0_fresh_plip.py
python r1_components.py
python r2_select_main.py
python r3_evaluate.py
python r4_repeated_draws.py
python r5_audits.py
python r6_figures.py
python r7_method_figures.py
echo PIPELINE DONE
