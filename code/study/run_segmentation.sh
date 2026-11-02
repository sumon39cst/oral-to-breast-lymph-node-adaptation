#!/bin/sh
# Segment all source tiles and target patches in 8 parallel processes (StarDist environment).
cd "/e/JOURNAL WORK MDPI/second paper"
export TF_THREADS=1 OMP_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=3
for p in 0 1 2 3; do ./.venv_sd/Scripts/python.exe code/segment_all.py segment src $p 4 > results/logs/seg_src_$p.log 2>&1 & done
for p in 0 1; do ./.venv_sd/Scripts/python.exe code/segment_all.py segment adapt $p 2 > results/logs/seg_adapt_$p.log 2>&1 & done
for p in 0 1; do ./.venv_sd/Scripts/python.exe code/segment_all.py segment test $p 2 > results/logs/seg_test_$p.log 2>&1 & done
wait
echo ALL_DONE
