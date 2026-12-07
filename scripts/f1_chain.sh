#!/usr/bin/env bash
# Unattended rest of E1, one step at a time (SynthSeg and training together ran out of memory):
#   1. train the remaining F1 candidates in descending order, stopping at the first that
#      passes the pre-registered 0.5 dB bound (scripts/f1_select.py);
#   2. enhance the E1 pairs with the chosen dl_eq model (best.pt, L3 only);
#   3. segment every condition still missing (cmt-segment, resumable).
# Every step resumes after an interruption: rerun the same command.
#
#   caffeinate -ims scripts/f1_chain.sh 0.1 0.03
set -euo pipefail
cd "$(dirname "$0")/.."
command -v mri_synthseg >/dev/null || { echo "mri_synthseg not found; source FreeSurfer first"; exit 1; }
[ $# -ge 1 ] || { echo "usage: $0 WEIGHT [WEIGHT ...]  (descending)"; exit 2; }
SUBJ=$(grep -v '^#' configs/e1_subjects.txt | cut -d- -f1)

chosen=""
for w in "$@"; do
  out="runs/dl_eq_w$w"
  if [ ! -f "$out/final.pt" ]; then
    echo "[f1] training eq_weight=$w -> $out"
    cmt-train --config configs/surrogate.yaml --out "$out" --eq-weight "$w" --resume
  fi
  if python scripts/f1_select.py --dl runs/dl --runs runs/dl_eq_w* --out runs/f1_selection.json >/dev/null; then
    chosen=$(python -c "import json; print(json.load(open('runs/f1_selection.json'))['chosen']['run'])")
    echo "[f1] chosen: $chosen"
    break
  fi
  echo "[f1] eq_weight=$w misses the 0.5 dB bound"
done

if [ -n "$chosen" ]; then
  for s in $SUBJ; do
    cmt-enhance --pairs "work/pairs/$s" --tag dl_eq --model "$chosen/best.pt" --protocols L3_pr40
  done
else
  echo "[f1] no candidate met the bound; dl_eq is not evaluated (record this in HYPOTHESES.md)"
fi

echo "[seg] remaining conditions"
cmt-segment
