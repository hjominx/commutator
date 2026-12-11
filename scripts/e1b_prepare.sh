#!/usr/bin/env bash
# E1b: the E1 subjects injected again with tissue-conserving compensation (HYPOTHESES.md,
# exploratory analyses). Reuses E1's SynthSeg of the original T1s; makes `original` pairs only.
#
#   scripts/e1b_prepare.sh [subjects.txt] [work]
set -euo pipefail
LIST=${1:-configs/e1_subjects.txt}
WORK=${2:-work}
CONFIG=${CONFIG:-configs/e1_atrophy.yaml}
OUT="$WORK/pairs_tc"
mkdir -p "$OUT" "$WORK/logs"
while read -r stem; do
  [[ -z "$stem" || "$stem" == \#* ]] && continue
  subj=${stem%%-*}
  if [[ -f "$OUT/$subj/injection_summary.csv" ]]; then echo "[skip] $subj"; continue; fi
  echo "[pairs, conserve] $subj"
  python -m commutator.cli --image "$WORK/resampled/${subj}_1mm.nii.gz" --seg "$WORK/synthseg/${subj}_seg.nii.gz" \
    --subject "$subj" --config "$CONFIG" --compensation-fill conserve --out "$OUT" \
    > "$WORK/logs/${subj}_pairs_tc.log" 2>&1 || echo "  !! $subj: see $WORK/logs/${subj}_pairs_tc.log"
done < "$LIST"
