#!/usr/bin/env bash
# E1 steps 1-3 for a list of IXI subjects: SynthSeg on the original T1, atrophy pairs, degraded pairs.
#
#   scripts/e1_prepare.sh subjects.txt /path/to/IXI-T1 work/
#
# subjects.txt: one IXI T1 file stem per line, e.g. IXI002-Guys-0828-T1
# Requires FreeSurfer >= 7.3 (mri_synthseg) on PATH and `pip install -e .`.
set -euo pipefail

LIST=${1:?subject list}
IXI=${2:?IXI T1 directory}
WORK=${3:?work directory}
THREADS=${THREADS:-8}
CONFIG=${CONFIG:-configs/e1_atrophy.yaml}

mkdir -p "$WORK"/{synthseg,resampled,volumes,pairs,logs}

while read -r stem; do
  [[ -z "$stem" || "$stem" == \#* ]] && continue
  subj=${stem%%-*}                     # IXI002
  in="$IXI/$stem.nii.gz"
  seg="$WORK/synthseg/${subj}_seg.nii.gz"
  res="$WORK/resampled/${subj}_1mm.nii.gz"
  if [[ ! -f "$seg" ]]; then
    echo "[synthseg] $subj"
    mri_synthseg --i "$in" --o "$seg" --resample "$res" --vol "$WORK/volumes/${subj}_orig.csv" \
      --robust --cpu --threads "$THREADS" > "$WORK/logs/${subj}_synthseg.log" 2>&1
  fi
  echo "[pairs] $subj"
  python -m commutator.cli --image "$res" --seg "$seg" --subject "$subj" \
    --config "$CONFIG" --out "$WORK/pairs" > "$WORK/logs/${subj}_pairs.log" 2>&1 \
    || echo "  !! $subj: target missed or warnings, see $WORK/logs/${subj}_pairs.log"
  echo "[degrade] $subj"
  python -m commutator.cli_degrade --pairs "$WORK/pairs/$subj" --image "$res" --seg "$seg" \
    --config "$CONFIG" > "$WORK/logs/${subj}_degrade.log" 2>&1
done < "$LIST"
