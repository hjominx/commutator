#!/usr/bin/env bash
# C1 (PREREGISTRATION_C1.md): prepare the held-out subjects. Per subject: SynthSeg of the original
# T1, E1b pairs (tissue-conserving), the L3_pr40 degradation, the frozen DL enhancer on it; for the
# C2 subset also E1 (advect) pairs. Resumable: a finished step is skipped.
#
#   scripts/c1_prepare.sh ~/data/IXI-T1 [work]
# Requires FreeSurfer (mri_synthseg) on PATH.
set -euo pipefail
IXI=${1:?IXI T1 directory}
WORK=${2:-work}
THREADS=${THREADS:-8}
CONFIG=configs/e1_atrophy.yaml
MODEL=runs/dl/best.pt
WANT=da66df6fe49608156f39c2c7d0c6f0649faaeb77e264940fc744b2bf50158d76
HAVE=$(shasum -a 256 "$MODEL" | cut -d' ' -f1)
[[ "$HAVE" == "$WANT" ]] || { echo "model $MODEL is not the registered one ($HAVE)"; exit 1; }
command -v mri_synthseg >/dev/null || { echo "mri_synthseg not found; source FreeSurfer first"; exit 1; }
mkdir -p "$WORK"/{synthseg,resampled,volumes,pairs_c,pairs_ca,logs}
ADVECT=$(grep -v '^#' configs/c1_advect_subjects.txt | cut -d- -f1)
while read -r stem; do
  [[ -z "$stem" || "$stem" == \#* ]] && continue
  subj=${stem%%-*}
  seg="$WORK/synthseg/${subj}_seg.nii.gz"; res="$WORK/resampled/${subj}_1mm.nii.gz"
  if [[ ! -f "$seg" ]]; then
    echo "[synthseg] $subj"
    mri_synthseg --i "$IXI/$stem.nii.gz" --o "$seg" --resample "$res" --vol "$WORK/volumes/${subj}_orig.csv" \
      --robust --cpu --threads "$THREADS" > "$WORK/logs/${subj}_synthseg.log" 2>&1
  fi
  if [[ ! -f "$WORK/pairs_c/$subj/injection_summary.csv" ]]; then
    echo "[pairs, conserve] $subj"
    python -m commutator.cli --image "$res" --seg "$seg" --subject "$subj" --config "$CONFIG" \
      --compensation-fill conserve --out "$WORK/pairs_c" > "$WORK/logs/${subj}_pairs_c.log" 2>&1 \
      || echo "  !! $subj: see $WORK/logs/${subj}_pairs_c.log"
  fi
  if [[ ! -f "$WORK/pairs_c/$subj/degrade_summary.csv" ]]; then
    echo "[degrade L3_pr40] $subj"
    python -m commutator.cli_degrade --pairs "$WORK/pairs_c/$subj" --image "$res" --seg "$seg" \
      --config "$CONFIG" --protocols L3_pr40 > "$WORK/logs/${subj}_degrade_c.log" 2>&1
  fi
  echo "[enhance dl] $subj"
  python -m commutator.enhance.infer --pairs "$WORK/pairs_c/$subj" --model "$MODEL" --tag dl \
    --protocols L3_pr40 > "$WORK/logs/${subj}_enhance_c.log" 2>&1
  if grep -qx "$subj" <<< "$ADVECT" && [[ ! -f "$WORK/pairs_ca/$subj/injection_summary.csv" ]]; then
    echo "[pairs, advect] $subj"
    python -m commutator.cli --image "$res" --seg "$seg" --subject "$subj" --config "$CONFIG" \
      --compensation-fill advect --out "$WORK/pairs_ca" > "$WORK/logs/${subj}_pairs_ca.log" 2>&1 \
      || echo "  !! $subj: see $WORK/logs/${subj}_pairs_ca.log"
  fi
done < configs/c1_subjects.txt
