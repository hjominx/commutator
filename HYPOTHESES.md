# Pre-registration — commutator E1–E3, F1

**Status:** draft. Freeze by committing this file *and* the analysis code before any
real-data pair is segmented. The commit hash below is the registration.

- Registration commit: `<fill in: git rev-parse HEAD at freeze>`
- Date (KST): `<fill in>`
- Author: Jeong-min Hwang

Anything decided after the freeze goes to **Deviations** at the bottom, dated, with a reason.

---

## Question

Does DICOM-domain MR image enhancement preserve *longitudinal change* in brain
structure volumes, the quantity that longitudinal volumetry products sell?

## Data

- 20 IXI T1 subjects (CC BY-SA 3.0), selected by `cmt-select` under the rule in
  `configs/e1_atrophy.yaml`: age strata < 40 / 40–59 / ≥ 60 years with 6 / 6 / 8 subjects,
  picked site by site (Guys, HH, IOP) in a fixed hash order. The list is
  `configs/e1_subjects.txt`. IXI002 was the pipeline pilot and is not an E1 subject.
- Per subject, both hippocampi, injected atrophy levels 0 (sham pair), 1, 2, 4 %
  (`commutator.atrophy`, halfway mode). 4 % is roughly one year of hippocampal atrophy
  in Alzheimer's disease (4.66 %/yr; controls 1.41 %/yr; Barnes et al. 2009).
- Ground truth per pair: Jacobian-integral volume ratio (cross-checked by the
  partial-volume label; pairs with gt uncertainty > 1 % of the change are excluded
  *before* segmentation).

## Conditions (identical processing for both time points)

Acquisition protocols mirror Jung et al. 2024 (`configs/e1_atrophy.yaml`, `degrade/protocols.py`):
`conv` (phase resolution 100 %, R=2), `L1_pr60`, `L2_pr50`, `L3_pr40` (R=2), `VAL_pr60_R3`
(60 %, R=3; same scan time as L3). Noise per k-space sample is shared by all protocols and
calibrated per subject so that `conv` has white-matter SNR 25 (assumption; sensitivity at 15
and 40). Phase encoding A–P (assumed sagittal MP-RAGE). Exploratory: L–R.

| id | processing |
|---|---|
| `original` | injected pair as is (segmenter floor) |
| `conv` | simulated reference acquisition |
| `accel:<protocol>` | accelerated acquisition, no enhancement |
| `dl:<protocol>` | + DICOM-domain enhancer surrogate (reduced replication of Jeong et al. 2024) |
| `dl_eq:<protocol>` | + surrogate trained with the deformation-equivariance regulariser (F1) |
| `classical:<protocol>` | + BM4D/NLM tuned to the same SNR gain as `dl` (E3) |
| `mixed:<protocol>` | baseline `conv`, follow-up `dl:<protocol>` (E2, clinical protocol switch) |

Primary protocol for H-A–H-D: `L3_pr40` (the most accelerated level of the published validation).

Noise realisations: independent seeds for baseline and follow-up;
seed = seed_for(subject, level, time point, protocol), fixed in code.

## Outcomes

Measured change = 100·ln(V_followup / V_baseline), SynthSeg volumes.

- **κ** (change-transfer slope): OLS slope of measured on injected change; 95 % CI by
  subject-cluster bootstrap (4000 resamples).
- **b** (intercept): change reported when nothing changed.
- **MDC95** = 1.96·SD(measured change) over sham pairs.
- Every bias/MDC is also reported in years of atrophy at 4.66 %/yr (AD) and 1.41 %/yr (controls).

## Hypotheses and decision rules

**H-A (attenuation).** κ(`accel_dl`) < κ(`original`).
Paired subject-bootstrap Δκ = κ(original) − κ(accel_dl). Supported if the 95 % CI
excludes 0 **and** Δκ ≥ 0.05 (smaller differences are reported as "detectable but
negligible"). Equivalence (preservation) claimed if the 95 % CI lies within ±0.05.

**H-B (protocol switch).** For `mixed` sham pairs, |b| + MDC95 exceeds one year of AD
hippocampal atrophy (4.77 log%). Reported as an estimate with CI, not as a test.

**H-C (DL-specific).** κ(`accel_dl`) < κ(`accel_classical`) at matched SNR gain
(matching tolerance ±5 %). Same decision rule as H-A. If H-A holds and H-C does not,
attenuation is attributed to smoothing in general, not to a learned prior.

**H-D (fix).** κ(`accel_dl_eq`) > κ(`accel_dl`) (rule as H-A) **while** the image-quality
cost is bounded: PSNR drop ≤ 0.5 dB and SNR gain within 5 % of `accel_dl` on the
test set. Without the bound the hypothesis is trivially satisfied by not enhancing.

**H-E (the missing population).** Attenuation is larger in atrophied anatomy.
The published volumetry validation enrolled no MCI/AD patients (Jung et al. 2024:
metastasis work-ups without abnormality and health screening, mean age 61–66), which is
where a prior pulling toward typical anatomy should act most. Test: Δκ(original − dl) in
the lowest vs highest tertile of TIV-normalised baseline hippocampal volume (IXI ages
20–86). Rule as H-A, on the difference between tertiles. Planned extension: pre-atrophy the
baseline by 15 % with the injector, then inject 0/1/2/4 % on top.

**H-F (what is not measured must be invented).** Across protocols and phase-encoding
directions, the attenuation 1 − κ(dl) increases with the unmeasured change energy (UCE,
`metrics/spectral.py`). Test: Spearman ρ > 0 between per-protocol median UCE and 1 − κ,
with bootstrap CI excluding 0. UCE is a lower bound on prior dependence, because a
DICOM-domain enhancer is not data-consistent.

## Secondary (exploratory, labelled as such)

- κ for amygdala and inferior lateral ventricle (collateral structures).
- Interpolation-asymmetry bias: κ under `forward` vs `halfway` pairing.
- Dependence of κ on acceleration factor; L3 vs VAL (same scan time, resolution loss vs noise).
- SNR sensitivity (reference WM SNR 15 / 25 / 40).

## Exclusions (decided before outcomes are seen)

- SynthSeg `--robust` QC failure or visual segmentation failure on the *original*
  baseline, logged with reason before any condition is run.
- Injection warnings: ROI leakage > 0.02 voxel, gt uncertainty > 1 % of change, any
  non-compensation structure changing by > 0.5 % of its volume.
- An excluded subject is replaced by the next subject of the same age stratum and site
  (`exclusions` in the config, then `cmt-select` again).

## Known limitations (stated in advance)

- The surrogate is not a commercial enhancer and SynthSeg is not a commercial volumetry tool. Claims are about the method class and
  the protocol, which can be rerun internally on the real products.
- IXI is magnitude-only: k-space is synthesised from magnitude with a smooth synthetic phase,
  single coil; parallel imaging enters only through its noise penalty (g-factor model assumed).
- Injected atrophy is a smooth volumetric deformation, not a biophysical model.
- The lost volume is handed to the CSF compartments within reach in proportion to their
  voxel count, so the temporal horn grows at about the rate the hippocampus shrinks
  (IXI002 at 4 %: temporal horns +4.0 % / +3.8 %). In Alzheimer's disease the temporal horn
  enlarges faster than that in relative terms. Whether this makes κ optimistic or
  pessimistic has not been measured.

## Implementation decisions fixed before any E1 outcome (2026-12-04)

- Enhancers see only header parameters and their own pixels. Noise level is the
  background estimate, used identically in training and inference.
- E1 subjects are excluded from training (`cmt-split`). The split file is frozen with
  this document.
- F1 weight: the relative-commutator weight is chosen from {0.03, 0.1, 0.3, 1.0} as the
  largest whose validation PSNR on the published protocols stays within 0.5 dB of `dl`.
  The choice is made on validation slices only and logged here before E1 segmentation.
- E3: NLM with one filter strength per subject × protocol, tuned on the sham baseline to
  match `dl`'s white-matter high-frequency residual (±2 %). The match is verified with the
  NEMA two-realisation difference method.
- Primary enhancer checkpoint: `best.pt` by mean validation PSNR over L1/L3/VAL, fixed
  before E1 segmentation.

## Changes before the freeze

- **2026-12-05, E1 subject selection.** The rule written on 2026-12-04 (first file names
  of each site, round-robin) was applied to the IXI demographics before any subject was
  selected. It picks 16 subjects under 40, 4 aged 40–59 and none aged 60 or over (median
  31.9 years, maximum 59.0), which leaves H-E without atrophied anatomy, and it includes
  the pilot IXI002. Replaced by the age-stratified rule above (median 46.9 years, range
  20.9–81.9; 7 Guys, 7 HH, 6 IOP). The change was decided on ages and sites alone; no E1
  subject had been segmented, injected or enhanced.

## Deviations

_None yet._
