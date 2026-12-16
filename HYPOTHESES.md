# Pre-registration — commutator E1–E3, F1

**Status:** frozen. This file and the analysis code (`commutator/e1`, `configs/`) were
committed together before any real-data pair was segmented; that commit carries the git
tag `prereg`.

- Registration commit: the commit tagged `prereg` (`git rev-parse prereg`)
- Date (KST): 2026-12-05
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

- SynthSeg-robust QC failure: any region's QC score (a predicted Dice) below 0.65, the
  threshold of Billot et al. (PNAS 2023), on the level-0 baseline of `original`
  (`cmt-segment --qc-report`; same anatomy as the original T1). Or a visual segmentation
  failure in `scripts/qc_pairs.py` at 4 %, both sides. Both are checked, and exclusions
  logged with reason, after `original` is segmented and before any other condition is.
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

## Implementation decisions fixed at the freeze (2026-12-05)

- **Names.** `accel_dl`, `accel_dl_eq`, `accel_classical` above are `dl:L3_pr40`,
  `dl_eq:L3_pr40`, `classical:L3_pr40`; `conv` is `accel:conv`. The segmented conditions
  and their order are `evaluation.conditions` in `configs/e1_atrophy.yaml`.
- **Segmentation.** SynthSeg-robust 2.0 (FreeSurfer 8.2.0, CPU), every image on its own,
  volumes from its soft segmentation (`--vol`). `cmt-segment`.
- **κ, b, MDC95.** Both hippocampi pooled, levels 0/1/2/4 (sham pairs enter at injected 0),
  injected change = the Jacobian ground truth of each pair. `cmt-analyze`.
- **H-B.** `mixed:<P>` = baseline `accel:conv`, follow-up `dl:<P>`, level 0, for L1, L2,
  L3 and VAL.
- **H-C matching and H-D bound** are measured on the sham pairs, where both time points
  share one noise-free image: SNR by the NEMA two-acquisition method in eroded cerebral
  white matter, PSNR against the noise-free injected image inside the head (peak = 99.5th
  percentile). SNR gain is relative to `accel:<P>`; tolerance ±5 %, PSNR drop ≤ 0.5 dB.
- **H-E.** Subject-level TIV-normalised hippocampal volume (mean of both sides) from the
  SynthSeg run on the original T1; the 7 lowest against the 7 highest of 20 subjects;
  bootstrap resamples subjects within each group.
- **H-F.** Protocols conv, L1, L2, L3, VAL with A–P phase encoding; UCE per protocol =
  median over subjects and levels 1/2/4; Spearman ρ with a subject bootstrap. The L–R
  direction stays exploratory.
- Tests of the analysis on synthetic volumes with known κ: `tests/test_e1.py`.

## Changes before the freeze

- **2026-12-05, E1 subject selection.** The rule written on 2026-12-04 (first file names
  of each site, round-robin) was applied to the IXI demographics before any subject was
  selected. It picks 16 subjects under 40, 4 aged 40–59 and none aged 60 or over (median
  31.9 years, maximum 59.0), which leaves H-E without atrophied anatomy, and it includes
  the pilot IXI002. Replaced by the age-stratified rule above (median 46.9 years, range
  20.9–81.9; 7 Guys, 7 HH, 6 IOP). The change was decided on ages and sites alone; no E1
  subject had been segmented, injected or enhanced.

## E1 exclusion log

- **2026-12-06 01:26 KST, SynthSeg QC** (`cmt-segment --qc-report`, original level-0
  baselines): 20 of 20 at or above 0.65. Lowest 0.667 (IXI115, general grey matter);
  hippocampus+amygdala lowest 0.820.
- **2026-12-06 ~01:37 KST, visual check** of 40 figures (`scripts/qc_pairs.py`, 4 %, both
  sides): every contour lies on the hippocampus and the injected change sits on its
  border. No segmentation failure. Noted, not excluded: the IOP (GE) images have low
  grey-white contrast, so the check there leans on the QC scores; horizontal intensity
  seams in IXI104, IXI148, IXI463 and IXI597 are already in the 1 mm original T1, outside
  anything the injection touches (baseline equals the original outside the ROI; checked
  on IXI597).
- **No subject excluded; no replacement.**

## F1 weight selection log

Candidates are trained from the largest weight down and the search stops at the first that
meets the bound. The rule picks the largest passing weight, so this gives the same answer
as training all four. Best validation PSNR is the mean over L1, L3 and VAL (what
`cmt-train` tracks); bound = dl's best minus 0.5 dB. `scripts/f1_select.py` applies the
rule and writes `runs/f1_selection.json`.

| weight | best PSNR (dB) | at iteration | drop vs dl (dB) | relative commutator | bound |
|---|---|---|---|---|---|
| 0 (dl) | 30.861 | 30000 | – | 0.139 | – |
| 1.0 | 28.677 | 28000 | 2.184 | 0.005 | missed |
| 0.3 | 29.551 | 19000 | 1.309 | 0.014 | missed |
| 0.1 | 30.006 | 26000 | 0.854 | 0.022 | missed |
| **0.03** | **30.379** | **27000** | **0.482** | **0.042** | **met** |

Threshold 30.361 dB. **Chosen: eq_weight = 0.03** (`runs/dl_eq_w0.03/best.pt`, iteration
27000), 2026-12-08 01:43 UTC, by `scripts/f1_select.py` before any E1 volume of `dl_eq`
was read. The larger weights pull the network towards the identity, which has a
commutator of zero: change passes through, the image is barely enhanced. At the chosen
weight the relative commutator on validation is 0.042 against dl's 0.139.

## Exploratory analyses defined after the E1 outcomes

Not part of the pre-registration. The scaling control and its reading were written here before
it ran. The mass balance was recorded after its result, and the image check was added after
its result as well. (Corrected 2026-12-09: the first version of this line said every entry
came before its result, which held only for the scaling control.)

- **2026-12-09, mass balance on the noise-free pairs** (condition `original`, levels 1/2/4,
  60 pairs). Where does SynthSeg put the injected hippocampal loss? Every label's measured
  change is set against the ground truth of the injection (manifest: targets, compensation
  and the ten largest collateral changes).
- **2026-12-09, uniform scaling control** (`scripts/scale_control.py`). The 20 E1 images I0
  are scaled about the brain centre, half-way in opposite directions, so that every
  structure and the intracranial volume lose exactly 4 % (follow-up / baseline = 0.96), and
  segmented with the E1 SynthSeg settings. Reading, fixed before the run: if the
  hippocampal ratio (measured / injected log change) has a 95 % interval that contains 1
  and excludes 0.5, SynthSeg follows a change that keeps every shape and the E1 floor
  comes from the local, shape-changing form of the injection. If it contains 0.5 and
  excludes 1, SynthSeg compresses small changes of any form. Anything else is reported as
  it falls.

  Results (2026-12-09, after the entries above; details in docs/E1_RESULTS.md):
  - mass balance: SynthSeg reads −0.509 [−0.536, −0.478] of the injected hippocampal loss
    and +0.451 [+0.353, +0.551] of the CSF gain (truth +0.930). The intracranial volume
    falls by 0.250 of the loss although it is constant by construction.
  - image check (`scripts/floor_analysis.py intensity`, not written down before its result): the summed
    intensity of the 4 % pairs changes by 0.82–1.25 of what the ground truth predicts,
    depending on which label intensities are used. Both readings are far from 0.5.
  - scaling control, finished 22:13 KST: hippocampal ratio 0.912 [0.850, 0.971]. The
    interval excludes both 0.5 and 1, so neither reading above applies. Reported as it
    falls: most of the E1 floor goes with the local, shape-changing form of the change, and
    a smaller part with small changes in general.

- **2026-12-10, registration-based kappa** (`scripts/reg_kappa.py`), written before the run.
  The same pairs, measured by registering the follow-up to the baseline (SynthMorph, deformable
  model only, default regularisation) and integrating the Jacobian determinant over the
  baseline hippocampus: change = 100 ln(mean J), per side. Primary mask: SynthSeg's
  segmentation of that condition's baseline. Secondary mask: the injection's label map. kappa,
  MDC95 and paired contrasts use cmt-analyze's code. Conditions in this order: `original`,
  `dl:L3_pr40`, `accel:L3_pr40`. Reading of kappa(original) with the primary mask: an interval
  that contains 1 and excludes 0.5 places the E1 floor in measuring each time point alone;
  one that contains 0.5 and excludes 1 means registration loses the same share; anything else
  is reported as it falls. If the floor lifts, kappa(original) − kappa(dl:L3_pr40) and
  kappa(accel:L3_pr40) − kappa(dl:L3_pr40) are reported as exploratory re-tests of H-A and of
  the enhancer's effect, with H-A's decision rule and margin. The direction of SynthMorph's
  warp (fixed point x to moving point x + u(x)) is assumed and checked on the first 4 % pair
  before any kappa is read.

  Results (2026-12-11, 240 pairs; SynthMorph's `register` syntax worked; the first 4 % pair
  gave a negative change, so the assumed warp direction holds):
  - kappa(original) 0.537 [0.515, 0.560] with SynthSeg's mask, 0.540 [0.518, 0.563] with the
    injection's labels. The interval excludes both 0.5 and 1, so neither reading applies.
    Reported as it falls: registration loses about 46 % of the injected change, where
    SynthSeg per time point lost about 50 %. The floor is not specific to measuring each time
    point alone.
  - The floor did not lift. The contrasts are still reported, labelled exploratory:
    kappa(original) − kappa(dl:L3_pr40) = +0.002 [−0.050, +0.056], no detectable
    difference, not equivalent within ±0.05. kappa(accel:L3_pr40) − kappa(dl:L3_pr40) =
    +0.005 [−0.021, +0.031], no detectable difference, equivalent within ±0.05.
- **2026-12-11, regularisation sensitivity** (`scripts/reg_kappa.py --reg`), decided after
  the results above and written before its own run. SynthMorph's default lambda is 0.5;
  smoother warps can spread the hippocampal shrinkage over the neighbouring CSF expansion and
  cancel part of both. Condition `original`, the first eight subjects of
  configs/e1_subjects.txt (IXI062, IXI276, IXI292, IXI617, IXI104, IXI596, IXI063, IXI148),
  levels 0 and 4 %, lambda 0.25 and 0.1. Each is compared with lambda 0.5 on the same
  observations (`reg_kappa.py compare`). Reading: if kappa(0.1) − kappa(0.5) exceeds 0.1
  with an interval that excludes 0, regularisation accounts for a material part of the
  registration floor. If the interval contains 0, it does not. Anything else is reported as
  it falls.

  Results (2026-12-11 14:40 KST, 32 shared observations): kappa 0.538 [0.496, 0.579] at
  lambda 0.5, 0.626 [0.575, 0.676] at 0.25, 0.689 [0.635, 0.745] at 0.1 (injection mask
  0.694). kappa(0.25) − kappa(0.5) = +0.088 [+0.078, +0.100]; kappa(0.1) − kappa(0.5) =
  +0.152 [+0.138, +0.169]. The second exceeds 0.1 and its interval excludes 0, so
  regularisation accounts for a material part of the registration floor. It does not
  account for all of it: at lambda 0.1 about 31 % of the change is still lost. Sham pairs stay
  at zero at every lambda; the smallest Jacobian falls from about 0.94 to 0.85, with no
  folding.

- **2026-12-11, subject-specific calibration** (`scripts/calibrate.py`), written before it
  was computed. A clinic cannot know the true change of a patient, but it can inject a
  known change into the patient's own images and run the whole chain on it. Does the
  patient's own kappa, taken from such injections, correct the patient's measured change
  better than a population kappa does? Simulated on the E1 measurements: for each
  subject, side and condition, and each target level L in {1, 2, 4}, kappa_hat is the
  slope through the origin of measured on injected change at the two other non-zero
  levels. The target's measured change is divided by kappa_hat (subject calibration) or by
  the population kappa of the other 19 subjects, same condition, same two levels (population
  calibration), or left as it is. Error = corrected minus injected, log %. Primary: condition
  dl:L3_pr40 with E1's SynthSeg volumes. Reading: subject calibration is useful if its RMSE is
  lower than population calibration's and the subject-bootstrap 95 % interval of the
  difference excludes 0; it is no better if the interval contains 0; worse if it lies above
  0. Reported for every condition and for the registration measurements too. Limitation
  fixed in advance: the target here is itself an injection, so this tests the calibration
  under the injection model, not on real atrophy.

  Results (2026-12-11): primary (dl:L3_pr40, E1 SynthSeg): RMSE 1.488 raw, 1.393 population,
  18.79 subject; subject minus population +17.40 [+1.53, +30.20]. Subject calibration is
  worse. The same holds for every degraded or enhanced condition, with SynthSeg and with
  registration: from two noisy calibration pairs, a subject's kappa is sometimes near zero or
  negative, and dividing by it blows the error up. Only on the noise-free `original` pairs
  measured by registration is it better (RMSE 0.011 against 0.294; difference −0.283
  [−0.340, −0.220]); with SynthSeg on `original` it is no better (+0.816 [−0.046, +1.628]).
  Population calibration lowers the error in most conditions, most with registration
  (dl:L3_pr40 1.309 to 0.873).

- **2026-12-11, boundary shift integral** (`scripts/bsi.py`), written before it ran. Change
  is measured from the intensity difference of the aligned pair. Each image is normalised by
  two points from its own SynthSeg segmentation (pure CSF 0, grey matter 1). The integral is
  taken within R mm of the baseline hippocampus, less its core deeper than 2 mm, and the
  change is 100 ln(1 − BSI / V_baseline). R = 6 mm is primary and 3 mm secondary. Every E1
  condition and the four mixed ones are measured. Reading of kappa(original) at 6 mm: an
  interval that contains 1 and lies above 0.537 (registration) means BSI escapes the floor,
  and then its contrasts are the main exploratory re-tests of H-A, H-C and H-D, with H-A's
  rule and margin. An interval that contains 0.537 or lies below it means BSI shares the
  floor. Anything else is reported as it falls. Limitation fixed in advance: the injection
  sends all the lost volume into CSF within 6 mm, which is exactly what BSI counts, so the
  design favours BSI. In real brains the neighbouring cortex also shrinks, and an integral
  over a region does not tell structures apart. Before the full run, two pairs (IXI063 and
  IXI148, `original`, 4 %) are run once to check that the code works on real images.

  Correction before the full run (2026-12-11 15:00 KST). The smoke test read 0.3–0.5 of the
  injected change. That led to a check of the injection itself (`tissue_content_check`,
  noise-free 4 % pairs): measured in pure-tissue units (ventricle CSF 0, grey matter 1), the
  image loses 0.718 [0.652, 0.800] of the tissue that the label ground truth says it loses.
  The reason is that the injection warps intensities. The CSF that takes up the lost volume
  sits in voxels that are on average 42 % tissue (partial volume), and expanding them adds
  tissue signal. Real ex vacuo enlargement fills the space with pure CSF. The limitation
  written above therefore points the wrong way: this injection disfavours BSI and any
  measure of tissue content, rather than favouring it. The BSI run is postponed until the
  injection conserves tissue in the expanding CSF. This also qualifies the reading of the
  mass balance (SynthSeg's half of the CSF gain is close to what the image carries as CSF)
  and of the image check (it holds for label-mean intensities, not pure-tissue ones).

- **2026-12-11, E1b: tissue-conserving injection** (`InjectionConfig.compensation_fill:
  conserve`, `scripts/e1b_prepare.sh`), written before any E1b pair was made. Same subjects,
  levels and settings as E1. The only change: everywhere in the ROI except the warped target
  labels, the tissue fraction moves as a density, I' = c + (I − c) J, with c the pure-CSF
  intensity (eroded lateral ventricles) and J the Jacobian of the sampling map. Only the
  hippocampi then lose tissue, and the volume the CSF gains is pure CSF, as in ex vacuo
  enlargement. (Amended the same afternoon, before any E1b pair existed: the first draft
  applied this only in voxels labelled CSF. Phantoms with 2-, 3- and 6-voxel CSF sheets gave
  R 0.84, 0.98 and 1.11 that way, because the smoothed source spills about 1 mm past the CSF
  labels. Applied outside the targets, they gave 1.06, 1.05 and 1.04, against 0.65, 0.83 and
  1.03 for E1's fill.)
  - Acceptance, checked before any E1b segmentation is read:
    R = sum over the ROI of (follow-up − baseline) / ((mean I0 over the hippocampal labels −
    c) × label ground-truth change), at 4 %. R = 1 when all the lost volume becomes pure CSF
    and every other label keeps its volume. E1b passes if the mean R over the 20 subjects
    lies within [0.9, 1.1]. R for E1 is reported beside it.
  - Reading: κ(original) with SynthSeg on E1b is compared with E1, paired by subject. If
    κ(E1b) − κ(E1) exceeds 0.1 with an interval that excludes 0, a material part of the E1
    floor came from the injection. If the interval contains 0, the floor is the
    measurement's. Anything else is reported as it falls. BSI then runs on E1b with the
    reading written for it above; its 6 mm κ interval containing 1 means BSI reads the
    change in full.
  - Before the batch, two subjects (IXI063, IXI148) are injected in the cloud to check the
    implementation; their R values are seen before the acceptance run.
    Seen (first-draft fill, CSF labels only): E1 R 0.648 and 0.654, E1b R 1.011 and 1.026.
  Results (2026-12-14, 20 subjects):
  - Acceptance: E1b mean R 1.084 [1.063, 1.109], within [0.9, 1.1], so E1b passes (it
    slightly over-delivers). E1 R 0.690 [0.647, 0.736].
  - SynthSeg κ(original): E1 0.505 [0.478, 0.532], E1b 0.651 [0.618, 0.683];
    κ(E1b) − κ(E1) = +0.145 [+0.123, +0.168]. This exceeds 0.1 and its interval excludes 0,
    so a material part of the E1 floor came from the injection. About 0.35 of the change
    stays unread with a tissue-conserving injection; that part is the measurement's.
  - BSI κ(original), 6 mm: E1b 0.785 [0.725, 0.838], E1 0.405 [0.362, 0.450]; 3 mm: 0.474 and
    0.247. The 6 mm interval on E1b excludes 1, so BSI does not read the change in full. It
    reads more of it than SynthSeg (0.651) or registration on E1 (0.537).

## Deviations

- **2026-12-09, one segmentation repeated after the outcomes were seen.** The first
  `cmt-analyze` run (20:40 KST) counted 158 observations for `dl:L3_pr40` instead of 160.
  The cause was one image, `IXI063__a4__dl.L3_pr40__baseline`, for which SynthSeg returned
  a broken result: every QC score below 0.14 (lowest 0.005, thalamus), an intracranial
  volume 0.179 times that of the same subject's `original` image, and both hippocampi at
  0 mm³. The input image was normal (its noise estimate equals that of its follow-up). The
  output was written 2026-12-08 11:02 KST, while the machine was swapping heavily and
  SynthSeg calls were stalling.

  The pre-registration has no rule for a segmentation that fails as a process; its
  exclusions concern subjects, judged on the level-0 `original` baseline. The rule below
  was adopted after the fact and applied to all 1600 segmentations alike
  (`cmt-segment --screen`):
  - an image is flagged if any QC score is below 0.5, its intracranial volume lies outside
    0.9–1.1 times that of the `original` image of the same subject, level and time point,
    or a hippocampus has zero volume. A few percent of hippocampal atrophy, or any
    enhancer, cannot produce any of these;
  - a flagged image is segmented once more, and its broken output is kept in
    `work/e1seg/failed/`.

  Only this image was flagged. Across the other 1599, QC is at least 0.665 and the
  intracranial ratio lies between 0.9955 and 1.0036. The repeat (20:51 KST) gave a lowest
  QC of 0.691, an intracranial ratio of 0.9999 and hippocampi of 4704 and 4545 mm³; the
  screen then flags nothing. No decision changed. H-B uses `accel:conv` baselines, not this
  image, and is identical. The results from before the repeat are kept in
  `work/e1results_before_reseg/`.

  | | before (n = 158) | after (n = 160) |
  |---|---|---|
  | κ(dl:L3_pr40) | 0.496 [0.441, 0.550] | 0.500 [0.447, 0.555] |
  | H-A | +0.010 [−0.054, +0.068] | +0.005 [−0.058, +0.064] |
  | H-C | +0.034 [−0.047, +0.115] | +0.030 [−0.050, +0.109] |
  | H-D | +0.020 [−0.033, +0.074] | +0.015 [−0.036, +0.070] |
  | H-E | −0.040 [−0.174, +0.097] | −0.028 [−0.164, +0.107] |
  | H-F (ρ) | +0.103 [−0.616, +0.821] | +0.103 [−0.667, +0.721] |

- **2026-12-06, order of the exclusion checks.** Segmentation of `accel:conv` and
  `accel:L3_pr40` started at 01:34 KST, about three minutes before the visual check above
  was finished, instead of after it. No output of those conditions was read before the
  check, and the check excluded no one, so the set of subjects is the one the
  pre-registered order would have given.

- **2026-12-05, code correction, no change to any analysis choice.** FreeSurfer 8.2.0
  writes SynthSeg's volume and QC CSVs with a blank first header where the parser expected
  `subject`. `read_volumes` now takes a blank first column of names as `subject`. Results
  are unaffected: `cmt-analyze` names each image by its own CSV file, and the QC check
  reads the one row of each file. Found on the first chunk of `original`, before any
  outcome was computed.

## C1 deviations (PREREGISTRATION_C1.md, OSF doi:10.17605/OSF.IO/WR957)

- **2026-12-14, Python interpreter lost during preparation; environment rebuilt with the
  same packages.** Registration 13:29:00 UTC; `scripts/c1_prepare.sh` started 13:30:08 UTC.
  At about 14:04 UTC, after the E1b pairs of the sixth subject (IXI233) were written, the
  python.org Python 3.13.12 that the virtual environment linked to disappeared from the
  machine (`/Library/Frameworks/Python.framework` no longer existed); the degradation step
  failed with `.venv/bin/python: No such file or directory`, and the script stopped
  (`set -e`). The cause is not known. Nothing was written by the failed step.

  The environment was rebuilt on Homebrew Python 3.13.18 from the package list of the lost
  environment: every one of its packages is installed at the same version
  (`docs/c1_environment/packages_before.txt`, `packages_after.txt`; the only difference
  is that `pip freeze` does not list pip itself), and all 128 tests pass. Preparation
  resumed at 16:34:44 UTC. The resumable script skipped finished steps, so the first five
  subjects (IXI060, IXI634, IXI372, IXI209, IXI522) were processed entirely on 3.13.12,
  IXI233 up to its pairs on 3.13.12 and from its degradation on 3.13.18, and every later
  subject on 3.13.18. No subject, setting, threshold or analysis changed; no result had
  been seen.

## C1 exclusion log (rules of PREREGISTRATION_C1.md, section 5)

- **Missed target ratio:** checked on every injection before any segmentation (640 rows:
  60 E1b and 20 E1 subjects × 2 hippocampi × 4 levels). Largest |ratio_error_rel| 1.3e-6,
  tolerance 1e-4. No subject excluded. The replacement subject IXI054: 6.5e-7.
- **QC (level-0 `original` E1b baseline, threshold 0.65):** report written 2026-12-15
  13:15 UTC, after the 480 `original` segmentations and before any `dl:L3_pr40`
  segmentation had started (`docs/c1_records/qc_original_round1.csv`). One subject failed:
  **IXI308** (Guys, 40–59 years), lowest QC 0.6418 (general CSF). The other 59 lie between
  0.6522 (IXI372) and 0.7654. IXI308 was replaced, as registered, by the next subject in the
  same stratum and site queue: **IXI054** (`select_heldout.py --exclude IXI308:...`,
  2026-12-15 15:39 UTC). The other 59 subjects and the 20-subject C2 subset are unchanged;
  strata and sites stay 18/18/24 and 6/6/8. IXI054 was prepared with `c1_prepare.sh` and is
  segmented after the others; its own QC is checked by the same rule before the analysis.
- **QC, second round (new list with IXI054):** report written 2026-12-16 08:51 UTC, after
  IXI054's 8 `original` segmentations and before its `dl:L3_pr40` ones
  (`docs/c1_records/qc_original_round2.csv`). IXI054: lowest QC 0.7059 (general grey
  matter). All 60 subjects pass; lowest IXI372, 0.6522.
- **Processing failure (`cmt-segment --screen`):** the first screen (2026-12-16 08:27 UTC)
  flagged one of 960 E1b segmentations, `IXI427__a0__dl.L3_pr40__followup`: lowest QC 0.004
  (thalamus), intracranial volume 0.157 of the subject's `original`, hippocampus 0. It was
  written 2026-12-15 15:44 UTC, while IXI054 was being prepared in parallel. As registered it
  was segmented once more (2026-12-16 08:53 UTC; broken output kept in `work/cseg/failed/`):
  lowest QC 0.698, intracranial ratio 1.0002, hippocampus 4724 mm³. The final screen flags
  none of 976 E1b segmentations (`docs/c1_records/screen_cseg.csv`; the 16 of IXI308, no
  longer in the study, included) and none of 160 E1 segmentations
  (`screen_caseg.csv`). Across the 60 included subjects: lowest QC 0.6514, intracranial ratio
  0.9988–1.0042. No subject excluded for a processing failure.
- **Final set:** the 60 subjects of `configs/c1_subjects.txt` at this commit, 20 of them in
  the C2 subset. Recorded before `scripts/confirm.py` was run.
