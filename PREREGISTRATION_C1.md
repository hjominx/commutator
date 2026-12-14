# C1: confirmatory study on held-out subjects — preregistration

Author: Jeong-min Hwang (GitHub: hjominx). Status: written before any C1 subject was processed.
Repository state registered: git tag `c1-prereg`. A `git archive` of that tag is attached to the
OSF registration, because the repository is private until results are reported.

## 1. Background and what is already known

The project measures whether MRI enhancement preserves longitudinal hippocampal change. A known
atrophy is injected into a subject's own T1 image, the pair goes through acquisition degradation,
enhancement and volumetry, and κ is the slope of measured on injected change (κ = 1: change fully
passed; κ < 1: part lost).

Everything below was found on **20 IXI subjects (E1)** and is **exploratory** unless stated
otherwise. Only E1's hypotheses H-A to H-F were pre-registered (git tag `prereg`, before E1 data).
The results that motivate this study were seen before it was written (docs/E1_RESULTS.md):

- E1 (pre-registered H-A): κ(no degradation) − κ(accelerated L3 + DL) = +0.005 [−0.058, +0.064]:
  no detectable difference, equivalence within ±0.05 not shown.
- Exploratory: κ ≈ 0.5 for every condition, including noise-free pairs; the injection warps
  intensities and delivers only 69 % of the tissue loss its labels claim. A tissue-conserving
  injection (E1b, `compensation_fill: conserve`) delivers 108 % and gives κ(original) = 0.651
  [0.618, 0.683]; κ(E1b) − κ(E1) = +0.145 [+0.123, +0.168].

This study tests three of these findings on subjects that no part of the project has used.

## 2. Hypotheses

- **C1 (measurement floor).** With the tissue-conserving injection, SynthSeg volumetry of
  noise-free pairs passes less than 85 % of a local hippocampal change: κ(original, E1b) < 0.85.
- **C2 (injection artefact).** The intensity-warping injection (E1) lowers κ compared with the
  tissue-conserving one (E1b) by more than 0.05: κ(E1b) − κ(E1) > 0.05, condition `original`.
- **C3 (change preservation by DL enhancement).** On E1b pairs, κ after accelerated L3
  acquisition with DL enhancement is within ±0.05 of κ without degradation:
  |κ(original) − κ(dl:L3_pr40)| < 0.05.

## 3. Design

Within-subject, fully paired. For each subject and each hippocampus, half-way pairs are made at
injected losses of 0 (sham), 1, 2 and 4 % (configs/e1_atrophy.yaml, unchanged since E1 apart from
the fill option). Conditions:

| condition | injection | acquisition | enhancement | subjects |
|---|---|---|---|---|
| `original` (E1b) | tissue-conserving | none (1 mm original) | none | all |
| `dl:L3_pr40` (E1b) | tissue-conserving | k-space L3: 40 % phase resolution, GRAPPA 2 | frozen DL model | all |
| `original` (E1) | intensity-warping | none | none | advect subset |

Commands (after `scripts/c1_prepare.sh ~/data/IXI-T1`):
`cmt-segment --pairs work/pairs_c --subjects configs/c1_subjects.txt --out work/cseg --only original dl:L3_pr40`,
`cmt-segment --pairs work/pairs_ca --subjects configs/c1_advect_subjects.txt --out work/caseg --only original`,
then `python scripts/confirm.py`.

Segmentation: SynthSeg 2.0, robust mode (FreeSurfer 8.2.0 `mri_synthseg --robust`), both visits
of every pair, settings of E1. Measured change: 100 ln(V_follow-up / V_baseline) of each
hippocampus; injected change: the injection's ground truth (Jacobian integral).

Frozen artefacts:
- DL enhancer `runs/dl/best.pt`, SHA-256
  `da66df6fe49608156f39c2c7d0c6f0649faaeb77e264940fc744b2bf50158d76` (the E1 model, unchanged;
  `scripts/c1_prepare.sh` refuses any other file).
- Pipeline `scripts/c1_prepare.sh`, analysis `scripts/confirm.py`, configuration
  `configs/c1_confirm.yaml`, all at tag `c1-prereg`.

## 4. Sampling

- **Data.** IXI T1 (brain-development.org), already downloaded for the project. The held-out
  subjects' images have not been opened, processed or viewed. Their file names and the IXI
  demographics table were read to select them.
- **Never eligible:** the 150 training and 20 validation subjects of the enhancer
  (configs/split.json), the 20 E1 subjects and the pilot IXI002.
- **Selection rule** (`scripts/select_heldout.py`, E1's rule): age strata < 40, 40–59, ≥ 60 years
  with 18, 18 and 24 subjects; within a stratum, sites Guys, HH, IOP in turn; within a site, a
  fixed SHA-256 order of the subject number. The selected list is `configs/c1_subjects.txt` at tag
  `c1-prereg`, and its queues are in `configs/c1_selection.json`.
- **Advect subset (C2):** the first 6, 6 and 8 subjects picked in each stratum
  (`configs/c1_advect_subjects.txt`).
- **Sample size: 60.** Rationale: in E1, 20 subjects gave a 95 % interval of half-width about
  0.06 for a κ difference. 60 subjects should give about 0.035, so an equivalence margin of ±0.05
  can be met if the true difference is near E1's estimate. C2's effect (+0.145, half-width 0.02 on
  20 subjects) needs only the 20-subject subset.

## 5. Exclusions and missing data

- **QC exclusion (as E1):** a subject is excluded if any SynthSeg QC score of its level-0
  `original` baseline (E1b) is below 0.65. Each excluded subject is replaced by the next subject in
  the same stratum and site queue (`select_heldout.py --exclude`), until 60 are included. Every
  exclusion is reported.
- **Processing failure (as E1's deviation):** a segmentation with any QC below 0.5, an
  intracranial volume outside 0.9–1.1 of the subject's `original`, or a zero hippocampus
  (`cmt-segment --screen`) is segmented once more. If it fails again, the subject is excluded and
  replaced as above.
- A subject whose injection reports a missed target ratio is excluded and replaced as above.
- No other exclusions. No outlier removal.

## 6. Analysis plan (`scripts/confirm.py`)

- κ: ordinary least squares slope of measured on injected change over all levels, both
  hippocampi, all subjects of the condition. Differences of κ: paired by subject. 95 %
  intervals: subject-cluster bootstrap, 4000 resamples, seed 0.
- **C1 confirmed** if the upper bound of κ(original, E1b) is below 0.85.
- **C2 confirmed** if the lower bound of κ(E1b) − κ(E1) is above 0.05.
- **C3** is read with E1's rule (`decide`, margin 0.05): "equivalent within ±0.05" if the whole
  interval of κ(original) − κ(dl:L3_pr40) lies within (−0.05, +0.05); "no detectable difference"
  if the interval contains 0 but is not within the margin; "supported" (DL erases change) if the
  lower bound is above 0 and the estimate is at least 0.05; other outcomes as the rule names them.
- No interim analysis. The analysis runs once, after every subject is processed and segmented.
  Results are reported whatever they are, and HYPOTHESES.md continues to log any deviation.

## 7. Secondary, reported but not confirmatory

MDC95 of each condition from its sham pairs, and the same contrasts in each age stratum.

## 8. Timeline

Registration on OSF, then `scripts/c1_prepare.sh`, segmentation, `scripts/confirm.py`. Planned
completion: December 2026.
