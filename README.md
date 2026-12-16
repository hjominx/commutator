# commutator

**[f, T] = f∘T − T∘f**

Let f be an image enhancer and T a change in anatomy (atrophy). If f and T commute,
enhancing the follow-up scan gives the same anatomy change as the raw scans showed, and
disease progression passes through untouched. If they do not commute, the enhancer adds
progression or erases it.

This repository **measures the commutator** with injected changes of exactly known size,
and tests a deformation-equivariance regulariser that trains it toward zero. The setting is
DICOM-domain MRI enhancement used upstream of longitudinal brain volumetry.

> Enhancement is validated image by image (SNR, sharpness, cross-sectional volume agreement).
> Longitudinal volumetry sells something else: the *change* between two scans.
> Whether the change survives enhancement has not been measured directly.
> This repository measures it with injected changes whose size is known exactly.

**Confirmatory study (C1), preregistered:** [doi:10.17605/OSF.IO/WR957](https://doi.org/10.17605/OSF.IO/WR957)
(registered 2026-12-14, before any held-out subject was processed). On 60 IXI subjects that no
part of the project had used: the measurement floor (κ = 0.636) and the injection artefact
(+0.140) replicate; DL enhancement after accelerated acquisition shows no detectable loss of
change (Δκ = −0.037 [−0.087, +0.009]), but equivalence within ±0.05 was not shown. Report:
[`docs/C1_RESULTS.md`](docs/C1_RESULTS.md).

## Results (E1, 20 IXI subjects; full report in [`docs/E1_RESULTS.md`](docs/E1_RESULTS.md))

![floor decomposition](docs/figures/floor_decomposition.png)

1. **The DL enhancer did not erase change.** Under pre-registered rules, κ(no degradation)
   − κ(accelerated L3 + DL) = +0.005 [−0.058, +0.064]. Measured by registration instead of
   segmentation, it is +0.002 [−0.050, +0.056]. Neither NLM denoising nor the F1
   regulariser differed from plain DL. Equivalence within ±0.05 was not shown.
2. **The bottleneck is measurement, not enhancement.** Every condition, including the
   noise-free one, has κ ≈ 0.5: SynthSeg reads about half of a local hippocampal change.
   Registration (SynthMorph) reads 0.54, rising to 0.69 at lower warp regularisation.
   SynthSeg reads 0.91 of a uniform 4 % shrink with the same mean boundary shift.
3. **Part of that floor was the injection's.** A warp that carries intensities stretches
   partial-volume CSF (on average 42 % tissue near the hippocampus), so the image lost only
   69 % of the tissue the labels claimed. A tissue-conserving injection (E1b) delivers it
   (108 %) and lifts SynthSeg's κ to 0.65 (+0.145 [+0.123, +0.168]) and the boundary shift
   integral's to 0.79. About a third of a local change is still unread.
4. **In practice**, a true change of 0.4–0.9 years of AD hippocampal atrophy is needed
   before these chains can tell it from none; about three quarters of a year when the
   protocol changes between visits.

Every result outside the pre-registration is labelled exploratory, and
[`HYPOTHESES.md`](HYPOTHESES.md) records which readings were written before their results,
one segmentation repeated after the outcomes were seen, and two corrections of our own
wording.

## Confirmatory study C1 (60 held-out subjects; full report in [`docs/C1_RESULTS.md`](docs/C1_RESULTS.md))

Plan: [`PREREGISTRATION_C1.md`](PREREGISTRATION_C1.md), frozen at git tag `c1-prereg` and
registered on OSF ([doi:10.17605/OSF.IO/WR957](https://doi.org/10.17605/OSF.IO/WR957)) with
an archive of that tag. The hypotheses were written after E1, and say so.

| | hypothesis | E1 / E1b (exploratory) | **C1 (held out)** | decision |
|---|---|---|---|---|
| C1 | SynthSeg passes less than 85 % of a local change, κ(original, E1b) < 0.85 | 0.651 [0.618, 0.683] | **0.636 [0.617, 0.654]** | confirmed |
| C2 | the intensity-warping injection lowers κ, κ(E1b) − κ(E1) > 0.05 | +0.145 [+0.123, +0.168] | **+0.140 [+0.125, +0.156]** | confirmed |
| C3 | DL enhancement keeps change, \|κ(original) − κ(dl:L3_pr40)\| < 0.05 on E1b pairs | not measured on E1b | **−0.037 [−0.087, +0.009]** | no detectable difference; equivalence not shown |

60 held-out subjects (18/18/24 by age, balanced over the three sites; 20 of them for C2), the
frozen E1 enhancer (SHA-256 fixed), one analysis run after every exclusion was recorded. C1 and
C2 were near-certain given their exploratory effects; C3 was the open test. Its interval
excludes a loss of more than 0.009 in κ, but its half-width (0.048) was larger than the 0.035
the plan expected, so the ±0.05 margin was not met. One subject was replaced after failing QC
and one broken segmentation repeated, both by the registered rules; one deviation (the Python
interpreter was lost and rebuilt with identical packages) is logged in `HYPOTHESES.md`.

---

## Why

- The accepted validation of DL-enhanced accelerated 3D T1 for volumetry is
  cross-sectional agreement. In Jung et al. (Neuroradiology 2024), hippocampal ICC was
  0.979–0.988 and the regression slope 0.98. The same study reports no test–retest or
  longitudinal analysis.
- High ICC does not imply that change is preserved. A regression slope of 0.98 fits a
  prior that pulls anatomy toward the population mean. It equally fits plain regression
  dilution from measurement error in the reference. Cross-sectional data cannot tell
  the two apart. Only a change of known size can.
- The clinical stakes are small numbers. Hippocampal atrophy is 4.66 %/yr in AD and
  1.41 %/yr in controls (Barnes et al. 2009). A pipeline that attenuates change by
  20 % turns a year of AD progression into ~0.8 years.

## What E1 measures

```
I0 ──inject exactly a %──▶ (baseline, follow-up) ──same degradation / enhancement──▶ segment ──▶ measured change
                                   │                                                            │
                                   └──────────── ground-truth change (Jacobian integral) ───────┘
```

- **κ (change-transfer slope)**: slope of measured on injected change. κ = 1: change
  preserved. κ < 1: the pipeline erases part of it.
- **b**: change reported when nothing changed.
- **MDC95**: smallest change detectable from zero-change (sham) pairs.

Bias and MDC are also reported in *years of atrophy*. Hypotheses and decision rules are
pre-registered in [`HYPOTHESES.md`](HYPOTHESES.md).

## How atrophy is injected (`src/commutator/atrophy/`)

1. **Source.** s = −w_structure + β·w_CSF: smoothed indicator functions with disjoint
   supports, where β makes ∫s = 0. The structure loses volume and neighbouring CSF
   (temporal horn first) takes it up. This is ex-vacuo enlargement.
2. **Field.** Solve Δψ = s spectrally on a zero-padded grid, then set v = ∇ψ. Then
   div v = s, and tissue elsewhere is displaced but not compressed. Because the net
   source is zero, the far field decays like a dipole (r⁻³), so the map is local.
3. **Diffeomorphism.** φ_t = exp(t·v), computed by scaling and squaring with a
   second-order start and cubic compositions. φ_{−t} is the exact inverse.
4. **Calibration.** Brent's method on the amplitude (Gauss–Seidel over hemispheres)
   hits the requested volume ratio to 1e-4. The ratio is *measured* on the final map:
   ∫_structure det Dφ.
5. **Halfway pairing.** baseline = I0∘φ_{+½} and follow-up = I0∘φ_{−½}. Both time points
   go through the same interpolation, so interpolation blur cannot pose as change.
   This is the reasoning behind unbiased within-subject templates (Reuter et al. 2012).
   The `forward` mode (baseline untouched) is kept as a control.
6. **Two independent ground-truth measurements:** Jacobian integral and warped
   partial-volume label. Their disagreement, as a fraction of the change, is reported
   as the precision of the ground truth itself.

## Validation on a digital phantom

Full table: [`docs/phantom_validation.md`](docs/phantom_validation.md).

| | 1 % | 2 % | 4 % |
|---|---|---|---|
| ratio error (requested vs achieved) | < 1e-7 | < 1e-7 | < 2e-7 |
| ground-truth uncertainty, halfway (% of change) | 0.01 | 0.01 | 0.03 |
| Jacobian range | 0.994–1.006 | 0.987–1.013 | 0.974–1.026 |
| **mean boundary shift** | **0.028 mm** | **0.056 mm** | **0.113 mm** |
| amygdala collateral change | 0.021 % | 0.042 % | 0.084 % |

Forward pairing at 2 % has a ground-truth uncertainty of **2.54 % of the change**,
against 0.01 % for halfway. That gap is the interpolation-asymmetry bias, measured.

![phantom](docs/phantom_injection.png)

**The number that frames the project.** One year of AD hippocampal atrophy (~4 %) moves
the hippocampal boundary by ~0.1 mm, about a tenth of a voxel. In the phantom it changes
boundary intensities by ≤ 2 % of white-matter signal, which is below the per-voxel noise
of a clinical scan. Whatever denoises the image therefore also decides whether that year
is visible. This is a phantom estimate, and contrast and noise in real data differ.

## How acquisition is degraded (`src/commutator/degrade/`)

The protocols copy those of the published volumetry validation of DL-enhanced accelerated
3D T1 (Jung et al. 2024): phase resolution 100 / 60 / 50 / 40 % at GRAPPA 2, plus the
prospective 60 % at GRAPPA 3.

- **One noise level per k-space sample for every protocol.** It is calibrated once per
  subject so that `conv` has white-matter SNR 25. Relative SNR between protocols then
  follows from physics, not from a tuning knob: zero-filled image noise is σ_k·√(fraction
  acquired)·√R·g / √NEX. A test checks this to 2 %.
- **Synthetic smooth phase.** k-space computed from a magnitude image is Hermitian, so
  partial Fourier becomes an inverse crime: with zero phase, POCS recovers the missing
  part to 2e-4. With realistic phase the error rises 20× and POCS still beats zero-filling
  7×. Both cases are tests.
- **Geometry from the NIfTI header.** Readout, PE1 and PE2 are specified anatomically
  (default: sagittal MP-RAGE, phase resolution along A–P). Seeds are
  `seed_for(subject, level, time point, protocol)`.

**Same scan time, different missing information.** L3 (40 %, R=2) and VAL (60 %, R=3) both
take 0.40 of the reference time. On real anatomy (MNI152), L3 has WM SNR 39.5 at an
effective 2.5 mm A–P resolution. VAL has SNR 23.7 at 1.7 mm. An image-domain enhancer that
"restores" 1 mm from L3 has to supply what was never acquired.

### Unmeasured change energy (UCE): where disease change lives in k-space

`metrics/spectral.py` gives the fraction of a signal's energy outside the acquired k-space
window. Below is the 4 % hippocampal atrophy change on the phantom, change vs image:

| phase encoding | L1 (60 %) | L3 (40 %) |
|---|---|---|
| across the short axis (L–R) | **6.2 %** vs 0.01 % | **20.4 %** vs 0.07 % |
| along the long axis (A–P) | 0.4 % vs 0.01 % | 1.3 % vs 0.06 % |

Global fidelity metrics see the image column. Disease lives in the change column. The
ratio reaches ~300×, and the phase-encoding direction changes it 15-fold. `cmt-degrade`
records UCE for every real pair. Pre-registered hypothesis H-F tests whether attenuation
tracks it. Details: [`docs/degradation_validation.md`](docs/degradation_validation.md).

![MNI152 degradation](docs/degradation_mni152.png)

## The enhancer under test (`src/commutator/enhance/`)

This is a surrogate of a DICOM-domain enhancer, a reduced replication of the design in
Jeong et al. 2024: one network for many degradations, with acquisition parameters fed in
as context.

- **Network.** A 2.5D U-Net (3 adjacent slices → centre slice, 3.5 M parameters) with a
  FiLM context pathway. The context is phase resolution, partial Fourier, R, the
  estimated noise level and the requested denoising strength t (tunable denoising). It
  is residual, with a zero-initialised head, so an untrained network is exactly the
  identity.
- **Slices follow the protocol.** Volumes are reoriented losslessly so that every slice
  holds (PE1, readout), the plane where phase-resolution loss happens. An identity model
  reproduces any input orientation to 1e-6.
- **Training degradations are generated on the fly** with the same physics as
  `degrade/`. Every protocol operation acts along PE1, so a per-slice 2D version is
  *exact*: it matches the 3D model to 1e-5 (k_max) and 1e-4 (partial Fourier + POCS).
- **Conditioning on what can be measured.** The noise level in the context is the
  background estimate, in training as at inference, never the simulator's true σ.
  Inference sees only what a DICOM product sees: header parameters and the scan's own
  pixels. Each scan is enhanced independently.
- **F1: the commutator regulariser.** It adds `|f(T y) − T f(y)| / |T f(y) − f(y)|` for
  random sub-voxel deformations T with local volume change. The ratio is 0 when f
  passes a change through and 1 when f erases it, i.e. 1 − κ at pixel level. Its
  denominator is detached, so f cannot game it by exaggerating changes.
- **E3 control.** Non-local means tuned so that its white-matter high-frequency residual
  matches `dl`. There is **one operator per subject × protocol**: different filters on
  the two time points would create change by themselves.

```bash
cmt-split   --ixi-dir ~/data/IXI-T1 --e1 configs/e1_subjects.txt --n-train 150 --n-val 20   # E1 subjects excluded
cmt-prep    --ixi-dir ~/data/IXI-T1 --split configs/split.json --out work/prepared
cmt-train   --config configs/surrogate.yaml --out runs/dl                         # MPS on Apple Silicon
cmt-train   --config configs/surrogate.yaml --out runs/dl_eq --eq-weight 0.1     # F1
cmt-enhance --pairs work/pairs/IXI002 --model runs/dl/best.pt --tag dl
cmt-enhance --pairs work/pairs/IXI002 --tag classical --classical-match dl
python scripts/qc_pairs.py --pairs work/pairs/IXI002 --tags dl classical
```

QC on the phantom: injected 4 % change (rows 1–2, with ground-truth partial-volume
contours) and the follow-up under each protocol and enhancer (row 3):

![QC](docs/qc_phantom.png)

## Repository

```
src/commutator/
  atrophy/field.py     Poisson-gradient SVF, scaling & squaring, Jacobian, warping
  atrophy/inject.py    calibrated injection, halfway/forward pairing, sham pairs, report
  metrics/kappa.py     κ with subject-cluster bootstrap, paired Δκ, MDC95, years-of-atrophy
  segment/synthseg.py  mri_synthseg wrapper + volume CSV parser (volumetry back-end)
  degrade/kspace.py    k-space acquisition model: kmax, partial Fourier (POCS), elliptical, PI g-factor, NEX
  degrade/protocols.py the published validation protocols (conv, L1-L3, VAL)
  degrade/seeds.py     deterministic per-scan seeds
  metrics/spectral.py  unmeasured change energy (UCE)
  enhance/canonical.py lossless reorientation + protocol-aligned slice stacks
  enhance/noise.py     background (Rayleigh) noise estimate, intensity scale
  enhance/torch_degrade.py  on-the-fly batched degradation, exact per-slice version of degrade/
  enhance/unet.py      2.5D U-Net with FiLM context pathway
  enhance/losses.py    L1+SSIM, random volume-change fields, relative commutator (F1)
  enhance/prep.py      cmt-split (E1-excluding split), cmt-prep (training volumes)
  enhance/data.py      index-deterministic slice-stack sampling
  enhance/train.py     cmt-train (MPS/CUDA/CPU, resume, validation on published protocols)
  enhance/infer.py     cmt-enhance (dl / dl_eq / classical on E1 pairs)
  enhance/classical.py NLM matched to dl, one operator per subject x protocol
  select.py            cmt-select (E1 subjects: age-stratified, site-balanced, fixed hash order)
  e1/segment.py        cmt-segment (SynthSeg on every condition, chunked and resumable; QC check)
  e1/analyze.py        cmt-analyze (κ, MDC95, H-A to H-F with the pre-registered decision rules)
  e1/quality.py        NEMA SNR and PSNR on sham pairs (H-C matching, H-D bound)
  (atrophy/inject.py   compensation_fill: "advect" (E1) or "conserve" (E1b, tissue-conserving))
  phantom.py           deterministic digital brain phantom (tests)
  cli.py               cmt-make-pairs
  cli_degrade.py       cmt-degrade
configs/e1_atrophy.yaml   pre-registered settings, including the subject selection rule
configs/e1_subjects.txt   the 20 E1 subjects (written by cmt-select; e1_selection.json keeps the queues)
scripts/e1_prepare.sh     SynthSeg + pairs + degraded pairs for a subject list
scripts/validate_phantom.py, scripts/validate_degradation.py
scripts/qc_pairs.py       visual QC of a subject's pairs, protocols and enhancers
scripts/floor_analysis.py exploratory: mass balance, image check, injection intensity budget
scripts/scale_control.py  exploratory: uniform 4 % shrink through SynthSeg
scripts/reg_kappa.py      exploratory: κ by SynthMorph registration and Jacobian integration
scripts/bsi.py            exploratory: κ by boundary shift integral
scripts/calibrate.py      exploratory: subject calibration, smallest detectable true change
scripts/e1b_prepare.sh, scripts/compare_injections.py   E1b, the tissue-conserving injection
docs/E1_RESULTS.md        results; docs/figures/ report figures and make_figures.py
configs/surrogate.yaml    training configuration
HYPOTHESES.md             pre-registration (E1) and the log of exploratory analyses and deviations
PREREGISTRATION_C1.md     confirmatory study C1 (OSF doi:10.17605/OSF.IO/WR957)
configs/c1_confirm.yaml   C1 settings and decision thresholds
configs/c1_subjects.txt   the 60 held-out C1 subjects (c1_advect_subjects.txt: the 20 for C2;
                          c1_selection.json keeps the queues)
scripts/select_heldout.py C1 subject selection, excluding training, validation, E1 and pilot subjects
scripts/c1_prepare.sh     C1 pairs (both injections), degradation and the frozen DL enhancer
scripts/confirm.py        C1 analysis and decisions (run once)
scripts/c1_secondary.py   C1 registered secondary analyses (MDC95, age strata)
docs/C1_RESULTS.md        C1 results; docs/c1_results/ its tables, docs/c1_records/ QC and screen records
AI_BUG_LOG.md             AI-generated code errors caught by physics checks
```

## Quickstart

```bash
pip install -e ".[dev,train]"
make test          # 128 tests, ~6 min (phantom injections and a training smoke run included)
make validate      # regenerates docs/*_validation.md (degradation demo needs nilearn)

# real data (FreeSurfer >= 7.3 for mri_synthseg; IXI T1 from brain-development.org)
cmt-select --ixi-dir /data/IXI-T1 --demographics IXI.xls    # rewrites configs/e1_subjects.txt
scripts/e1_prepare.sh configs/e1_subjects.txt /data/IXI-T1 work/
cmt-segment --only original        # then: cmt-segment --qc-report (pre-registered exclusions)
cmt-segment --dry-run              # what is left, and how long it will take (~1 min per image on CPU)
cmt-segment                        # every condition in configs/e1_atrophy.yaml, resumable
cmt-segment --screen               # flag segmentations that failed as a process (see HYPOTHESES.md, Deviations)
python scripts/scale_control.py run  # exploratory: does SynthSeg see a uniform 4 % shrink in full?
python scripts/floor_analysis.py all  # exploratory: mass balance and image check (docs/E1_RESULTS.md)
python scripts/reg_kappa.py run --conditions original dl:L3_pr40 accel:L3_pr40  # exploratory: kappa by registration
python scripts/reg_kappa.py compare work/reg work/reg_r0.1  # same pairs, another SynthMorph regularisation
scripts/e1b_prepare.sh                # E1b: same subjects, tissue-conserving injection (work/pairs_tc)
python scripts/floor_analysis.py fill --pairs work/pairs_tc  # E1b acceptance: R near 1
python scripts/compare_injections.py  # kappa(original), E1 against E1b
cmt-analyze                        # work/e1results/summary.md, hypotheses.json, kappa.csv
# confirmatory study C1 (PREREGISTRATION_C1.md)
python scripts/select_heldout.py --ixi-dir /data/IXI-T1 --demographics IXI.xls
scripts/c1_prepare.sh /data/IXI-T1 work
cmt-segment --pairs work/pairs_c --subjects configs/c1_subjects.txt --out work/cseg --only original dl:L3_pr40
cmt-segment --pairs work/pairs_ca --subjects configs/c1_advect_subjects.txt --out work/caseg --only original
python scripts/confirm.py          # work/c1results/confirm.json
python scripts/c1_secondary.py     # MDC95 and age strata (registered secondary analyses)
# or one subject:
cmt-make-pairs --image work/resampled/IXI002_1mm.nii.gz --seg work/synthseg/IXI002_seg.nii.gz \
                --subject IXI002 --config configs/e1_atrophy.yaml --out work/pairs
cmt-degrade    --pairs work/pairs/IXI002 --image work/resampled/IXI002_1mm.nii.gz \
                --seg work/synthseg/IXI002_seg.nii.gz --config configs/e1_atrophy.yaml
```

Each pair directory contains `baseline.nii.gz`, `followup.nii.gz`, partial-volume ground
truth per structure (`gtpv_*`), nearest-neighbour labels for visual QC only (`gtseg_*`),
and `manifest.json` (full report, input SHA-256, git commit, library versions).

## Status

| | |
|---|---|
| ✅ | atrophy injection, κ/MDC metrics, SynthSeg wrapper, pre-registration |
| ✅ | k-space degradation replicating the published protocols, UCE metric, `cmt-degrade` |
| ✅ | surrogate enhancer (training, inference, F1 regulariser), NLM control, QC figures; smoke-trained on phantoms |
| ✅ | first real IXI subject end to end (SynthSeg → injection → degradation, 5.5 min on Apple Silicon) |
| ✅ | surrogate trained on IXI (MPS), F1 weight selected; E1 on 20 subjects, 1600 segmentations, pre-registered analysis |
| ✅ | exploratory: mass balance, uniform-scaling control, registration and BSI κ, calibration, E1b |
| ✅ | C1 confirmatory study preregistered on OSF (doi:10.17605/OSF.IO/WR957), 60 held-out subjects selected |
| ✅ | C1 on 60 held-out subjects: C1 and C2 confirmed, C3 no detectable difference (equivalence not shown); `docs/C1_RESULTS.md` |
| ⏳ | written report |

## Limitations

- The surrogate enhancer is not a commercial product, and SynthSeg is not a commercial
  volumetry tool. Conclusions apply to the method class. The protocol is built to be
  rerun on real products.
- IXI provides magnitude images only, so k-space is synthesised with a smooth synthetic
  phase and a single coil. Parallel imaging enters only through an assumed g-factor noise
  penalty (no residual aliasing). The reference SNR of 25 is an assumption, with
  sensitivity runs pre-registered. The phase-encoding direction of the published protocol
  is not reported, and A–P is assumed.
- E1's injection warps intensities, so expanding partial-volume CSF adds back tissue
  signal: its pairs carry 69 % of the labelled tissue loss. E1b fixes this for the
  noise-free condition only; the comparisons between conditions all start from E1 pairs.
- Injected atrophy is a smooth, volume-calibrated deformation, not a biophysical model
  of neurodegeneration. The lost volume goes to nearby CSF in proportion to its voxel
  count, so the temporal horn grows at about the hippocampal rate, slower than in
  Alzheimer's disease. The report lists this intended expansion (`compensation_change`)
  apart from unintended change elsewhere (`collateral_top`, largest 0.16 % on IXI002).
- The surrogate trains on IXI magnitude images as targets, which carry their own noise,
  and resamples them with nibabel rather than SynthSeg's resampler.

## References

- Jeong G. et al. *All-in-One Deep Learning Framework for MR Image Reconstruction.* arXiv:2405.03684 (2024).
- Jung W. et al. *Reliability of brain volume measures of accelerated 3D T1-weighted images with deep learning-based reconstruction.* Neuroradiology (2024). doi:10.1007/s00234-024-03461-5
- Barnes J. et al. *A meta-analysis of hippocampal atrophy rates in Alzheimer's disease.* Neurobiol. Aging 30(11):1711–1723 (2009).
- Reuter M. et al. *Within-subject template estimation for unbiased longitudinal image analysis.* NeuroImage (2012).
- Arsigny V. et al. *A Log-Euclidean framework for statistics on diffeomorphisms.* MICCAI (2006).
- Billot B. et al. *SynthSeg: segmentation of brain MRI scans of any contrast and resolution without retraining.* Med. Image Anal. (2023).
- Hoffmann M. et al. *SynthMorph: learning contrast-invariant registration without acquired images.* IEEE Trans. Med. Imaging 41(3):543–558 (2022).
- Freeborough P. A., Fox N. C. *The boundary shift integral: an accurate and robust measure of cerebral volume changes from registered repeat MRI.* IEEE Trans. Med. Imaging (1997).

IXI data: brain-development.org/ixi-dataset, CC BY-SA 3.0.
