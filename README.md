# commutator

**[f, T] = f∘T − T∘f**

Let f be an image enhancer and T a change in anatomy (atrophy). If f and T commute,
enhancing the follow-up scan gives the same anatomy change as the raw scans showed, and
disease progression passes through untouched. If they do not commute, the enhancer adds
progression or erases it.

This repository **measures the commutator** with injected changes of exactly known size,
and **trains it toward zero** with a deformation-equivariance regulariser. The setting is
DICOM-domain MRI enhancement used upstream of longitudinal brain volumetry.

> Enhancement is validated image by image (SNR, sharpness, cross-sectional volume agreement).
> Longitudinal volumetry sells something else: the *change* between two scans.
> Whether the change survives enhancement has not been measured directly.
> This repository measures it with injected changes whose size is known exactly.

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
  enhance/             surrogate / equivariant / classical enhancers (weeks 2–3)
  phantom.py           deterministic digital brain phantom (tests)
  cli.py               cmt-make-pairs
  cli_degrade.py       cmt-degrade
configs/e1_atrophy.yaml   pre-registered settings
scripts/e1_prepare.sh     SynthSeg + pairs + degraded pairs for a subject list
scripts/validate_phantom.py, scripts/validate_degradation.py
HYPOTHESES.md             pre-registration
AI_BUG_LOG.md             AI-generated code errors caught by physics checks
```

## Quickstart

```bash
pip install -e ".[dev]"
make test          # 68 tests, ~2.5 min (phantom injections included)
make validate      # regenerates docs/*_validation.md (degradation demo needs nilearn)

# real data (FreeSurfer >= 7.3 for mri_synthseg; IXI T1 from brain-development.org)
scripts/e1_prepare.sh subjects.txt /data/IXI-T1 work/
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
| ⏳ | first real IXI subjects (SynthSeg + pairs + degradation), checking CSF compensation on real anatomy |
| ⏳ | DICOM-domain enhancer surrogate (reduced replication of Jeong et al. 2024); E1–E3; F1 equivariant training |

## Limitations

- The surrogate enhancer is not a commercial product, and SynthSeg is not a commercial
  volumetry tool. Conclusions apply to the method class. The protocol is built to be
  rerun on real products.
- IXI provides magnitude images only, so k-space is synthesised with a smooth synthetic
  phase and a single coil. Parallel imaging enters only through an assumed g-factor noise
  penalty (no residual aliasing). The reference SNR of 25 is an assumption, with
  sensitivity runs pre-registered. The phase-encoding direction of the published protocol
  is not reported, and A–P is assumed.
- Injected atrophy is a smooth, volume-calibrated deformation, not a biophysical model
  of neurodegeneration.

## References

- Jeong G. et al. *All-in-One Deep Learning Framework for MR Image Reconstruction.* arXiv:2405.03684 (2024).
- Jung W. et al. *Reliability of brain volume measures of accelerated 3D T1-weighted images with deep learning-based reconstruction.* Neuroradiology (2024). doi:10.1007/s00234-024-03461-5
- Barnes J. et al. *A meta-analysis of hippocampal atrophy rates in Alzheimer's disease.* Neurobiol. Aging 30(11):1711–1723 (2009).
- Reuter M. et al. *Within-subject template estimation for unbiased longitudinal image analysis.* NeuroImage (2012).
- Arsigny V. et al. *A Log-Euclidean framework for statistics on diffeomorphisms.* MICCAI (2006).
- Billot B. et al. *SynthSeg: segmentation of brain MRI scans of any contrast and resolution without retraining.* Med. Image Anal. (2023).

IXI data: brain-development.org/ixi-dataset, CC BY-SA 3.0.
