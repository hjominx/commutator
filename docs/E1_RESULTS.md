# E1 results

Completed 2026-12-09. The analysis follows HYPOTHESES.md as frozen at tag `prereg`. One
segmentation was repeated after the outcomes were seen; HYPOTHESES.md, *Deviations*, records
it with the results before and after, and no decision changed. Section 2 is exploratory and
was defined after the E1 outcomes. The scaling control (2.3), the registration analysis
(2.4) and the subject calibration (2.5) were written in HYPOTHESES.md, with their readings,
before they ran. The mass balance and the image check were recorded after their results. The
detectability table (2.5) only rescales numbers from section 1.

20 subjects. Levels 0 (sham), 1, 2 and 4 % per hippocampus, both sides. 160 observations per
condition. Intervals are 95 % subject-cluster bootstraps (4000 resamples).

## 1. Pre-registered analysis

### κ and MDC95 per condition

κ is the slope of measured against injected log change. MDC95 comes from the sham pairs, in
log % and in years of Alzheimer's-disease hippocampal atrophy (4.77 log % a year).

| condition | κ [95 % CI] | sham bias | MDC95 (log %) | MDC95 (years of AD) |
|---|---|---|---|---|
| original | 0.505 [0.478, 0.532] | 0.000 | 0.000 | 0.00 |
| accel:conv | 0.521 [0.425, 0.615] | +0.107 | 1.172 | 0.25 |
| accel:L3_pr40 | 0.510 [0.447, 0.575] | −0.058 | 1.404 | 0.29 |
| dl:conv | 0.543 [0.474, 0.617] | +0.197 | 1.009 | 0.21 |
| dl:L1_pr60 | 0.485 [0.405, 0.562] | +0.012 | 1.182 | 0.25 |
| dl:L2_pr50 | 0.555 [0.468, 0.633] | +0.155 | 1.539 | 0.32 |
| dl:L3_pr40 | 0.500 [0.447, 0.555] | −0.082 | 1.325 | 0.28 |
| dl:VAL_pr60_R3 | 0.520 [0.443, 0.594] | +0.188 | 2.169 | 0.45 |
| classical:L3_pr40 | 0.530 [0.468, 0.594] | −0.071 | 1.145 | 0.24 |
| dl_eq:L3_pr40 | 0.516 [0.463, 0.566] | −0.098 | 1.224 | 0.26 |
| mixed:L3_pr40 | 0.525 [0.450, 0.596] | −0.469 | 1.929 | 0.40 |
| mixed:L1_pr60 | 0.544 [0.471, 0.613] | +0.036 | 1.663 | 0.35 |
| mixed:L2_pr50 | 0.560 [0.472, 0.642] | +0.041 | 1.925 | 0.40 |
| mixed:VAL_pr60_R3 | 0.553 [0.486, 0.623] | −0.112 | 1.952 | 0.41 |

### Hypotheses

| | contrast | estimate [95 % CI] | decision |
|---|---|---|---|
| H-A | κ(original) − κ(dl:L3) | +0.005 [−0.058, +0.064] | no detectable difference; not equivalent within ±0.05 |
| H-C | κ(classical:L3) − κ(dl:L3) | +0.030 [−0.050, +0.109] | no detectable difference; SNR-gain matching ok |
| H-D | κ(dl_eq:L3) − κ(dl:L3) | +0.015 [−0.036, +0.070] | no detectable difference; quality bound violated (below) |
| H-E | H-A in the lowest minus the highest hippocampal tertile (7 v 7) | −0.028 [−0.164, +0.107] | no detectable difference |
| H-F | Spearman ρ, median UCE v 1 − κ(dl) over five protocols | +0.103 [−0.667, +0.721] | not supported |

- **H-B.** |sham bias| + MDC95 of a baseline on `accel:conv` and a follow-up on `dl:P`, in log %. One year
  of AD is 4.77.

  | P | value [95 % CI] |
  |---|---|
  | L3_pr40 | 2.398 [1.648, 3.042] |
  | L1_pr60 | 1.698 [1.356, 2.173] |
  | L2_pr50 | 1.965 [1.380, 2.659] |
  | VAL_pr60_R3 | 2.064 [1.597, 2.522] |

  Every upper bound is below one year of AD. The largest, L3, is 0.50 years of AD and 1.69
  years of normal ageing (1.42 log % a year).
- **H-D quality bound.** F1's weight (0.03) was chosen on validation, where it cost 0.482 dB
  of PSNR. On the E1 sham pairs the cost was 0.618 dB, against a bound of 0.5 dB, and the SNR
  gain was 12.1 % lower than dl's. The bound therefore fails on E1.

## 2. Where the floor comes from (exploratory)

Every condition has a κ of about 0.5, including `original`, the noise-free pair that no
enhancer touched. On `original` the ratio of measured to injected change is 0.517, 0.506 and
0.506 at 1, 2 and 4 %. The chain loses half of the injected change at the segmentation step,
before any enhancer acts. Three analyses locate the loss.

### 2.1 Mass balance (`scripts/floor_analysis.py mass-balance`)

Condition `original`, levels 1, 2 and 4 %, 60 pairs. Each entry is a change as a fraction of
the injected hippocampal loss.

| group | SynthSeg | ground truth |
|---|---|---|
| hippocampi | −0.509 [−0.536, −0.478] | −1.000 |
| amygdalae | −0.055 [−0.072, −0.038] | −0.010 |
| cerebral cortex | −0.075 [−0.152, −0.009] | +0.032 |
| ventral DC | −0.019 [−0.031, −0.004] | +0.032 |
| cerebral white matter | +0.006 [−0.047, +0.066] | −0.020 |
| CSF and ventricles | +0.451 [+0.353, +0.551] | +0.930 |
| intracranial | −0.250 [−0.337, −0.157] | 0 |

SynthSeg reads half of the loss at the hippocampus. It reads half of the gain in the CSF that
takes up the lost volume, although CSF has strong contrast against tissue. About 15 % of the
loss reappears as loss in neighbouring grey matter, which the injection left almost unchanged.
The intracranial volume, constant by construction, falls by a quarter of the injected loss.

### 2.2 Does the image carry the change? (`scripts/floor_analysis.py intensity`)

When tissue is exchanged for darker CSF, the summed intensity of a pair changes by
Σ_l I_l ΔV_l. The test sets the measured change of summed intensity against this prediction,
at the 4 % level for 20 pairs. Nothing changes outside the injection ROI. The prediction
depends on which intensity stands for each label, so the test gives a bracket rather than a
point:

| label intensities taken over | measured / predicted |
|---|---|
| the injection ROI | 0.883 [0.820, 0.942] |
| voxels within 6 mm of a hippocampus | 1.242 [1.204, 1.282] |

CSF near the hippocampi is 23 % brighter than CSF across the ROI, because most of it sits in
partial-volume voxels. Both readings lie far from 0.5. The image carries close to the full
change, and the halving happens when SynthSeg reads it.

### 2.3 Uniform scaling control (`scripts/scale_control.py`)

Each of the 20 images I0 was scaled about its brain centre, half-way in opposite directions,
so that every structure loses exactly 4 % (−4.082 log %). Both time points were segmented
with the E1 settings. Lowest QC is 0.663.

| structure | measured / injected [95 % CI] |
|---|---|
| hippocampi | **0.912 [0.850, 0.971]** |
| amygdalae | 0.942 [0.892, 0.997] |
| cerebral cortex | 0.892 [0.882, 0.901] |
| cerebral white matter | 1.017 [1.002, 1.031] |
| thalami | 0.987 [0.949, 1.024] |
| lateral ventricles | 1.041 [1.009, 1.074] |
| csf | 1.045 [1.006, 1.084] |
| intracranial | 0.966 [0.959, 0.975] |

The hippocampal volume loss is the same as at E1's 4 % level. The mean boundary shift, lost
volume over surface area, is therefore also the same: 0.089 mm (E1 manifests). SynthSeg reads
91 % of that shift when the whole head shrinks with it, and 51 % when the hippocampus shrinks
alone. The interval excludes both 0.5 and 1, so neither reading fixed in advance applies, and
the result is reported as it falls:

- about 9 points of the 50-point shortfall come from small changes being compressed in general;
- about 41 points come from the change being local and shape-altering.

### 2.4 Registration instead of segmentation (`scripts/reg_kappa.py`)

Each follow-up was registered to its baseline with SynthMorph's deformable model at its
default regularisation (lambda 0.5). The Jacobian determinant was then integrated over the
baseline hippocampus. 240 pairs, 160 observations per condition.

| condition | κ, SynthSeg mask | κ, injection mask | MDC95 (log %) | E1 κ (SynthSeg per time point) |
|---|---|---|---|---|
| original | 0.537 [0.515, 0.560] | 0.540 [0.518, 0.563] | 0.000 | 0.505 |
| dl:L3_pr40 | 0.535 [0.483, 0.587] | 0.537 [0.485, 0.589] | 1.127 | 0.500 |
| accel:L3_pr40 | 0.540 [0.481, 0.600] | 0.543 [0.484, 0.604] | 1.407 | 0.510 |

- κ(original) − κ(dl:L3) = +0.002 [−0.050, +0.056]: no detectable difference, not
  equivalent within ±0.05. This matches H-A in E1.
- κ(accel:L3) − κ(dl:L3) = +0.005 [−0.021, +0.031]: no detectable difference, equivalent
  within ±0.05.

Registration loses about 46 % of the injected change, against about 50 % for SynthSeg per time
point. The choice of mask makes almost no difference, so the loss arises in the registration
itself. The κ interval excludes both 0.5 and 1, so neither reading fixed in advance applies.
A method that compares the two time points directly does not escape the floor.

**Regularisation.** SynthMorph's warp smoothness was lowered on the first eight subjects,
condition `original`, levels 0 and 4 % (32 observations; `reg_kappa.py compare`):

| lambda | κ | κ − κ(0.5) |
|---|---|---|
| 0.5 (default) | 0.538 [0.496, 0.579] | |
| 0.25 | 0.626 [0.575, 0.676] | +0.088 [+0.078, +0.100] |
| 0.1 | 0.689 [0.635, 0.745] | +0.152 [+0.138, +0.169] |

Smoother warps lose more of the change. The reading fixed in advance applies: regularisation
accounts for a material part of the registration floor. At lambda 0.1 about 31 % is still
lost. Sham pairs stay at zero at every lambda.

### 2.5 Calibration and detectability in true-change units (`scripts/calibrate.py`)

**Subject calibration.** A clinic could inject a known change into a patient's own images,
read the chain's κ for that patient, and divide the patient's measured change by it. This was
simulated on the E1 measurements. Each target level was predicted from the other two, and the
results compared with dividing by the κ of the other 19 subjects. The method was written in
HYPOTHESES.md before it was computed.

| measurement | condition | RMSE raw | RMSE population κ | RMSE subject κ |
|---|---|---|---|---|
| SynthSeg | dl:L3_pr40 (primary) | 1.488 | 1.393 | 18.79 |
| SynthSeg | original | 1.358 | 0.561 | 1.378 |
| registration | original | 1.255 | 0.294 | 0.011 |
| registration | dl:L3_pr40 | 1.309 | 0.873 | 3.909 |

The subject's own κ helps only where the measurement has no noise (registration on
`original`). With the noise of an accelerated scan, a κ estimated from two calibration pairs is
sometimes near zero, and dividing by it makes the error far worse. A clinical version would
need many calibration injections per patient, with independent noise, or shrinkage towards
the population κ. Neither was tested. Dividing by the population κ lowers the error in most
conditions.

**Detectability.** MDC95 is measured on the chain's own scale. Divided by κ, it becomes the
smallest true change the chain can tell from none:

| condition | κ | MDC95 (measured, log %) | smallest detectable true change (log %) | years of AD |
|---|---|---|---|---|
| dl:conv | 0.543 | 1.009 | 1.86 | 0.39 |
| classical:L3_pr40 | 0.530 | 1.145 | 2.16 | 0.45 |
| accel:conv | 0.521 | 1.172 | 2.25 | 0.47 |
| dl_eq:L3_pr40 | 0.516 | 1.224 | 2.37 | 0.50 |
| dl:L1_pr60 | 0.485 | 1.182 | 2.44 | 0.51 |
| dl:L3_pr40 | 0.500 | 1.325 | 2.65 | 0.56 |
| accel:L3_pr40 | 0.510 | 1.404 | 2.75 | 0.58 |
| dl:L2_pr50 | 0.555 | 1.539 | 2.78 | 0.58 |
| mixed:L1_pr60 | 0.544 | 1.663 | 3.05 | 0.64 |
| mixed:L2_pr50 | 0.560 | 1.925 | 3.44 | 0.72 |
| mixed:VAL_pr60_R3 | 0.553 | 1.952 | 3.53 | 0.74 |
| mixed:L3_pr40 | 0.525 | 1.929 | 3.68 | 0.77 |
| dl:VAL_pr60_R3 | 0.520 | 2.169 | 4.17 | 0.87 |

In true-change units, MDC95 is about twice what the chain's own scale suggests. With a
single accelerated scan at each time point, a change of about half a year of AD atrophy is
needed before it can be told from none. With a protocol change between the visits, about three
quarters of a year is needed.

### 2.6 A tissue-conserving injection (E1b)

The limit found in section 3 was then fixed. E1b repeats E1's `original` pairs with one change:
outside the hippocampi, tissue moves as a density, so only the hippocampi lose tissue and the
volume the CSF gains is pure CSF. The acceptance check and the readings were written in
HYPOTHESES.md before any E1b pair existed.

| | E1 (warped intensities) | E1b (tissue conserved) |
|---|---|---|
| intensity budget R (1 = labelled loss delivered) | 0.690 [0.647, 0.736] | 1.084 [1.063, 1.109] |
| κ, SynthSeg | 0.505 [0.478, 0.532] | **0.651 [0.618, 0.683]** |
| κ, BSI within 6 mm | 0.405 [0.362, 0.450] | **0.785 [0.725, 0.838]** |
| κ, BSI within 3 mm | 0.247 [0.214, 0.281] | 0.474 [0.424, 0.523] |

- κ(E1b) − κ(E1) for SynthSeg = +0.145 [+0.123, +0.168]. By the reading fixed in advance, a
  material part of the E1 floor came from the injection.
- About a third of a local change still goes unread by SynthSeg when the injection delivers
  it in full. That part belongs to the measurement.
- BSI reads more than any other method tested, but not all of it.
- E1b slightly over-delivers (R 1.08), so its κ values are, if anything, a little low.

### 2.7 Reading

The E1 floor comes from measuring local, shape-changing atrophy. The image carries the change
(2.2), and SynthSeg follows the same sub-millimetre boundary shift when the whole head shrinks
with it (2.3). The floor is therefore not a lack of information in the image, and not an
inability to follow small boundary motion as such. The mass balance shows that SynthSeg does
not conserve volume either.

This qualifies the results of section 1:

- **Comparisons remain valid.** Every condition passes through the same measurement, so the
  differences in κ compare like with like. Suppose dl erased 20 % of the change that SynthSeg
  can read. κ(dl:L3) would then fall from about 0.50 to about 0.40. A difference of 0.10 lies
  outside the H-A interval, whose upper bound is +0.064.
- **Absolute sensitivity is capped.** Only the half of a local change that the measurement
  passes through can show an enhancer's effect. Any effect confined to the other half is
  invisible to both measurement chains tested here.

Registration (2.4) gives almost the same κ, so the floor is not a property of segmenting each
time point alone. Both methods lose about half of a change that is local and sits next to the
CSF that takes up the lost volume. SynthSeg reads a uniform change nearly in full; registration
was not run on the scaled pairs. For registration, part of the cause is spatial
smoothing. A smoother warp lets the hippocampal shrinkage and the neighbouring CSF expansion
cancel, and lowering SynthMorph's regularisation from 0.5 to 0.1 raises κ by 0.15. It does
not lift it to 1. Why SynthSeg compresses local change was not tested.

## 3. Limits

- **The injection under-delivers tissue loss** (fixed in E1b, 2.6). The injection warps intensities. The CSF that
  takes up the lost volume lies mostly in partial-volume voxels, on average 42 % tissue
  within 6 mm of the hippocampi. Expanding them adds tissue signal, which real ex vacuo
  enlargement does not. In pure-tissue units (ventricle CSF 0, grey matter 1), the noise-free
  4 % pairs lose 0.718 [0.652, 0.800] of the tissue that the label ground truth claims. A
  measurement that reads tissue content faithfully would therefore show κ near 0.7, not 1.
  Part of the floor in section 2 belongs to the injection model, not to the measurement.
  This affects:
  - the mass balance: SynthSeg's half of the CSF gain is close to what the image carries;
  - the image check: its bracket holds for label-mean intensities only;
  - the contrast with the scaling control: uniform scaling has no such dilution.
  The comparisons between conditions in section 1 are unaffected, because every condition
  starts from the same injected pairs. A tissue-conserving injection is the next step.

- The ground truth for neighbouring labels in 2.1 comes from the ten largest collateral changes
  in each manifest, plus every compensation label. The labels left out are small and cannot
  change the reading.
- 2.2 brackets the image's change (0.82 to 1.25 of the prediction). It does not pin it.
- 2.3 matches the mean boundary shift of the hippocampus, not its distribution. Scaling also
  moves the hippocampus by up to about 0.5 mm, to which a convolutional network should be close
  to indifferent; this was not tested.
- One segmenter, one injection model, IXI T1 images at 1 mm.

## Reproduce

```
cmt-segment --screen
cmt-analyze
python scripts/floor_analysis.py all
python scripts/scale_control.py run
python scripts/reg_kappa.py run --conditions original dl:L3_pr40 accel:L3_pr40
python scripts/reg_kappa.py run --reg 0.1 --only IXI062 IXI276 IXI292 IXI617 IXI104 IXI596 IXI063 IXI148 --levels 0 4 --out work/reg_r0.1
python scripts/reg_kappa.py compare work/reg work/reg_r0.25 work/reg_r0.1
python scripts/calibrate.py work/e1results/changes.csv --kappa work/e1results/kappa.csv
python scripts/calibrate.py work/reg/changes.csv
```
