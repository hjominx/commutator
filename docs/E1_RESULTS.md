# E1 results

Completed 2026-12-09. The analysis follows HYPOTHESES.md as frozen at tag `prereg`. One
segmentation was repeated after the outcomes were seen; HYPOTHESES.md, *Deviations*, records
it with the results before and after, and no decision changed. Section 2 is exploratory and
was defined after the E1 outcomes. Of its analyses, only the scaling control (2.3) and its
reading were written in HYPOTHESES.md before it ran; the other two were recorded after their
results.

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

### 2.4 Reading

The E1 floor is a property of segmenting local, shape-changing atrophy with SynthSeg. It is
not a lack of information in the image, and it is not an inability to follow sub-millimetre
boundary motion as such. Why SynthSeg compresses local change was not tested. One plausible
reason is that a network trained to segment single images has nothing that keeps a local
change of a few percent in proportion. The mass balance shows that it does not conserve volume
either.

This qualifies the results of section 1:

- **Comparisons remain valid.** Every condition passes through the same segmenter, so the
  differences in κ compare like with like. Suppose dl erased 20 % of the change that SynthSeg
  can read. κ(dl:L3) would then fall from about 0.50 to about 0.40. A difference of 0.10 lies
  outside the H-A interval, whose upper bound is +0.064.
- **Absolute sensitivity is capped.** Only the half of a local change that SynthSeg passes
  through can show an enhancer's effect. Any effect confined to the other half is invisible to
  this measurement chain.

The natural next test is a measurement that compares the two time points directly instead of
segmenting each one alone, such as Jacobian integration after registration of follow-up to
baseline. It would show whether the floor belongs to cross-sectional segmentation or to the
images.

## 3. Limits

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
```
