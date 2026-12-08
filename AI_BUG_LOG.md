# AI-generated code: errors caught, and how

Parts of this repository were drafted with an AI coding assistant. Every entry below
is an error that made it into a draft and was caught by a physics or consistency
check, not by reading the code. Each has a regression test.

Format: what was wrong → how it was detected (with the measured number) → fix → test.

---

### #1 Build config rejected (minor)
- **Wrong:** `pyproject.toml` declared `authors = [{name=..., email=""}]`.
- **Detected:** `pip install -e .` failed: `project.authors[0].email must be idn-email`.
- **Fix:** drop the empty field.

### #2 Expansion source bled into the shrinking structure
- **Wrong:** the CSF expansion weight was Gaussian-smoothed *across* the hippocampal
  boundary. Because it was scaled ×21 to balance a small CSF region, its tail made
  the hippocampal border voxels *grow* while the interior shrank.
- **Detected:** per-label Jacobian statistics. Inside the hippocampus, the map that
  should shrink it had J up to **1.028** (growth).
- **Fix:** disjoint supports (`w_t *= ~comp`, `w_c *= ~target`) after smoothing.
- **Test:** `test_inject.py::test_atrophy_is_spread_through_the_structure`.

### #3 Unphysical local strain in the temporal horn
- **Wrong:** only 171 voxels of CSF were within 3 mm, so the whole lost volume was
  forced into them.
- **Detected:** J_min = **0.67** (33 % local compression) next to the temporal horn for
  a 4 % change.
- **Fix:** widen the CSF search radius (3 → 12 mm, 1.5 mm steps) until CSF volume ≥
  0.5× structure volume, then fall back to non-protected tissue within 3 mm with a
  warning. Amygdalae are protected.
- **Result:** J range 0.974–1.026 at 4 %.
- **Test:** `test_inject.py::test_no_folding_and_mild_strain`.

### #4 Ground truth from hard labels is blind to the change
- **Wrong:** the draft reported the warped nearest-neighbour label map as ground truth.
- **Detected:** label-count ratio = **1.000** for a 4 % injected change. The mean
  boundary shift is 0.11 mm (2 %: 0.056 mm), about 1/20 of a voxel.
- **Fix:** ground truth = Jacobian integral, cross-checked by the warped
  partial-volume label. Hard labels are kept only for visual QC.
- **Test:** `test_inject.py::test_hard_labels_cannot_represent_the_change`.

### #5 Scaling and squaring less accurate than assumed
- **Wrong:** first-order initial step (id + v/2^N) and trilinear compositions.
- **Detected:** inverse consistency |exp(v)∘exp(−v) − id| = **0.060 voxel** on a
  2-voxel stress field.
- **Fix:** second-order Taylor start (id + d·v + d²/2·(Dv)v) plus cubic compositions.
  Error drops to **0.0006 voxel**, 40× smaller. For the linear field the error is now
  machine precision against the closed form.
- **Tests:** `test_field.py::test_inverse_consistency`, `::test_exp_of_linear_field`.

### #6 Forward-mode ground truth ambiguous — and the first diagnosis was wrong
- **Wrong:** in `forward` mode the Jacobian and partial-volume measurements of the
  change disagreed by **2.5 % of the change**.
- **First hypothesis (wrong):** inaccurate inverse map from trilinear compositions.
  Falsified by measurement: 2.46 % with order 1, 2.53 % with order 3.
- **Actual cause:** only the follow-up passes through interpolation. The measurement
  itself is asymmetric between time points, which is the same interpolation-asymmetry
  bias the halfway design exists to remove.
- **Halfway mode:** 0.01–0.03 % of the change.
- **Fix:** halfway is the E1 default. Forward is kept as a control and now warns when
  gt uncertainty > 1 % of the change.
- **Test:** `test_inject.py::test_forward_mode_shows_interpolation_asymmetry`.

### #7 A test that tested the wrong thing
- **Wrong:** a test asserted |div v − s| < 2 % of peak, with div taken by central
  differences, and failed at 3.1 %.
- **Diagnosis:** the 3.1 % was the truncation error of the finite-difference
  divergence on σ = 3 voxel sources, not a solver error.
- **Fix:** the exact identity (div v = s) is checked spectrally on the periodic domain.
  The padded case is checked with a tolerance justified by the FD error.
- **Test:** `test_field.py::test_poisson_divergence_*`.

### #8 POCS projection: wrong claim, measured and corrected
- **Wrong:** the draft POCS step used the common shortcut |x|·e^{iφ}. I first replaced it
  with a line projection, Re(x·e^{−iφ})·e^{iφ}, on the claim that the shortcut converges more
  slowly.
- **Measured** (5/8 partial Fourier, relative error):

  | variant | zero phase | realistic phase |
  |---|---|---|
  | shortcut | 3.9e-4 | **4.08e-3** |
  | line | **1.1e-4** | 4.46e-3 |
  | half-line | 2.0e-4 | 4.13e-3 |

  The claim was not supported: with realistic phase the line projection was 9 % *worse*.
- **Fix:** keep the exact projection onto the convex half-line {r·e^{iφ}: r ≥ 0}. It was
  chosen because it is a true POCS step. The data show no accuracy reason to prefer it.

### #9 g-factor map NaN on an empty image
- **Wrong:** the g-map centred on the intensity centroid, computed as Σx·w / Σw.
- **Detected:** noise-only tests (zero image) returned NaN noise for every R > 1 protocol.
- **Fix:** fall back to the geometric centre when Σw = 0.
- **Tests:** `test_degrade.py::test_nex_and_parallel_imaging_noise`, `::test_same_seed_*`.

### #10 A test image that broke the FFT's assumptions
- **Wrong:** the partial-Fourier test image filled the whole FOV, so the periodic FFT saw
  a wrap-around discontinuity. Its energy reached the self-conjugate Nyquist plane, which
  no symmetry argument can recover.
- **Detected:** zero-phase POCS error stalled at 4.8e-3. Per-k₁ error analysis showed
  0.39 in the Nyquist plane and less than 0.03 everywhere else.
- **Fix:** test images sit in zero background, like real MR images. Zero-phase POCS error
  is now 2e-4.
- **Lesson:** the "algorithm failure" was a property of the test object.

### #11 Training and inference conditioned on different noise quantities
- **Wrong:** the training context used the simulator's true σ, while inference can only
  *estimate* σ from the background.
- **Detected:** the background estimator reads 2 % high on conv and L3 and **6 % high**
  on VAL, because the g-map lifts the noise near the head. The network would have learned
  one meaning of σ and been given another.
- **Fix:** training now conditions on the same background estimator, applied per slice.
  The 2D and 3D estimates agree within 10 %.
- **Tests:** `test_enhance.py::test_volume_noise_estimator_accuracy`, `::test_2d_training_estimator_agrees_*`.

### #12 NLM "matched" on one region, tuned on another
- **Wrong:** the noise-reduction target was measured on the whole head, but h was tuned
  on a central crop.
- **Detected:** crop ratio 0.098 against a target of 0.0999, but the whole-head ratio came
  out **0.0226**, 4× more smoothing than intended.
- **Fix:** target and tuning use the same crop of the same region, white matter when
  labels exist (the pre-registered SNR is a WM quantity). Result: 0.1006 target, 0.0991
  achieved.

### #13 NLM that smooths at h = 0, and a filter per time point
- **Wrong (1):** skimage's `denoise_nl_means(sigma=…)` treats every patch distance below
  the noise level as zero, so it smooths even as h → 0.
- **Detected:** bisection ran down to h = 0 and still left ratio 0.44 against a target of
  0.71.
- **Fix:** plain NLM, no `sigma`. After the fix: target 0.7195, achieved 0.7229.
- **Wrong (2, design):** h was tuned per scan, which gives baseline and follow-up
  *different* operators, a source of artificial change in exactly the quantity E1
  measures.
- **Fix:** one h per subject × protocol, applied to every level and both time points.
  Runtime fell 4×.

### #14 `binary_dilation(iterations=0)` fills the array
- **Wrong:** scipy reads `iterations=0` as "repeat until nothing changes", so
  `head_mask(dilate_vox=0)` returned the whole volume.
- **Detected:** the fallback noise estimator returned σ = 0 on a masked image, and
  training preparation never cropped empty slices (128 slices kept, against 121 after
  the fix).
- **Fix:** no dilation means no call.
- **Test:** `test_enhance.py::test_noise_estimator_falls_back_when_background_is_masked`.

### #15 A regulariser too small to matter
- **Wrong:** the absolute commutator |f(Ty) − T f(y)| was about **1e-4**, against an L1
  term of about 3e-2, so the F1 weight would have had to be tuned blind over orders of
  magnitude.
- **Fix:** divide by the size of the change itself, |T f(y) − f(y)|, with the denominator
  detached. The relative commutator is 0 for a change passed through and 1 for a change
  erased (verified with an "eraser" network), i.e. 1 − κ at pixel level, so weights near
  0.1–1 are meaningful.
- **Test:** `test_enhance.py::test_commutator_is_zero_for_identity_and_one_when_change_is_erased`.

### #16 One number for two meanings
- **Wrong:** `collateral_max_abs_pct` counted every non-target structure, including the CSF
  compartments the injection expands on purpose, so the "worst collateral change" was the
  temporal horn doing its job.
- **Detected:** first real subject (IXI002, 4 %): the top entries were the temporal horns
  (+4.0 % / +3.8 %) and lateral ventricles (+0.94 % / +0.77 %); the largest change in a
  structure nobody asked to move was the ventral DC at 0.16 %.
- **Fix:** each entry carries a role. Compensation labels go to `compensation_change`;
  `collateral_top` and its maximum cover only the rest, with a warning above 0.5 %.
- **Test:** `test_inject.py::test_compensation_is_reported_apart_from_collateral`.

### #17 A sampling rule that sampled the young
- **Wrong:** the E1 selection rule (first file names of each site, round-robin) looked
  neutral but IXI numbers its early volunteers first, and they are young.
- **Detected:** applied to the IXI demographics before selecting anyone: 16 of 20 subjects
  under 40, none aged 60 or over, median 31.9 years against 48.5 for all usable IXI
  subjects. H-E, which needs atrophied anatomy, would have had none.
- **Fix:** age strata (< 40 / 40–59 / ≥ 60 with 6 / 6 / 8), sites taken in turn within each
  stratum, order fixed by a hash of the subject ID; the pilot subject is excluded and
  excluded subjects are replaced within their stratum and site. Logged under "Changes
  before the freeze" in HYPOTHESES.md.
- **Test:** `test_select.py` (quotas, eligibility, order independence, replacement).

### #18 A segmenter interface written from memory
- **Wrong:** the first `cmt-segment` passed SynthSeg a text file of inputs and one volume
  CSV for all of them, to be split by the CSV's subject column.
- **Detected:** before any real run, against FreeSurfer's SynthSeg page: with a text file
  as `--i`, `--vol` and `--qc` must also be text files listing one CSV per image. The
  single-CSV call would have failed on the first chunk. The same page confirms the
  volumes come from the soft segmentation, so counting label voxels would not reproduce
  them.
- **Fix:** one volume and one QC file per image, named after the image; an image counts as
  done when its CSV holds a row, so an interrupted chunk loses only unfinished images.
- **Test:** `test_e1.py::test_segment_runner_maps_rows_resumes_and_rejects_short_chunks`
  (a stand-in segmenter with the documented interface, one that drops an image).

### #19 A header that was not there
- **Wrong:** `read_volumes` looked for a `subject` column; FreeSurfer 8.2.0's mri_synthseg
  leaves the first header blank, so the image name arrived as an unnamed column.
- **Detected:** reading the first two real CSVs (IXI062, level 0) while the first chunk ran.
- **Effect:** none on results: images are named by their own CSV files and the QC check
  reads one row per file. A multi-row CSV would have lost its row names.
- **Fix:** a blank first column of names is read as `subject`; logged under Deviations.
- **Test:** `test_e1.py::test_reads_synthseg_csv_with_blank_first_header` (the real header).

### #20 A log that outgrew its header
- **Wrong:** the stall watchdog added two columns to `chunks.csv`, and new rows were
  appended under the old seven-column header. The next run could not read its own log.
- **Detected:** on the Mac, right after the first chunk of the restarted run (ParserError,
  "expected 7 fields, saw 9"). The test had started from an empty folder.
- **Effect:** the run stopped after 10 images; no image or volume was affected.
- **Fix:** the log is read row by row in either layout and rewritten in the current one
  before the next append.
- **Test:** `test_e1.py::test_chunk_log_written_in_the_old_layout_is_read_and_migrated`,
  built from the Mac's log as it was.

---

## Template

### #N Title
- **Wrong:**
- **Detected:** (check, measured number)
- **Fix:**
- **Test:**
