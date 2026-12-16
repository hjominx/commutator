# C1 results: confirmatory study on 60 held-out IXI subjects

Plan: [`PREREGISTRATION_C1.md`](../PREREGISTRATION_C1.md), frozen at git tag `c1-prereg`
(commit `1b5e86f`) and registered on OSF before any held-out subject was processed:
[doi:10.17605/OSF.IO/WR957](https://doi.org/10.17605/OSF.IO/WR957). The hypotheses were
written after the exploratory study E1 ([`E1_RESULTS.md`](E1_RESULTS.md)) and say so.

## Timeline (UTC)

| | |
|---|---|
| 2026-12-14 13:29:00 | registration submitted on OSF (approved and public the same evening) |
| 2026-12-14 13:30:08 | `scripts/c1_prepare.sh` started |
| 2026-12-14 14:04 – 16:34 | stopped: the Python interpreter disappeared; environment rebuilt with identical packages (deviation, `HYPOTHESES.md`) |
| 2026-12-15 13:15 | QC report on the 480 `original` segmentations; IXI308 fails, replaced by IXI054 |
| 2026-12-16 08:27 | screen flags one broken segmentation; segmented once more as registered |
| 2026-12-16 08:51 | QC report on the final 60 subjects: all pass |
| 2026-12-16 09:08 | exclusion log and final subject set pushed (commit `7e08789`); then, in the same command, `scripts/confirm.py` run once (09:08:33) |

## Confirmatory results

60 subjects (18/18/24 by age, 6/6/8 per site in each stratum), 20 of them for C2. 95 %
intervals: subject-cluster bootstrap, 4000 resamples, seed 0. Source:
[`c1_results/confirm.json`](c1_results/confirm.json).

| | hypothesis | exploratory (E1 / E1b, 20 subjects) | **C1, held out** | registered decision |
|---|---|---|---|---|
| C1 | κ(original, E1b) < 0.85 | 0.651 [0.618, 0.683] | **0.636 [0.617, 0.654]**, n 60 | **confirmed** |
| C2 | κ(E1b) − κ(E1) > 0.05 | +0.145 [+0.123, +0.168] | **+0.140 [+0.125, +0.156]**, n 20 | **confirmed** |
| C3 | \|κ(original) − κ(dl:L3_pr40)\| < 0.05 | not measured on E1b | **−0.037 [−0.087, +0.009]**, n 60 | **no detectable difference; equivalence not shown** |

## Reading

1. **The measurement floor replicates.** On noise-free pairs with an injection that delivers
   the tissue loss its labels claim, SynthSeg reads 64 % of a local hippocampal change. The
   value on 60 new subjects is within 0.015 of the exploratory one, and the same in every age
   stratum (0.632–0.638). About a third of a local change is lost before any enhancement.
2. **The injection artefact replicates.** Warping intensities instead of conserving tissue
   lowers κ by 0.14, as in E1. Both C1 and C2 were near-certain to pass given their
   exploratory effects; they establish that those effects are not specific to the E1 subjects,
   nothing more.
3. **C3 is the test whose outcome was unknown.** The registered rule reads "no detectable
   difference": the interval contains 0, and its lower bound (−0.087) lies outside the ±0.05
   margin, so equivalence is not shown. The point estimate is negative, meaning the DL
   condition read slightly *more* change than the noise-free original (κ(dl) alone = 0.673
   [0.625, 0.724]); the interval does not separate this from 0, and nothing here supports a
   claim that enhancement amplifies change.
4. **What the interval does exclude.** Its upper bound is +0.009. Read directly (this is a
   reading of the interval, not a registered decision label), the data are incompatible with
   the DL chain removing more than about 0.01 of κ relative to the noise-free image, the
   direction of the concern this project set out to test.

### A prediction that failed

The plan expected a 95 % half-width of about 0.035 for C3 with 60 subjects, from E1's 0.06
with 20. The observed half-width is **0.048**. The DL condition varies more between subjects
than the E1 interval implied: its κ interval alone is 2.6 times as wide as that of `original`
(0.099 against 0.037). This, not the location of the estimate, is why equivalence within ±0.05
was not reached.

## Secondary analyses (registered, not confirmatory)

`python scripts/c1_secondary.py` → [`c1_results/secondary_mdc95.csv`](c1_results/secondary_mdc95.csv),
[`secondary_strata.csv`](c1_results/secondary_strata.csv).

**MDC95 from sham (0 %) pairs.** For `original`, both visits of a sham pair are the same image,
so the measured change is exactly 0 by construction.

| condition | sham pairs | bias (log %) | MDC95 (log %) | years of AD atrophy | years of normal ageing |
|---|---|---|---|---|---|
| dl:L3_pr40 (E1b) | 120 | +0.092 | **1.379** [1.203, 1.551] | 0.29 | 0.97 |

Annual hippocampal atrophy 4.66 %/yr (AD) and 1.41 %/yr (controls), Barnes et al. 2009.

**By age stratum.** Descriptive; none changes a decision.

| stratum | n | C1 κ(original) | C2 Δ (n) | C3 Δ | C3, E1 rule |
|---|---|---|---|---|---|
| < 40 | 18 | 0.636 [0.607, 0.664] | +0.144 [+0.112, +0.180] (6) | −0.066 [−0.150, +0.014] | no detectable difference |
| 40–59 | 18 | 0.632 [0.600, 0.663] | +0.150 [+0.125, +0.174] (6) | −0.085 [−0.193, +0.014] | no detectable difference |
| ≥ 60 | 24 | 0.638 [0.604, 0.671] | +0.130 [+0.110, +0.144] (8) | +0.020 [−0.042, +0.083] | no detectable difference |

The C3 estimates differ in sign between the two younger strata and the oldest, but every
interval contains 0 and the intervals overlap; the data give no basis for an age effect.

## Exclusions and deviations

Full record in [`HYPOTHESES.md`](../HYPOTHESES.md) ("C1 deviations", "C1 exclusion log") and
[`c1_records/`](c1_records/).

- **Missed target:** none (largest relative error 1.3e-6, tolerance 1e-4).
- **QC:** IXI308 (0.6418) failed and was replaced by IXI054 (0.7059), the next subject in the
  same stratum and site queue. All 60 final subjects pass (lowest 0.6522).
- **Processing failure:** one broken segmentation (`IXI427__a0__dl.L3_pr40__followup`, QC
  0.004, intracranial ratio 0.157) was segmented once more and passed (QC 0.698, ratio 1.0002).
- **Deviation:** the Python interpreter (python.org 3.13.12) disappeared mid-preparation; the
  environment was rebuilt on Homebrew Python 3.13.18 with every package at the same version
  and all 128 tests passing. Five subjects were processed entirely on 3.13.12.
- **Order:** every exclusion was decided and pushed before `confirm.py` was run; the analysis
  was run once.

## Limits

- One surrogate DL enhancer, trained on other IXI subjects; one simulated acceleration
  protocol (L3: 40 % phase resolution, GRAPPA 2); one volumetry tool (SynthSeg 2.0). The
  results bound this chain, not commercial products or other tools.
- Change is injected, not observed; the tissue-conserving injection is validated by its
  intensity budget (E1b), not by real follow-up scans.
- IXI is one public dataset from three London sites; the enhancer was trained on the same
  sites.
- Why the DL condition's estimate is negative, and why its subject-to-subject spread is larger,
  is not addressed here; any analysis of it is exploratory.

## Reproduce

```bash
python scripts/select_heldout.py --ixi-dir /data/IXI-T1 --demographics IXI.xls \
    --exclude "IXI308:SynthSeg QC 0.6418 below 0.65 on the level-0 original baseline"
scripts/c1_prepare.sh /data/IXI-T1 work
cmt-segment --pairs work/pairs_c --subjects configs/c1_subjects.txt --out work/cseg --only original
cmt-segment --pairs work/pairs_c --subjects configs/c1_subjects.txt --out work/cseg --qc-report
cmt-segment --pairs work/pairs_c --subjects configs/c1_subjects.txt --out work/cseg --only original dl:L3_pr40
cmt-segment --pairs work/pairs_ca --subjects configs/c1_advect_subjects.txt --out work/caseg --only original
cmt-segment --pairs work/pairs_c --subjects configs/c1_subjects.txt --out work/cseg --screen
python scripts/confirm.py
python scripts/c1_secondary.py
```
