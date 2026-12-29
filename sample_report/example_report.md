# Finger-Force Validation & Reliability Report

> **Data Disclosure:** Generated entirely on **synthetic (computer-generated)** 5-digit isometric trapezoid force recordings created by `src/generate_data.py` (seed `42`). No human participant data or physical dynamometer hardware was used.

## 1. Run Overview

- **Dataset:** 12 simulated subjects x 3 sessions (S1, S2, S3) x 8 tasks = **288 trials** at `100 Hz`
- **Injected session biases:** S1: +0.00 N, S2: +0.50 N, S3: -0.20 N
- **QC gate:** 246 passed, 42 flagged (excluded before segmentation)
- **Segmentation:** 246 OK, 0 failed (skipped 42 QC-flagged trials)
- **Complete 3-session pairs for reliability:** **58 / 96** (listwise complete across all sessions)

## 2. Signal Quality-Control (QC)

- **Binary fault detection:** Accuracy = **100.0%**, Sensitivity = **100.0%**, Specificity = **100.0%** (TP=42, TN=246, FP=0, FN=0)

| Actual | baseline_offset | clipping | flatline | high_noise | linear_drift | none |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_offset | 3 | 0 | 0 | 0 | 0 | 0 |
| clipping | 0 | 6 | 0 | 0 | 0 | 0 |
| flatline | 0 | 0 | 12 | 0 | 0 | 0 |
| high_noise | 0 | 0 | 0 | 11 | 0 | 0 |
| linear_drift | 0 | 0 | 0 | 0 | 10 | 0 |
| none | 0 | 0 | 0 | 0 | 0 | 246 |

![QC Summary](../docs/figures/qc_summary.png)

## 3. Automated Trapezoid Segmentation

- **Mean core plateau window:** `4.48 s` to `7.53 s` (avg duration `3.06 s`)
- **Force accuracy vs. ground truth:** MAE = **`0.0189 N`**, Max abs error = **`0.0996 N`**
- **Mean within-trial force steadiness (CV%):** **`2.67%`**

![Segmentation Example](../docs/figures/preview_segmentation.png)

## 4. Test-Retest Reliability & Agreement

### Overall & Task-Type Summary

| group | n_complete_pairs | icc2 | icc2_ci_low | icc2_ci_high | icc2_ci_rating | icc3 | sem_agreement_N | sem_consistency_N | mdc95_N | within_cv_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_tasks | 58 | 0.9656 | 0.89 | 0.98 | good to excellent | 0.9808 | 0.6197 | 0.4599 | 1.718 | 3.89 |
| single_digit | 41 | 0.9777 | 0.93 | 0.99 | excellent | 0.9874 | 0.5691 | 0.4261 | 1.577 | 3.72 |
| multi_digit | 17 | 0.439 | 0.09 | 0.73 | poor to moderate | 0.6121 | 0.7274 | 0.5122 | 2.016 | 4.3 |

### Pairwise Bland-Altman Agreement

| comparison | n_pairs | bias_N | sd_diff_N | loa_low_N | loa_high_N | prop_bias_r | prop_bias_p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S2 - S1 | 58 | 0.5506 | 0.6479 | -0.7194 | 1.821 | -0.122 | 0.361 |
| S3 - S1 | 58 | -0.2734 | 0.6889 | -1.624 | 1.077 | -0.149 | 0.264 |
| S3 - S2 | 58 | -0.824 | 0.6121 | -2.024 | 0.3756 | -0.038 | 0.7748 |

![Bland-Altman Agreement](../docs/figures/bland_altman.png)

### Per-Task Reliability Breakdown

| group | n_complete_pairs | icc2 | icc2_ci_low | icc2_ci_high | icc2_ci_rating | icc3 | sem_agreement_N | sem_consistency_N | mdc95_N | within_cv_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| multi_pinch | 6 | 0.7017 | 0.26 | 0.94 | poor to excellent | 0.7645 | 0.5352 | 0.4555 | 1.484 | 3.09 |
| multi_power_grip | 5 | 0.1768 | -0.12 | 0.77 | poor to good | 0.2706 | 0.8077 | 0.6145 | 2.239 | 4.92 |
| multi_tripod | 6 | 0.4547 | 0.01 | 0.87 | poor to good | 0.7495 | 0.818 | 0.4318 | 2.267 | 4.98 |
| single_index | 10 | 0.6415 | 0.21 | 0.89 | poor to good | 0.7741 | 0.5699 | 0.4118 | 1.58 | 3.87 |
| single_little | 6 | 0.7404 | 0.2 | 0.96 | poor to excellent | 0.8791 | 0.3875 | 0.2427 | 1.074 | 4.13 |
| single_middle | 8 | 0.5309 | 0.08 | 0.86 | poor to good | 0.713 | 0.8056 | 0.5437 | 2.233 | 4.96 |
| single_ring | 8 | 0.4747 | 0.06 | 0.84 | poor to good | 0.6431 | 0.4763 | 0.3373 | 1.32 | 3.82 |
| single_thumb | 9 | 0.8754 | 0.66 | 0.97 | moderate to excellent | 0.8994 | 0.4856 | 0.4305 | 1.346 | 2.07 |

![ICC Forest Plot vs. SEM and MDC95](../docs/figures/reliability_forest.png)

## 5. Key Statistical Takeaways

- **ICC range-restriction effect:** Pooled tasks (`all_tasks`, `single_digit`) span a wide force range (little finger through thumb), yielding high ICC(A,1). In contrast, `multi_digit` tasks all track the thumb scaled by the multi-digit factor (`0.80`), compressing between-target spread and lowering ICC despite nearly identical absolute error (`SEM`, `MDC95`, and `CV%`).
- **Absolute vs. relative reliability:** `ICC(A,1)` penalizes systematic session shifts, sitting below `ICC(C,1)` whenever day-to-day bias is present.
- **Proportional bias:** Non-significant Pearson `p`-values confirm the injected shifts were constant additive offsets rather than scale/gain errors.
- **Small-`n` caution:** Individual task groups have wide 95% CIs and should not be interpreted from point estimates alone.

## 6. Reproduce This Report

```bash
python -m src.generate_data
python -m src.validate --config configs/default.yaml
```
