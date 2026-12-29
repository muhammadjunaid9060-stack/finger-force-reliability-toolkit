# finger-force-reliability-toolkit

Automated signal quality-control (QC), trapezoid ramp segmentation, and multi-session test–retest reliability toolkit for 5-digit isometric finger-force recordings.

> **Data Disclosure:** All benchmark results below were generated on **synthetic (computer-generated)** multi-session force recordings (`src/generate_data.py`, fixed seed `42`). No human participant data or physical dynamometer hardware was used. The pipeline is intentionally decoupled from data generation so real CSV recordings (e.g., from a multi-digit dynamometer or open-access datasets such as Hyser) can be ingested by swapping the loader and adjusting `configs/default.yaml`.

---

## Pipeline Overview

```text
configs/default.yaml
        │
        ▼
src/generate_data.py   ──► 288 synthetic 5-digit trials (12 subjects × 3 sessions × 8 tasks)
        │                  with signal-dependent motor noise & 15% labeled sensor glitches
        ▼
src/qc.py              ──► Blind QC gate (flatline, clipping, offset, linear drift, noise, SNR)
        │
        ▼
src/segment.py         ──► Blind trapezoid phase detector (trimmed steady-state plateau)
        │
        ▼
src/reliability.py     ──► ICC(A,1) & ICC(C,1), SEM, MDC95, CV%, pairwise Bland–Altman
        │
        ▼
src/plotting.py        ──► Diagnostic PNG figures + Markdown validation report
src/validate.py            (sample_report/example_report.md)
```

---

## Quick Start (Reproduce Everything)

Requires **Python 3.11–3.14** (tested on Windows, Python 3.14.6, `pingouin` 0.7.0).

```bash
git clone [https://github.com/muhammadjunaid9060-stack/finger-force-reliability-toolkit.git](https://github.com/muhammadjunaid9060-stack/finger-force-reliability-toolkit.git)
cd finger-force-reliability-toolkit

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt

python -m src.generate_data
python -m src.validate --config configs/default.yaml
python -m pytest -v
```

---

## Synthetic Benchmark Results

All numbers below come from a single reproducible run (`configs/default.yaml`, seed `42`, `100 Hz`, injected session biases `S1: 0.00 N`, `S2: +0.50 N`, `S3: -0.20 N`). Full generated tables live in [`sample_report/example_report.md`](sample_report/example_report.md).

### 1. Signal Quality Control & Trapezoid Segmentation
- **Blind QC detection (288 trials):** 246 passed, 42 flagged (`Sensitivity = 100.0%`, `Specificity = 100.0%` across `baseline_offset`, `clipping`, `flatline`, `high_noise`, and `linear_drift`). *Note: synthetic faults are well separated; real human recordings sit closer to decision thresholds and require sensitivity/specificity tuning.*
- **Blind plateau segmentation (246 QC-passed trials):** 246 OK, 0 failed; mean core plateau `4.48 s → 7.53 s` (`3.06 s` avg duration), force **MAE = `0.0189 N`** (max error `0.0996 N`), mean steadiness **CV = `2.67%`**.

![Signal QC Summary](docs/figures/qc_summary.png)

### 2. Multi-Session Test–Retest Reliability (Complete 3-Session Pairs: 58 / 96)

| Group | `n` | `ICC(A,1)` | 95% CI | Koo & Li (2016) | `ICC(C,1)` | `SEM_agr` (N) | `MDC95` (N) | Within CV (%) |
| :--- | ---: | ---: | :---: | :--- | ---: | ---: | ---: | ---: |
| `all_tasks` | 58 | 0.9656 | [0.89, 0.98] | good to excellent | 0.9808 | 0.6197 | 1.7177 | 3.89 |
| `single_digit` | 41 | 0.9777 | [0.93, 0.99] | excellent | 0.9874 | 0.5691 | 1.5774 | 3.72 |
| `multi_digit` | 17 | 0.4390 | [0.09, 0.73] | poor to moderate | 0.6121 | 0.7274 | 2.0163 | 4.30 |

| Comparison | `n` | Mean Bias (N) | Injected Bias (N) | 95% LoA (N) | Prop. Bias (`r`, `p`) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| `S2 - S1` | 58 | +0.5506 | +0.50 | [-0.72, +1.82] | `r = -0.122, p = 0.361` |
| `S3 - S1` | 58 | -0.2734 | -0.20 | [-1.62, +1.08] | `r = -0.149, p = 0.264` |
| `S3 - S2` | 58 | -0.8240 | -0.70 | [-2.02, +0.38] | `r = -0.038, p = 0.775` |

![Pairwise Bland-Altman Agreement](docs/figures/bland_altman.png)

![ICC Forest Plot vs. SEM and MDC95](docs/figures/reliability_forest.png)

### Key Methodological Takeaways
- **ICC range-restriction effect:** Pooled and `single_digit` groups span weak little-finger through strong thumb forces, producing high `ICC(A,1)`. `multi_digit` tasks all track the thumb scaled by the multi-digit factor (`0.80`), compressing between-target variance and lowering `ICC(A,1)` despite nearly identical absolute error (`SEM` and `MDC95`).
- **Absolute agreement vs. consistency:** `ICC(A,1)` penalizes systematic session shifts (`S2: +0.50 N`, `S3: -0.20 N`), sitting below `ICC(C,1)` whenever inter-session bias is present.
- **No proportional bias:** Non-significant Pearson `p`-values across all session pairs confirm additive offset bias rather than multiplicative gain drift.

---

## Repository Structure

```text
finger-force-reliability-toolkit/
├── configs/default.yaml              # Acquisition, simulation, QC, segmentation & stats settings
├── src/
│   ├── generate_data.py              # Deterministic synthetic 5-digit trapezoid generator
│   ├── qc.py                         # Blind signal quality-control & evaluation vs. labels
│   ├── segment.py                    # Blind trapezoid ramp detection & plateau extraction
│   ├── reliability.py                # ICC(A,1)/ICC(C,1), SEM, MDC95, CV% & Bland-Altman
│   ├── plotting.py                   # Diagnostic & publication-style figure generators
│   └── validate.py                   # One-command CLI runner exporting Markdown report
├── tests/test_pipeline.py            # 11 pytest unit tests (QC, segmentation & stats edge cases)
├── docs/figures/                     # Generated preview & benchmark plots
├── sample_report/example_report.md   # Full generated sample validation report
├── requirements.txt                  # Minimal pinned dependencies (pingouin>=0.7.0)
└── LICENSE                           # MIT License
```

---

## References
- **Koo, T. K., & Li, M. Y. (2016).** A Guideline of Selecting and Reporting Intraclass Correlation Coefficients for Reliability Research. *Journal of Chiropractic Medicine*, 15(2), 155–163.
- **Weir, J. P. (2005).** Quantifying test-retest reliability using the intraclass correlation coefficient and the SEM. *Journal of Strength and Conditioning Research*, 19(1), 231–240.
- **Bland, J. M., & Altman, D. G. (1986).** Statistical methods for assessing agreement between two methods of clinical measurement. *The Lancet*, 1(8476), 307–310.
- **Rohleder, C., Sîmpetru, R., Wünsch, A., & Del Vecchio, A. (2026).** *MyoKin3X: A Myoelectric Framework for Full-Hand 3D Force Recording.* arXiv:2604.27949.
- **Oßwald, M., et al. (2025).** Task-specific motor units in the extrinsic hand muscles control single- and multidigit tasks of the human hand. *Journal of Applied Physiology*, 138(5), 1187–1200.

## License
MIT License — see [`LICENSE`](LICENSE).
