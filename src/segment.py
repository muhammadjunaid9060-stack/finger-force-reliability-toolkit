"""Automated trapezoid force-ramp segmentation for QC-passed trials.

Detects each contraction phase BLIND from the waveform (no hardcoded timestamps):
  - rest start  -> before onset_s
  - ramp-up     -> onset_s to plateau_start_s
  - core hold   -> trimmed steady-state plateau (used to compute force metrics)
  - ramp-down   -> plateau_end_s to offset_s

Smoothing is used ONLY to detect clean boundaries; force mean, std, and CV% are
computed on the unsmoothed, baseline-corrected signal so true motor jitter stays intact.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from src.generate_data import load_config


def _longest_true_run(mask: np.ndarray) -> tuple[int, int] | None:
    """Return (start_idx, end_idx_exclusive) of the longest contiguous True block."""
    if not np.any(mask):
        return None

    padded = np.concatenate(([False], mask.astype(bool), [False]))
    diffs = np.diff(padded.astype(int))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    best = int(np.argmax(ends - starts))
    return int(starts[best]), int(ends[best])


def segment_trapezoid(
    time_s: np.ndarray,
    signal: np.ndarray,
    acq: dict,
    seg_cfg: dict,
) -> dict:
    """Find contraction boundaries and steady-state plateau force metrics."""
    time_s = np.asarray(time_s, dtype=float)
    signal = np.asarray(signal, dtype=float)
    fs = float(acq["sampling_rate_hz"])

    # Remove tiny residual resting offset before measuring force
    n_rest_start = int(round(acq["rest_start_s"] * fs))
    baseline_offset = float(np.mean(signal[:n_rest_start]))
    centered = signal - baseline_offset

    # Smooth gently ONLY for finding phase boundaries
    win_samples = max(1, int(round(seg_cfg["smooth_window_s"] * fs)))
    smoothed = uniform_filter1d(centered, size=win_samples, mode="nearest")

    ref_peak = float(np.percentile(smoothed, 95))
    empty_result = {
        "baseline_offset_N": round(baseline_offset, 4),
        "seg_ok": False,
        "onset_s": float("nan"),
        "plateau_start_s": float("nan"),
        "plateau_end_s": float("nan"),
        "plateau_duration_s": 0.0,
        "offset_s": float("nan"),
        "plateau_mean_N": float("nan"),
        "plateau_std_N": float("nan"),
        "plateau_cv_pct": float("nan"),
    }

    if ref_peak <= 0.0:
        return empty_result

    norm = smoothed / ref_peak

    # Longest block above 10% = active contraction (ignores stray noise spikes)
    active_run = _longest_true_run(norm >= seg_cfg["onset_threshold_ratio"])
    # Longest block above 90% = raw plateau region
    plateau_run = _longest_true_run(norm >= seg_cfg["plateau_threshold_ratio"])

    if active_run is None or plateau_run is None:
        return empty_result

    onset_idx, offset_idx = active_run
    p_start, p_end = plateau_run

    # Trim edges of the raw plateau to avoid ramp-up overshoot & early release
    raw_len = p_end - p_start
    trim = int(round(seg_cfg["plateau_margin_ratio"] * raw_len))
    core_start = p_start + trim
    core_end = p_end - trim
    core_duration_s = (core_end - core_start) / fs

    if core_end <= core_start or core_duration_s < seg_cfg["min_plateau_duration_s"]:
        return empty_result

    # Measure force & steadiness on the UNSMOOTHED, baseline-corrected signal
    plateau_vals = centered[core_start:core_end]
    plateau_mean = float(np.mean(plateau_vals))
    plateau_std = float(np.std(plateau_vals, ddof=1))
    plateau_cv_pct = (
        float(100.0 * plateau_std / plateau_mean)
        if plateau_mean > 1e-9
        else float("nan")
    )

    return {
        "baseline_offset_N": round(baseline_offset, 4),
        "seg_ok": True,
        "onset_s": round(float(time_s[onset_idx]), 3),
        "plateau_start_s": round(float(time_s[core_start]), 3),
        "plateau_end_s": round(float(time_s[core_end - 1]), 3),
        "plateau_duration_s": round(float(core_duration_s), 3),
        "offset_s": round(float(time_s[min(offset_idx, len(time_s) - 1)]), 3),
        "plateau_mean_N": round(plateau_mean, 4),
        "plateau_std_N": round(plateau_std, 4),
        "plateau_cv_pct": round(plateau_cv_pct, 2),
    }


def run_segmentation(
    meta_df: pd.DataFrame,
    qc_df: pd.DataFrame,
    acq: dict,
    seg_cfg: dict,
) -> tuple[pd.DataFrame, int]:
    """Segment every QC-passed trial and compare blind force estimates to ground truth."""
    merged = pd.merge(
        meta_df[
            [
                "trial_id",
                "subject_id",
                "session",
                "task",
                "n_active_digits",
                "primary_digit",
                "expected_peak_N",
                "filepath",
            ]
        ],
        qc_df[["trial_id", "qc_pass"]],
        on="trial_id",
        how="inner",
    )

    passed_df = merged[merged["qc_pass"]].copy()
    skipped_count = int(len(merged) - len(passed_df))

    records = []
    for row in passed_df.itertuples(index=False):
        trial_df = pd.read_csv(row.filepath)
        seg = segment_trapezoid(
            time_s=trial_df["time_s"].to_numpy(),
            signal=trial_df[row.primary_digit].to_numpy(),
            acq=acq,
            seg_cfg=seg_cfg,
        )

        error_N = (
            round(seg["plateau_mean_N"] - float(row.expected_peak_N), 4)
            if seg["seg_ok"]
            else float("nan")
        )
        abs_error_N = round(abs(error_N), 4) if seg["seg_ok"] else float("nan")

        records.append(
            {
                "trial_id": row.trial_id,
                "subject_id": row.subject_id,
                "session": row.session,
                "task": row.task,
                "task_type": "single_digit" if row.n_active_digits == 1 else "multi_digit",
                "n_active_digits": row.n_active_digits,
                "primary_digit": row.primary_digit,
                "expected_peak_N": row.expected_peak_N,
                **seg,
                "force_error_N": error_N,
                "abs_error_N": abs_error_N,
            }
        )

    return pd.DataFrame(records), skipped_count


def save_segmentation_preview(
    seg_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    acq: dict,
    seg_cfg: dict,
    output_path: Path,
) -> None:
    """Plot one clean segmented trial showing detected phases and plateau mean."""
    ok_rows = seg_df[seg_df["seg_ok"]]
    if ok_rows.empty:
        return

    row = ok_rows.iloc[0]
    filepath = meta_df.loc[meta_df["trial_id"] == row["trial_id"], "filepath"].iloc[0]
    trial_df = pd.read_csv(filepath)

    time_s = trial_df["time_s"].to_numpy()
    centered = trial_df[row["primary_digit"]].to_numpy() - row["baseline_offset_N"]
    win = max(1, int(round(seg_cfg["smooth_window_s"] * acq["sampling_rate_hz"])))
    smoothed = uniform_filter1d(centered, size=win, mode="nearest")

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.axvspan(
        row["onset_s"],
        row["offset_s"],
        color="#d9d9d9",
        alpha=0.35,
        label="Detected active contraction",
    )
    ax.axvspan(
        row["plateau_start_s"],
        row["plateau_end_s"],
        color="#2ca02c",
        alpha=0.18,
        label="Trimmed core plateau (measured)",
    )

    ax.plot(time_s, centered, color="#1f77b4", alpha=0.65, linewidth=1.1, label="Raw force (zeroed)")
    ax.plot(time_s, smoothed, color="#0b2e59", linewidth=1.4, label="Smoothed (for edge detection)")

    ax.axhline(
        row["plateau_mean_N"],
        color="#2ca02c",
        linestyle="--",
        linewidth=1.3,
        label=f"Measured mean: {row['plateau_mean_N']:.2f} N",
    )
    ax.axhline(
        row["expected_peak_N"],
        color="#d62728",
        linestyle=":",
        linewidth=1.5,
        label=f"Ground-truth peak: {row['expected_peak_N']:.2f} N",
    )

    ax.set_title(
        f"Automated Trapezoid Segmentation Example\n"
        f"({row['subject_id']} | {row['session']} | {row['task']} | "
        f"Error: {row['force_error_N']:+.3f} N | CV: {row['plateau_cv_pct']:.2f}%)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Force (N)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config("configs/default.yaml")
    data_dir = Path(cfg["project"]["data_dir"])
    figures_dir = Path(cfg["project"]["figures_dir"])

    meta_df = pd.read_csv(data_dir / "metadata.csv")
    qc_df = pd.read_csv(data_dir / "qc_results.csv")

    seg_df, skipped = run_segmentation(meta_df, qc_df, cfg["acquisition"], cfg["segmentation"])
    out_path = data_dir / "segmented_trials.csv"
    seg_df.to_csv(out_path, index=False)

    ok_df = seg_df[seg_df["seg_ok"]]
    failed_count = int(len(seg_df) - len(ok_df))

    print(f"Skipped {skipped} QC-flagged trials; segmented {len(seg_df)} QC-passed trials.")
    print(f"Saved segmented features to: {out_path}")
    print(f"Segmentation OK: {len(ok_df)} | Failed: {failed_count}")

    if not ok_df.empty:
        print(
            f"Mean core plateau window: {ok_df['plateau_start_s'].mean():.2f} s -> "
            f"{ok_df['plateau_end_s'].mean():.2f} s "
            f"(avg duration {ok_df['plateau_duration_s'].mean():.2f} s)"
        )
        print(
            f"Force accuracy vs. ground truth -> "
            f"MAE: {ok_df['abs_error_N'].mean():.4f} N | "
            f"Max abs error: {ok_df['abs_error_N'].max():.4f} N"
        )
        print(f"Mean force steadiness (CV%): {ok_df['plateau_cv_pct'].mean():.2f}%")

        print("\nSummary by task type:")
        summary = (
            ok_df.groupby("task_type")
            .agg(
                trials=("trial_id", "count"),
                mae_N=("abs_error_N", "mean"),
                mean_cv_pct=("plateau_cv_pct", "mean"),
                avg_duration_s=("plateau_duration_s", "mean"),
            )
            .round(4)
        )
        print(summary.to_string())

        preview_path = figures_dir / "preview_segmentation.png"
        save_segmentation_preview(seg_df, meta_df, cfg["acquisition"], cfg["segmentation"], preview_path)
        print(f"\nSaved segmentation plot to: {preview_path}")


if __name__ == "__main__":
    main()
