"""Automated signal quality-control (QC) checks for isometric force trials.

Inspects each trial BLIND (without looking at injected_glitch labels) to detect:
  1. flatline        - disconnected/dead channel (near-zero variation)
  2. clipping        - sensor hit its maximum range (saturation)
  3. baseline_offset - sensor not zeroed before contraction
  4. linear_drift    - baseline crept upward or downward across the trial
  5. high_noise      - excessive electronic/environmental noise during rest
  6. low_snr         - signal-to-noise ratio too low for reliable measurement

After inspecting all trials, compares detections against metadata.csv to report
how accurately the QC rules caught the labeled synthetic faults.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.generate_data import load_config


def inspect_channel(signal: np.ndarray, acq: dict, qc_cfg: dict) -> dict:
    """Run all QC checks on one 1D force signal (in Newtons) blind."""
    signal = np.asarray(signal, dtype=float)
    fs = float(acq["sampling_rate_hz"])
    sensor_limit = float(acq["sensor_limit_N"])

    n_samples = len(signal)
    n_rest_start = int(round(acq["rest_start_s"] * fs))
    n_rest_end = int(round(acq["rest_end_s"] * fs))

    signal_std = float(np.std(signal))

    # 1) Check for dead/disconnected sensor first (avoids divide-by-zero later)
    if signal_std < qc_cfg["min_signal_std_N"]:
        return {
            "signal_std_N": round(signal_std, 4),
            "baseline_offset_N": 0.0,
            "baseline_drift_N": 0.0,
            "drift_slope_N_per_s": 0.0,
            "rest_noise_std_N": round(signal_std, 4),
            "signal_amp_N": 0.0,
            "snr_db": float("nan"),
            "clipped_fraction": 0.0,
            "qc_pass": False,
            "primary_flag": "flatline",
            "qc_flags": "flatline",
        }

    # Split out the starting and ending rest windows
    rest_start = signal[:n_rest_start]
    rest_end = signal[n_samples - n_rest_end :]

    # 2) Baseline offset: mean force during starting rest (should be near 0 N)
    baseline_offset = float(np.mean(rest_start))

    # 3) Linear drift: shift from starting rest to ending rest
    rest_end_mean = float(np.mean(rest_end))
    baseline_drift = rest_end_mean - baseline_offset
    elapsed_s = max((n_samples / fs) - (acq["rest_start_s"] / 2.0) - (acq["rest_end_s"] / 2.0), 1e-9)
    drift_slope = baseline_drift / elapsed_s

    # 4) Noise level: remove any straight-line slope in rest_start so drift doesn't masquerade as noise
    x = np.arange(len(rest_start), dtype=float)
    slope, intercept = np.polyfit(x, rest_start, deg=1)
    rest_residuals = rest_start - (slope * x + intercept)
    rest_noise_std = float(np.std(rest_residuals, ddof=1))

    # 5) Signal-to-Noise Ratio (dB), using the 95th percentile of zero-centered force
    centered = signal - baseline_offset
    signal_amp = float(np.percentile(centered, 95))
    if rest_noise_std < 1e-9 or signal_amp <= 0.0:
        snr_db = float("nan")
    else:
        snr_db = float(20.0 * np.log10(signal_amp / rest_noise_std))

    # 6) Sensor clipping / saturation: fraction of samples stuck at +/- limit
    clip_threshold = sensor_limit * qc_cfg["clip_tolerance_ratio"]
    clipped_fraction = float(np.mean(np.abs(signal) >= clip_threshold))

    # Collect every rule that failed (in priority order)
    flags: list[str] = []
    if clipped_fraction >= qc_cfg["max_clipped_fraction"]:
        flags.append("clipping")
    if abs(baseline_offset) > qc_cfg["max_baseline_offset_N"]:
        flags.append("baseline_offset")
    if abs(baseline_drift) > qc_cfg["max_baseline_drift_N"]:
        flags.append("linear_drift")
    if rest_noise_std > qc_cfg["max_baseline_noise_std_N"]:
        flags.append("high_noise")
    if np.isnan(snr_db) or snr_db < qc_cfg["min_snr_db"]:
        flags.append("low_snr")

    return {
        "signal_std_N": round(signal_std, 4),
        "baseline_offset_N": round(baseline_offset, 4),
        "baseline_drift_N": round(baseline_drift, 4),
        "drift_slope_N_per_s": round(drift_slope, 4),
        "rest_noise_std_N": round(rest_noise_std, 4),
        "signal_amp_N": round(signal_amp, 4),
        "snr_db": round(snr_db, 2) if not np.isnan(snr_db) else float("nan"),
        "clipped_fraction": round(clipped_fraction, 4),
        "qc_pass": len(flags) == 0,
        "primary_flag": flags[0] if flags else "none",
        "qc_flags": ";".join(flags) if flags else "none",
    }


def run_qc_on_dataset(meta_df: pd.DataFrame, acq: dict, qc_cfg: dict) -> pd.DataFrame:
    """Inspect every trial listed in metadata.csv (only reading filepath & primary_digit)."""
    results = []

    for row in meta_df.itertuples(index=False):
        trial_df = pd.read_csv(row.filepath)
        metrics = inspect_channel(trial_df[row.primary_digit].to_numpy(), acq, qc_cfg)

        results.append(
            {
                "trial_id": row.trial_id,
                "subject_id": row.subject_id,
                "session": row.session,
                "task": row.task,
                "primary_digit": row.primary_digit,
                **metrics,
            }
        )

    return pd.DataFrame(results)


def evaluate_qc(qc_df: pd.DataFrame, meta_df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Compare blind QC decisions against the synthetic ground-truth answer key."""
    merged = pd.merge(
        qc_df[["trial_id", "qc_pass", "primary_flag"]],
        meta_df[["trial_id", "injected_glitch"]],
        on="trial_id",
        how="inner",
    )

    actual_bad = merged["injected_glitch"] != "none"
    pred_bad = ~merged["qc_pass"]

    tp = int((actual_bad & pred_bad).sum())
    tn = int((~actual_bad & ~pred_bad).sum())
    fp = int((~actual_bad & pred_bad).sum())
    fn = int((actual_bad & ~pred_bad).sum())

    total = len(merged)
    accuracy = (tp + tn) / total if total else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    summary = {
        "total_trials": total,
        "passed": int((~pred_bad).sum()),
        "flagged": int(pred_bad.sum()),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
    }

    crosstab = pd.crosstab(
        merged["injected_glitch"],
        merged["primary_flag"],
        rownames=["Actual"],
        colnames=["Detected"],
    )

    return summary, crosstab


def main() -> None:
    cfg = load_config("configs/default.yaml")
    data_dir = Path(cfg["project"]["data_dir"])
    meta_path = data_dir / "metadata.csv"

    meta_df = pd.read_csv(meta_path)
    qc_df = run_qc_on_dataset(meta_df, cfg["acquisition"], cfg["qc"])

    out_path = data_dir / "qc_results.csv"
    qc_df.to_csv(out_path, index=False)

    summary, crosstab = evaluate_qc(qc_df, meta_df)

    print(f"Saved blind QC results for {summary['total_trials']} trials to: {out_path}")
    print(f"Passed: {summary['passed']} | Flagged: {summary['flagged']}")
    print(
        f"Binary fault detection -> Accuracy: {summary['accuracy']:.1%} | "
        f"Sensitivity (glitches caught): {summary['sensitivity']:.1%} | "
        f"Specificity (clean passed): {summary['specificity']:.1%}"
    )
    print(
        f"Counts -> TP: {summary['tp']} | TN: {summary['tn']} | "
        f"FP: {summary['fp']} | FN: {summary['fn']}"
    )
    print("\nConfusion table (rows = actual glitch, columns = detected primary flag):")
    print(crosstab.to_string())


if __name__ == "__main__":
    main()
