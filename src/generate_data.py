"""Generate synthetic multi-session 5-digit isometric trapezoid force-ramp data.

Note: All signals created by this script are SYNTHETIC (computer-generated) and
clearly labeled with any intentionally injected sensor glitches in metadata.csv.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

GLITCH_TYPES = [
    "baseline_offset",
    "linear_drift",
    "high_noise",
    "clipping",
    "flatline",
]

#load_config() reads configs/default.yaml so your script grabs all settings automatically.
def load_config(config_path: str = "configs/default.yaml") -> dict:
    """Read YAML settings file into a Python dictionary."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

#build_trapezoid_envelope() draws a clean 0 → 1 → 0 trapezoid template matching a 12-second isometric force trial (2 s rest → 2 s ramp up → 4 s hold → 2 s ramp down → 2 s rest).
def build_trapezoid_envelope(acq: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return time vector (seconds) and a 0-to-1 trapezoid contraction shape."""
    fs = acq["sampling_rate_hz"]
    t_rest1 = acq["rest_start_s"]
    t_up = acq["ramp_up_s"]
    t_hold = acq["plateau_s"]
    t_down = acq["ramp_down_s"]
    t_rest2 = acq["rest_end_s"]

    total_s = t_rest1 + t_up + t_hold + t_down + t_rest2
    n_samples = int(round(total_s * fs))
    time_s = np.arange(n_samples) / fs
    envelope = np.zeros(n_samples, dtype=float)

    i_up_start = int(round(t_rest1 * fs))
    i_hold_start = i_up_start + int(round(t_up * fs))
    i_down_start = i_hold_start + int(round(t_hold * fs))
    i_down_end = i_down_start + int(round(t_down * fs))

    envelope[i_up_start:i_hold_start] = np.linspace(
        0.0, 1.0, i_hold_start - i_up_start, endpoint=False
    )
    envelope[i_hold_start:i_down_start] = 1.0
    envelope[i_down_start:i_down_end] = np.linspace(
        1.0, 0.0, i_down_end - i_down_start, endpoint=False
    )

    return time_s, envelope

#simulate_trial() multiplies that trapezoid by each person's unique strength, adds realistic electronic + signal-dependent motor noise, and (15% of the time) sneaks in one labeled fault (baseline_offset, linear_drift, high_noise, clipping, or flatline).
def simulate_trial(
    time_s: np.ndarray,
    envelope: np.ndarray,
    digits: list[str],
    active_digits: list[str],
    base_force_map: dict,
    subject_strength: float,
    finger_profile: dict,
    multi_digit_factor: float,
    session_bias_N: float,
    baseline_noise_std_N: float,
    motor_noise_cv: float,
    sensor_limit_N: float,
    glitch: str,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, str, float]:
    """Create one 5-digit trial DataFrame plus its primary digit and expected peak force."""
    n_samples = len(time_s)
    is_multi = len(active_digits) > 1
    primary_digit = active_digits[0]
    expected_peak_N = 0.0

    columns: dict[str, np.ndarray] = {"time_s": time_s}

    for digit in digits:
        if digit in active_digits:
            scale = multi_digit_factor if is_multi else 1.0
            base_peak = base_force_map[digit] * subject_strength * finger_profile[digit] * scale
            day_variability = rng.normal(0.0, 0.03 * base_peak)
            peak_force = max(1.0, base_peak + session_bias_N + day_variability)

            if digit == primary_digit:
                expected_peak_N = float(peak_force)

            clean_force = envelope * peak_force

            # Amplifier overload simulation: boost before noise, clip after noise
            if glitch == "clipping" and digit == primary_digit:
                clean_force = clean_force * ((1.20 * sensor_limit_N) / peak_force)
        else:
            clean_force = np.zeros(n_samples, dtype=float)

        # Electronic noise + signal-dependent physiological motor noise
        elec_noise = rng.normal(0.0, baseline_noise_std_N, size=n_samples)
        motor_noise = rng.normal(0.0, motor_noise_cv * np.abs(clean_force))
        signal = clean_force + elec_noise + motor_noise

        # Inject specific fault into the primary active channel
        if digit == primary_digit:
            if glitch == "baseline_offset":
                signal = signal + rng.uniform(2.5, 4.0)
            elif glitch == "linear_drift":
                signal = signal + np.linspace(0.0, rng.uniform(3.0, 5.0), n_samples)
            elif glitch == "high_noise":
                signal = signal + rng.normal(0.0, 1.8, size=n_samples)
            elif glitch == "clipping":
                signal = np.clip(signal, -sensor_limit_N, sensor_limit_N)
            elif glitch == "flatline":
                signal = np.zeros(n_samples, dtype=float)

        columns[digit] = np.round(signal, 4)

    return pd.DataFrame(columns), primary_digit, round(expected_peak_N, 3)


def save_preview_figure(
    meta_df: pd.DataFrame,
    sensor_limit_N: float,
    output_path: Path,
) -> None:
    """Save a 2x3 plot comparing one clean trial against each injected glitch type."""
    panels = ["none"] + GLITCH_TYPES
    titles = {
        "none": "Clean Trial (Expected Trapezoid)",
        "baseline_offset": "Glitch: Baseline Offset (Not Zeroed)",
        "linear_drift": "Glitch: Linear Sensor Drift",
        "high_noise": "Glitch: High Noise (Low SNR)",
        "clipping": "Glitch: Sensor Clipping (30 N Limit)",
        "flatline": "Glitch: Flatline (Disconnected)",
    }

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)

    for ax, label in zip(axes.flat, panels):
        matches = meta_df[meta_df["injected_glitch"] == label]
        if matches.empty:
            ax.set_title(f"{titles[label]} (none sampled)")
            continue

        row = matches.iloc[0]
        trial_df = pd.read_csv(row["filepath"])
        digit = row["primary_digit"]

        ax.plot(trial_df["time_s"], trial_df[digit], linewidth=1.2, color="#1f77b4")
        ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)

        if label == "clipping":
            ax.axhline(
                sensor_limit_N,
                color="#d62728",
                linestyle="--",
                linewidth=1.1,
                label=f"Limit ({sensor_limit_N:.0f} N)",
            )
            ax.legend(loc="lower center", fontsize=8)

        ax.set_title(
            f"{titles[label]}\n({row['subject_id']} | {row['session']} | {row['task']})",
            fontsize=9.5,
        )
        ax.set_ylabel("Force (N)")
        ax.grid(True, alpha=0.25)

    for ax in axes[1]:
        ax.set_xlabel("Time (s)")

    fig.suptitle(
        "Synthetic 5-Digit Isometric Force-Ramp Examples (Primary Digit Shown)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config("configs/default.yaml")
    acq = cfg["acquisition"]
    sim = cfg["simulation"]

    rng = np.random.default_rng(cfg["project"]["random_seed"])
    data_dir = Path(cfg["project"]["data_dir"])
    trials_dir = data_dir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    figures_dir = Path(cfg["project"]["figures_dir"])
    time_s, envelope = build_trapezoid_envelope(acq)
    digits = acq["digits"]

    records = []

    for sub_idx in range(1, sim["n_subjects"] + 1):
        subject_id = f"sub-{sub_idx:02d}"
        # Each person has consistent natural strength & finger ratios across all days
        subject_strength = float(rng.uniform(0.75, 1.05))
        finger_profile = {
            d: float(np.clip(rng.normal(1.0, 0.05), 0.90, 1.08)) for d in digits
        }

        for session in sim["sessions"]:
            session_bias = float(sim["session_bias_N"][session])

            for task_name, active_digits in sim["tasks"].items():
                if rng.random() < sim["glitch_probability"]:
                    glitch = str(rng.choice(GLITCH_TYPES))
                else:
                    glitch = "none"

                trial_df, primary_digit, expected_peak_N = simulate_trial(
                    time_s=time_s,
                    envelope=envelope,
                    digits=digits,
                    active_digits=active_digits,
                    base_force_map=sim["base_force_N"],
                    subject_strength=subject_strength,
                    finger_profile=finger_profile,
                    multi_digit_factor=sim["multi_digit_factor"],
                    session_bias_N=session_bias,
                    baseline_noise_std_N=sim["baseline_noise_std_N"],
                    motor_noise_cv=sim["motor_noise_cv"],
                    sensor_limit_N=acq["sensor_limit_N"],
                    glitch=glitch,
                    rng=rng,
                )

                trial_id = f"{subject_id}_{session}_{task_name}"
                trial_path = trials_dir / f"{trial_id}.csv"
                trial_df.to_csv(trial_path, index=False)

                records.append(
                    {
                        "trial_id": trial_id,
                        "subject_id": subject_id,
                        "session": session,
                        "task": task_name,
                        "n_active_digits": len(active_digits),
                        "primary_digit": primary_digit,
                        "expected_peak_N": expected_peak_N,
                        "injected_glitch": glitch,
                        "filepath": trial_path.as_posix(),
                    }
                )

    meta_df = pd.DataFrame(records)
    meta_path = data_dir / "metadata.csv"
    meta_df.to_csv(meta_path, index=False)

    preview_path = figures_dir / "preview_raw_trials.png"
    save_preview_figure(meta_df, acq["sensor_limit_N"], preview_path)

    print(f"Generated {len(meta_df)} synthetic trials in: {trials_dir}")
    print(f"Saved manifest to: {meta_path}")
    print("\nGlitch breakdown:")
    print(meta_df["injected_glitch"].value_counts().to_string())
    print(f"\nSaved preview chart to: {preview_path}")

#main() loops through 12 subjects × 3 days × 8 tasks = 288 trials, saves each CSV + a master metadata.csv table (the ground-truth answer key), and draws a 6-panel visual preview.
if __name__ == "__main__":
    main()
