"""Automated unit tests verifying QC rules, segmentation, and reliability math.

All tests run purely in memory (they do not modify data/ or sample_report/).
Run with:
    python -m pytest -v
"""

import numpy as np
import pandas as pd
import pytest

from src.generate_data import build_trapezoid_envelope, load_config
from src.qc import inspect_channel
from src.reliability import compute_bland_altman_table, compute_group_reliability
from src.segment import segment_trapezoid


def _make_clean_signal(acq: dict, peak_N: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Build a deterministic clean trapezoid with realistic low electronic noise."""
    rng = np.random.default_rng(0)
    time_s, envelope = build_trapezoid_envelope(acq)
    noise = rng.normal(0.0, 0.12, size=len(time_s))
    return time_s, envelope * peak_N + noise


def test_qc_clean_trapezoid_passes() -> None:
    cfg = load_config("configs/default.yaml")
    _, signal = _make_clean_signal(cfg["acquisition"], peak_N=20.0)

    result = inspect_channel(signal, cfg["acquisition"], cfg["qc"])

    assert result["qc_pass"] is True
    assert result["primary_flag"] == "none"
    assert result["snr_db"] > cfg["qc"]["min_snr_db"]


@pytest.mark.parametrize("fault", ["flatline", "clipping", "baseline_offset", "linear_drift", "high_noise"])
def test_qc_catches_all_five_fault_modes(fault: str) -> None:
    cfg = load_config("configs/default.yaml")
    acq = cfg["acquisition"]
    time_s, signal = _make_clean_signal(acq, peak_N=20.0)
    rng = np.random.default_rng(1)

    if fault == "flatline":
        corrupted = np.zeros_like(signal)
    elif fault == "clipping":
        _, env = build_trapezoid_envelope(acq)
        corrupted = np.clip(env * 36.0 + rng.normal(0.0, 0.12, size=len(time_s)), -30.0, 30.0)
    elif fault == "baseline_offset":
        corrupted = signal + 3.0
    elif fault == "linear_drift":
        corrupted = signal + np.linspace(0.0, 4.0, len(signal))
    elif fault == "high_noise":
        corrupted = signal + rng.normal(0.0, 1.5, size=len(signal))
    else:
        raise ValueError(f"Unknown fault: {fault}")

    result = inspect_channel(corrupted, acq, cfg["qc"])

    assert result["qc_pass"] is False
    assert result["primary_flag"] == fault


def test_segment_recovers_true_plateau_force() -> None:
    cfg = load_config("configs/default.yaml")
    time_s, signal = _make_clean_signal(cfg["acquisition"], peak_N=20.0)

    seg = segment_trapezoid(time_s, signal, cfg["acquisition"], cfg["segmentation"])

    assert seg["seg_ok"] is True
    assert seg["plateau_start_s"] >= 4.0
    assert seg["plateau_end_s"] <= 8.0
    assert abs(seg["plateau_mean_N"] - 20.0) < 0.05


def test_segment_rejects_flat_signal() -> None:
    cfg = load_config("configs/default.yaml")
    time_s, _ = build_trapezoid_envelope(cfg["acquisition"])

    seg = segment_trapezoid(time_s, np.zeros_like(time_s), cfg["acquisition"], cfg["segmentation"])

    assert seg["seg_ok"] is False


def test_reliability_identical_sessions_exact() -> None:
    sessions = ["S1", "S2", "S3"]
    wide_df = pd.DataFrame(
        {
            "subject_id": ["sub-01", "sub-02", "sub-03", "sub-04"],
            "task": ["single_thumb"] * 4,
            "S1": [10.0, 15.0, 20.0, 25.0],
            "S2": [10.0, 15.0, 20.0, 25.0],
            "S3": [10.0, 15.0, 20.0, 25.0],
        }
    )
    rel_cfg = {"confidence_z": 1.96, "min_complete_pairs": 3}

    stats_out = compute_group_reliability(wide_df, sessions, "identity", rel_cfg)

    assert stats_out["icc2"] == 1.0
    assert stats_out["icc3"] == 1.0
    assert stats_out["sem_agreement_N"] == 0.0
    assert stats_out["sem_consistency_N"] == 0.0
    assert stats_out["mdc95_N"] == 0.0
    assert stats_out["within_cv_pct"] == 0.0


def test_reliability_constant_shift_separates_icc2_and_icc3() -> None:
    sessions = ["S1", "S2", "S3"]
    wide_df = pd.DataFrame(
        {
            "subject_id": ["sub-01", "sub-02", "sub-03", "sub-04"],
            "task": ["single_thumb"] * 4,
            "S1": [10.0, 15.0, 20.0, 25.0],
            "S2": [12.0, 17.0, 22.0, 27.0],
            "S3": [14.0, 19.0, 24.0, 29.0],
        }
    )
    rel_cfg = {"confidence_z": 1.96, "min_complete_pairs": 3}

    stats_out = compute_group_reliability(wide_df, sessions, "shifted", rel_cfg)

    # Pure additive shift keeps ranking consistency perfect (ICC3=1.0),
    # while penalizing absolute agreement (ICC2 < ICC3) and SEM_agreement > 0.
    assert stats_out["icc3"] == pytest.approx(1.0, abs=1e-4)
    assert stats_out["icc2"] < stats_out["icc3"]
    assert stats_out["sem_consistency_N"] == pytest.approx(0.0, abs=1e-4)
    assert stats_out["sem_agreement_N"] == pytest.approx(2.0, abs=1e-4)
    assert stats_out["mdc95_N"] == pytest.approx(1.96 * np.sqrt(2.0) * 2.0, abs=1e-3)


def test_bland_altman_exact_bias_and_zero_sd() -> None:
    sessions = ["S1", "S2", "S3"]
    wide_df = pd.DataFrame(
        {
            "subject_id": ["sub-01", "sub-02", "sub-03", "sub-04"],
            "task": ["single_thumb"] * 4,
            "S1": [10.0, 15.0, 20.0, 25.0],
            "S2": [12.0, 17.0, 22.0, 27.0],
            "S3": [14.0, 19.0, 24.0, 29.0],
        }
    )

    ba_df = compute_bland_altman_table(wide_df, sessions, confidence_z=1.96).set_index("comparison")

    assert ba_df.loc["S2 - S1", "bias_N"] == 2.0
    assert ba_df.loc["S3 - S1", "bias_N"] == 4.0
    assert ba_df.loc["S3 - S2", "bias_N"] == 2.0
    assert ba_df.loc["S2 - S1", "sd_diff_N"] == 0.0
