"""Test-retest reliability and agreement analysis across multiple sessions.

Computes standard validation metrics on QC-passed, successfully segmented trials
that have complete recordings across all configured sessions (listwise complete):
  - ICC2 (two-way random, absolute agreement, single measurement; same formula as A,1)
    with 95% CI and Koo & Li (2016) interpretation
  - ICC3 (two-way mixed, consistency, single measurement) for comparison
  - SEM_agreement & SEM_consistency (from two-way ANOVA variance components)
  - MDC95 = z * sqrt(2) * SEM_agreement (smallest real individual change)
  - Mean within-subject CV% across sessions
  - Pairwise Bland-Altman bias, 95% limits of agreement (LoA), and proportional bias test
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats

from src.generate_data import load_config


def rate_icc_value(value: float) -> str:
    """Map an ICC bound to Koo & Li (2016) reliability wording."""
    if np.isnan(value):
        return "n/a"
    if value < 0.50:
        return "poor"
    if value < 0.75:
        return "moderate"
    if value <= 0.90:
        return "good"
    return "excellent"


def format_icc_ci_rating(ci_low: float, ci_high: float) -> str:
    """Interpret the full 95% CI rather than only the point estimate."""
    low_label = rate_icc_value(ci_low)
    high_label = rate_icc_value(ci_high)
    if low_label == high_label:
        return low_label
    return f"{low_label} to {high_label}"


def build_complete_wide_table(seg_df: pd.DataFrame, sessions: list[str]) -> pd.DataFrame:
    """Pivot segmented plateau means to one row per (subject_id, task) across sessions.

    Drops any (subject_id, task) pair missing at least one session (e.g., QC-flagged).
    """
    ok_df = seg_df[seg_df["seg_ok"]].copy()

    wide = (
        ok_df.pivot_table(
            index=["subject_id", "task", "task_type", "primary_digit"],
            columns="session",
            values="plateau_mean_N",
            aggfunc="first",
        )
        .reset_index()
    )
    wide.columns.name = None

    for s in sessions:
        if s not in wide.columns:
            wide[s] = np.nan

    complete = wide.dropna(subset=sessions).copy().reset_index(drop=True)
    return complete


def compute_anova_sem(matrix: np.ndarray) -> tuple[float, float]:
    """Compute (SEM_agreement, SEM_consistency) from a complete (n_targets x k_sessions) matrix."""
    n, k = matrix.shape
    grand_mean = float(np.mean(matrix))
    row_means = np.mean(matrix, axis=1, keepdims=True)
    col_means = np.mean(matrix, axis=0, keepdims=True)

    ss_target = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_session = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_total = float(np.sum((matrix - grand_mean) ** 2))
    ss_error = max(0.0, ss_total - ss_target - ss_session)

    df_session = k - 1
    df_error = (n - 1) * (k - 1)

    ms_session = ss_session / df_session
    ms_error = ss_error / df_error

    # Variance component for systematic session shift (clamped at 0 if negative)
    var_session = max(0.0, (ms_session - ms_error) / n)
    sem_consistency = float(np.sqrt(ms_error))
    sem_agreement = float(np.sqrt(var_session + ms_error))
    return sem_agreement, sem_consistency


def compute_group_reliability(
    wide_df: pd.DataFrame,
    sessions: list[str],
    group_name: str,
    rel_cfg: dict,
) -> dict:
    """Compute ICC2/ICC3, SEM, MDC95, and within-subject CV% for one subset of pairs."""
    n_pairs = len(wide_df)
    k_sessions = len(sessions)
    z = float(rel_cfg["confidence_z"])

    if n_pairs < int(rel_cfg["min_complete_pairs"]) or k_sessions < 2:
        return {
            "group": group_name,
            "n_complete_pairs": n_pairs,
            "icc2": float("nan"),
            "icc2_ci_low": float("nan"),
            "icc2_ci_high": float("nan"),
            "icc2_ci_rating": "insufficient_n",
            "icc3": float("nan"),
            "sem_agreement_N": float("nan"),
            "sem_consistency_N": float("nan"),
            "mdc95_N": float("nan"),
            "within_cv_pct": float("nan"),
        }

    matrix = wide_df[sessions].to_numpy(dtype=float)
    sem_agreement, sem_consistency = compute_anova_sem(matrix)
    mdc95 = z * np.sqrt(2.0) * sem_agreement

    # Within-subject CV% across sessions for each (subject, task), then average
    row_means = np.mean(matrix, axis=1)
    row_stds = np.std(matrix, axis=1, ddof=1)
    valid = row_means > 1e-9
    within_cv_pct = float(np.mean(100.0 * row_stds[valid] / row_means[valid])) if np.any(valid) else float("nan")

    # Guard the exact-identity edge case (zero error & zero session shift)
    if np.allclose(matrix, matrix[:, [0]], atol=1e-12) and np.var(matrix[:, 0]) > 0:
        icc2 = icc3 = ci_low = ci_high = 1.0
    else:
        long_df = wide_df[["subject_id", "task"] + sessions].copy()
        long_df["target_id"] = long_df["subject_id"] + "__" + long_df["task"]
        melted = long_df.melt(
            id_vars="target_id",
            value_vars=sessions,
            var_name="session",
            value_name="plateau_mean_N",
        )
        icc_table = pg.intraclass_corr(
            data=melted,
            targets="target_id",
            raters="session",
            ratings="plateau_mean_N",
        ).set_index("Type")

        icc2_row = icc_table.loc["ICC(A,1)"]
        icc2 = float(icc2_row["ICC"])
        ci_low = float(icc2_row["CI95"][0])
        ci_high = float(icc2_row["CI95"][1])
        icc3 = float(icc_table.loc["ICC(C,1)", "ICC"])

    return {
        "group": group_name,
        "n_complete_pairs": n_pairs,
        "icc2": round(icc2, 4),
        "icc2_ci_low": round(ci_low, 4),
        "icc2_ci_high": round(ci_high, 4),
        "icc2_ci_rating": format_icc_ci_rating(ci_low, ci_high),
        "icc3": round(icc3, 4),
        "sem_agreement_N": round(sem_agreement, 4),
        "sem_consistency_N": round(sem_consistency, 4),
        "mdc95_N": round(mdc95, 4),
        "within_cv_pct": round(within_cv_pct, 2),
    }


def compute_bland_altman_table(
    wide_df: pd.DataFrame,
    sessions: list[str],
    confidence_z: float,
) -> pd.DataFrame:
    """Compute pairwise Bland-Altman statistics (b - a) for every session pair."""
    rows = []
    for i in range(len(sessions)):
        for j in range(i + 1, len(sessions)):
            s_a, s_b = sessions[i], sessions[j]
            a = wide_df[s_a].to_numpy(dtype=float)
            b = wide_df[s_b].to_numpy(dtype=float)

            diff = b - a
            mean_val = (a + b) / 2.0
            n = len(diff)

            bias = float(np.mean(diff))
            sd_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
            loa_low = bias - confidence_z * sd_diff
            loa_high = bias + confidence_z * sd_diff

            # Proportional bias test: does (S_b - S_a) grow with force magnitude?
            if n >= 3 and np.std(diff) > 1e-12 and np.std(mean_val) > 1e-12:
                r_val, p_val = stats.pearsonr(mean_val, diff)
            else:
                r_val, p_val = float("nan"), float("nan")

            rows.append(
                {
                    "comparison": f"{s_b} - {s_a}",
                    "n_pairs": n,
                    "bias_N": round(bias, 4),
                    "sd_diff_N": round(sd_diff, 4),
                    "loa_low_N": round(loa_low, 4),
                    "loa_high_N": round(loa_high, 4),
                    "prop_bias_r": round(float(r_val), 3) if not np.isnan(r_val) else float("nan"),
                    "prop_bias_p": round(float(p_val), 4) if not np.isnan(p_val) else float("nan"),
                }
            )

    return pd.DataFrame(rows)


def run_reliability(
    seg_df: pd.DataFrame,
    sessions: list[str],
    rel_cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run complete reliability & Bland-Altman analyses across overall, type, and task."""
    wide_df = build_complete_wide_table(seg_df, sessions)

    # 1) Main summary: overall + single_digit vs multi_digit
    summary_rows = [
        compute_group_reliability(wide_df, sessions, "all_tasks", rel_cfg),
        compute_group_reliability(
            wide_df[wide_df["task_type"] == "single_digit"],
            sessions,
            "single_digit",
            rel_cfg,
        ),
        compute_group_reliability(
            wide_df[wide_df["task_type"] == "multi_digit"],
            sessions,
            "multi_digit",
            rel_cfg,
        ),
    ]
    summary_df = pd.DataFrame(summary_rows)

    # 2) Detailed per-task breakdown (watch n_complete_pairs & wider 95% CIs!)
    task_rows = []
    for task_name in sorted(wide_df["task"].unique()):
        subset = wide_df[wide_df["task"] == task_name]
        task_rows.append(compute_group_reliability(subset, sessions, task_name, rel_cfg))
    by_task_df = pd.DataFrame(task_rows)

    # 3) Pairwise Bland-Altman agreement across all complete (subject, task) pairs
    ba_df = compute_bland_altman_table(wide_df, sessions, float(rel_cfg["confidence_z"]))

    return wide_df, summary_df, by_task_df, ba_df


def main() -> None:
    cfg = load_config("configs/default.yaml")
    data_dir = Path(cfg["project"]["data_dir"])
    sessions = cfg["simulation"]["sessions"]

    seg_df = pd.read_csv(data_dir / "segmented_trials.csv")
    wide_df, summary_df, by_task_df, ba_df = run_reliability(
        seg_df, sessions, cfg["reliability"]
    )

    total_possible = cfg["simulation"]["n_subjects"] * len(cfg["simulation"]["tasks"])
    wide_df.to_csv(data_dir / "reliability_pairs.csv", index=False)
    summary_df.to_csv(data_dir / "reliability_summary.csv", index=False)
    by_task_df.to_csv(data_dir / "reliability_by_task.csv", index=False)
    ba_df.to_csv(data_dir / "bland_altman_summary.csv", index=False)

    print(
        f"Complete 3-session (subject, task) pairs: {len(wide_df)} / {total_possible} "
        f"(pairs missing any QC-flagged session excluded listwise)"
    )
    print(f"Expected injected session biases -> S2-S1: +0.50 N | S3-S1: -0.20 N | S3-S2: -0.70 N")

    print("\n=== Test-Retest Reliability Summary (Overall & Task Type) ===")
    print(summary_df.to_string(index=False))

    print("\n=== Pairwise Bland-Altman Agreement (All Complete Pairs) ===")
    print(ba_df.to_string(index=False))

    print("\n=== Per-Task Reliability (smaller n -> wider 95% CIs) ===")
    print(by_task_df.to_string(index=False))

    print(f"\nSaved CSV tables to: {data_dir}")


if __name__ == "__main__":
    main()
