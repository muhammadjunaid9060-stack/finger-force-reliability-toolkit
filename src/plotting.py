"""Publication-style diagnostic and reliability figures for the validation report.

Generates three PNG figures saved inside docs/figures/:
  1. qc_summary.png         - QC pass/flag counts + ground-truth confusion matrix
  2. bland_altman.png       - Pairwise Bland-Altman plots (S2-S1, S3-S1, S3-S2)
  3. reliability_forest.png - ICC(A,1) forest plot (95% CI) beside SEM & MDC95 bars
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_qc_summary(
    qc_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    summary: dict,
    output_path: Path,
) -> None:
    """Save a 2-panel QC overview: flag counts (left) and confusion matrix (right)."""
    fig, (ax_bar, ax_cm) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left panel: horizontal counts of passed vs. flagged primary reasons
    counts = qc_df["primary_flag"].replace("none", "passed (clean)").value_counts()
    counts = counts.sort_values(ascending=True)
    colors = [
        "#2ca02c" if label == "passed (clean)" else "#d62728" for label in counts.index
    ]

    bars = ax_bar.barh(counts.index, counts.values, color=colors, alpha=0.88)
    for bar, val in zip(bars, counts.values):
        ax_bar.text(
            val + max(counts.values) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            str(int(val)),
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    ax_bar.set_xlim(0, max(counts.values) * 1.15)
    ax_bar.set_xlabel("Number of Trials")
    ax_bar.set_title(
        f"Blind QC Outcomes (n = {summary['total_trials']})\n"
        f"Passed: {summary['passed']} | Flagged: {summary['flagged']}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_bar.grid(axis="x", alpha=0.25)

    # Right panel: confusion matrix vs. synthetic ground truth
    merged = pd.merge(
        qc_df[["trial_id", "primary_flag"]],
        meta_df[["trial_id", "injected_glitch"]],
        on="trial_id",
        how="inner",
    )
    crosstab = pd.crosstab(merged["injected_glitch"], merged["primary_flag"])
    matrix = crosstab.to_numpy(dtype=float)

    ax_cm.imshow(matrix, cmap="Blues", aspect="auto")
    ax_cm.set_xticks(range(len(crosstab.columns)))
    ax_cm.set_xticklabels(crosstab.columns, rotation=30, ha="right", fontsize=8.5)
    ax_cm.set_yticks(range(len(crosstab.index)))
    ax_cm.set_yticklabels(crosstab.index, fontsize=8.5)

    thresh = matrix.max() * 0.5 if matrix.size else 1.0
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            val = int(matrix[r, c])
            text_color = "white" if matrix[r, c] > thresh else "#222222"
            ax_cm.text(
                c,
                r,
                str(val),
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
                fontweight="bold" if val > 0 else "normal",
            )

    ax_cm.set_xlabel("Detected Primary Flag")
    ax_cm.set_ylabel("Actual Injected Glitch")
    ax_cm.set_title(
        f"QC vs. Ground Truth\n"
        f"Sens: {summary['sensitivity']:.1%} | Spec: {summary['specificity']:.1%}",
        fontsize=10.5,
        fontweight="bold",
    )

    fig.suptitle(
        "Signal Quality-Control (QC) Summary — Synthetic Benchmark",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_bland_altman(
    wide_df: pd.DataFrame,
    ba_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save side-by-side Bland-Altman plots colored by single- vs. multi-digit task."""
    n_panels = len(ba_df)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.8 * n_panels, 4.4), sharey=True)
    if n_panels == 1:
        axes = [axes]

    type_style = {
        "single_digit": ("#1f77b4", "o", "Single-digit"),
        "multi_digit": ("#ff7f0e", "^", "Multi-digit"),
    }

    for i, (ax, row) in enumerate(zip(axes, ba_df.itertuples(index=False))):
        s_b, s_a = row.comparison.split(" - ")
        a = wide_df[s_a].to_numpy(dtype=float)
        b = wide_df[s_b].to_numpy(dtype=float)
        mean_val = (a + b) / 2.0
        diff = b - a

        for t_key, (color, marker, label) in type_style.items():
            mask = (wide_df["task_type"] == t_key).to_numpy()
            if np.any(mask):
                ax.scatter(
                    mean_val[mask],
                    diff[mask],
                    c=color,
                    marker=marker,
                    s=38,
                    alpha=0.80,
                    edgecolors="white",
                    linewidths=0.4,
                    label=label if i == 0 else None,
                )

        ax.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
        ax.axhline(
            row.bias_N,
            color="#d62728",
            linestyle="-",
            linewidth=1.5,
            label=f"Mean bias" if i == 0 else None,
        )
        ax.axhline(
            row.loa_high_N,
            color="#d62728",
            linestyle="--",
            linewidth=1.2,
            label="95% LoA" if i == 0 else None,
        )
        ax.axhline(row.loa_low_N, color="#d62728", linestyle="--", linewidth=1.2)

        ax.set_title(
            f"{row.comparison} (n = {row.n_pairs})\n"
            f"Bias: {row.bias_N:+.2f} N | LoA: [{row.loa_low_N:+.2f}, {row.loa_high_N:+.2f}] N\n"
            f"Prop. bias: r = {row.prop_bias_r:.2f}, p = {row.prop_bias_p:.3f}",
            fontsize=9.3,
        )
        ax.set_xlabel("Mean Force Across Sessions (N)")
        if i == 0:
            ax.set_ylabel("Session Difference (N)")
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        fontsize=9,
    )
    fig.suptitle(
        "Pairwise Bland-Altman Agreement Across Sessions",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_forest(
    summary_df: pd.DataFrame,
    by_task_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save ICC(A,1) forest plot (with Koo & Li zones) beside SEM & MDC95 bars."""
    combined = pd.concat([summary_df, by_task_df], ignore_index=True)
    # Reverse order so all_tasks sits cleanly at the top
    plot_df = combined.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(plot_df))

    labels = [
        f"{row.group} (n={int(row.n_complete_pairs)})"
        for row in plot_df.itertuples(index=False)
    ]

    fig, (ax_icc, ax_err) = plt.subplots(
        1, 2, figsize=(13.2, 6.2), sharey=True, gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    # Shaded Koo & Li (2016) interpretation bands
    ax_icc.axvspan(-0.25, 0.50, color="#f8d7da", alpha=0.35, label="Poor (<0.50)")
    ax_icc.axvspan(0.50, 0.75, color="#fff3cd", alpha=0.40, label="Moderate (0.50–0.75)")
    ax_icc.axvspan(0.75, 0.90, color="#d1ecf1", alpha=0.40, label="Good (0.75–0.90)")
    ax_icc.axvspan(0.90, 1.05, color="#d4edda", alpha=0.45, label="Excellent (>0.90)")

    # Divider between aggregate rows (top 3) and individual tasks (bottom 8)
    divider_y = len(by_task_df) - 0.5
    ax_icc.axhline(divider_y, color="#555555", linestyle=":", linewidth=1.1)
    ax_err.axhline(divider_y, color="#555555", linestyle=":", linewidth=1.1)

    for y, row in zip(y_pos, plot_df.itertuples(index=False)):
        if np.isnan(row.icc2):
            continue
        is_summary = row.group in {"all_tasks", "single_digit", "multi_digit"}
        color = "#0b2e59" if is_summary else "#1f77b4"
        err_low = max(0.0, row.icc2 - row.icc2_ci_low)
        err_high = max(0.0, row.icc2_ci_high - row.icc2)

        ax_icc.errorbar(
            row.icc2,
            y,
            xerr=[[err_low], [err_high]],
            fmt="D" if is_summary else "o",
            color=color,
            ecolor=color,
            elinewidth=1.8 if is_summary else 1.3,
            capsize=4,
            markersize=6.5 if is_summary else 5.5,
        )

    ax_icc.set_yticks(y_pos)
    ax_icc.set_yticklabels(labels, fontsize=9)
    ax_icc.set_xlim(-0.25, 1.05)
    ax_icc.set_xlabel("ICC(A,1) with 95% Confidence Interval")
    ax_icc.set_title("Relative Reliability (ICC & 95% CI)", fontsize=10.5, fontweight="bold")
    ax_icc.grid(axis="x", alpha=0.25)
    ax_icc.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white")

    # Right panel: absolute error in Newtons (SEM_agreement vs. MDC95)
    bar_h = 0.36
    ax_err.barh(
        y_pos + bar_h / 2.0,
        plot_df["sem_agreement_N"].fillna(0.0),
        height=bar_h,
        color="#2ca02c",
        alpha=0.85,
        label="SEM (agreement)",
    )
    ax_err.barh(
        y_pos - bar_h / 2.0,
        plot_df["mdc95_N"].fillna(0.0),
        height=bar_h,
        color="#ff7f0e",
        alpha=0.85,
        label="MDC95",
    )

    ax_err.set_xlabel("Force (N)")
    ax_err.set_title(
        "Absolute Measurement Error (N)\n(Lower = tighter precision)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax_err.grid(axis="x", alpha=0.25)
    ax_err.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")

    fig.suptitle(
        "ICC Range-Restriction Effect: Relative Reliability vs. Absolute Error (N)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
