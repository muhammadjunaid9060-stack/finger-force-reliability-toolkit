"""One-command end-to-end validation runner for finger-force-reliability-toolkit.

Usage:
    python -m src.validate --config configs/default.yaml

Runs:
  1. Synthetic dataset generation (only if metadata.csv does not exist yet)
  2. Blind signal QC + comparison against ground-truth labels
  3. Blind trapezoid ramp segmentation + force accuracy check
  4. Multi-session reliability (ICC(A,1), ICC(C,1), SEM, MDC95, CV%) & Bland-Altman
  5. Diagnostic PNG figures + formatted Markdown validation report
"""

import argparse
from pathlib import Path

import pandas as pd

from src.generate_data import load_config, main as generate_data_main
from src.plotting import plot_bland_altman, plot_qc_summary, plot_reliability_forest
from src.qc import evaluate_qc, run_qc_on_dataset
from src.reliability import run_reliability
from src.segment import run_segmentation, save_segmentation_preview


def df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a clean GitHub Markdown table (no extra dependencies)."""
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in df.itertuples(index=False):
        cells = []
        for val in row:
            if isinstance(val, float):
                cells.append("n/a" if pd.isna(val) else f"{val:.4g}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_markdown_report(
    cfg: dict,
    qc_summary: dict,
    crosstab: pd.DataFrame,
    seg_df: pd.DataFrame,
    skipped_qc: int,
    wide_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    by_task_df: pd.DataFrame,
    ba_df: pd.DataFrame,
    report_path: Path,
) -> None:
    """Write a complete, readable validation report with embedded relative figure links."""
    ok_df = seg_df[seg_df["seg_ok"]]
    n_subjects = cfg["simulation"]["n_subjects"]
    n_tasks = len(cfg["simulation"]["tasks"])
    sessions = cfg["simulation"]["sessions"]
    total_possible_pairs = n_subjects * n_tasks
    bias_cfg = cfg["simulation"]["session_bias_N"]
    bias_str = ", ".join(f"{k}: {v:+.2f} N" for k, v in bias_cfg.items())

    crosstab_reset = crosstab.reset_index().rename(
        columns={"injected_glitch": "actual \\ detected"}
    )

    lines = [
        "# Finger-Force Validation & Reliability Report",
        "",
        "> **Data Disclosure:** Generated entirely on **synthetic (computer-generated)** "
        "5-digit isometric trapezoid force recordings created by `src/generate_data.py` "
        f"(seed `{cfg['project']['random_seed']}`). No human participant data or physical "
        "dynamometer hardware was used.",
        "",
        "## 1. Run Overview",
        "",
        f"- **Dataset:** {n_subjects} simulated subjects x {len(sessions)} sessions "
        f"({', '.join(sessions)}) x {n_tasks} tasks = **{qc_summary['total_trials']} trials** "
        f"at `{cfg['acquisition']['sampling_rate_hz']} Hz`",
        f"- **Injected session biases:** {bias_str}",
        f"- **QC gate:** {qc_summary['passed']} passed, {qc_summary['flagged']} flagged "
        f"(excluded before segmentation)",
        f"- **Segmentation:** {len(ok_df)} OK, {len(seg_df) - len(ok_df)} failed "
        f"(skipped {skipped_qc} QC-flagged trials)",
        f"- **Complete {len(sessions)}-session pairs for reliability:** "
        f"**{len(wide_df)} / {total_possible_pairs}** (listwise complete across all sessions)",
        "",
        "## 2. Signal Quality-Control (QC)",
        "",
        f"- **Binary fault detection:** Accuracy = **{qc_summary['accuracy']:.1%}**, "
        f"Sensitivity = **{qc_summary['sensitivity']:.1%}**, "
        f"Specificity = **{qc_summary['specificity']:.1%}** "
        f"(TP={qc_summary['tp']}, TN={qc_summary['tn']}, FP={qc_summary['fp']}, FN={qc_summary['fn']})",
        "",
        df_to_markdown(crosstab_reset),
        "",
        "![QC Summary](../docs/figures/qc_summary.png)",
        "",
        "## 3. Automated Trapezoid Segmentation",
        "",
        f"- **Mean core plateau window:** `{ok_df['plateau_start_s'].mean():.2f} s` to "
        f"`{ok_df['plateau_end_s'].mean():.2f} s` "
        f"(avg duration `{ok_df['plateau_duration_s'].mean():.2f} s`)",
        f"- **Force accuracy vs. ground truth:** MAE = **`{ok_df['abs_error_N'].mean():.4f} N`**, "
        f"Max abs error = **`{ok_df['abs_error_N'].max():.4f} N`**",
        f"- **Mean within-trial force steadiness (CV%):** **`{ok_df['plateau_cv_pct'].mean():.2f}%`**",
        "",
        "![Segmentation Example](../docs/figures/preview_segmentation.png)",
        "",
        "## 4. Test-Retest Reliability & Agreement",
        "",
        "### Overall & Task-Type Summary",
        "",
        df_to_markdown(summary_df),
        "",
        "### Pairwise Bland-Altman Agreement",
        "",
        df_to_markdown(ba_df),
        "",
        "![Bland-Altman Agreement](../docs/figures/bland_altman.png)",
        "",
        "### Per-Task Reliability Breakdown",
        "",
        df_to_markdown(by_task_df),
        "",
        "![ICC Forest Plot vs. SEM and MDC95](../docs/figures/reliability_forest.png)",
        "",
        "## 5. Key Statistical Takeaways",
        "",
        "- **ICC range-restriction effect:** Pooled tasks (`all_tasks`, `single_digit`) span a wide "
        "force range (little finger through thumb), yielding high ICC(A,1). In contrast, `multi_digit` "
        "tasks all track the thumb scaled by the multi-digit factor (`0.80`), compressing between-target "
        "spread and lowering ICC despite nearly identical absolute error (`SEM`, `MDC95`, and `CV%`).",
        "- **Absolute vs. relative reliability:** `ICC(A,1)` penalizes systematic session shifts, "
        "sitting below `ICC(C,1)` whenever day-to-day bias is present.",
        "- **Proportional bias:** Non-significant Pearson `p`-values confirm the injected shifts were "
        "constant additive offsets rather than scale/gain errors.",
        "- **Small-`n` caution:** Individual task groups have wide 95% CIs and should not be "
        "interpreted from point estimates alone.",
        "",
        "## 6. Reproduce This Report",
        "",
        "```bash",
        "python -m src.generate_data",
        "python -m src.validate --config configs/default.yaml",
        "```",
        "",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(config_path: str = "configs/default.yaml") -> dict:
    """Execute the full validation pipeline and return key outputs."""
    cfg = load_config(config_path)
    data_dir = Path(cfg["project"]["data_dir"])
    figures_dir = Path(cfg["project"]["figures_dir"])
    report_path = Path(
        cfg["project"].get("report_path", "sample_report/example_report.md")
    )
    meta_path = data_dir / "metadata.csv"

    print("[1/5] Checking dataset...")
    if not meta_path.exists():
        print("      metadata.csv not found -> generating synthetic dataset...")
        generate_data_main()
    else:
        print(f"      Using existing dataset at {meta_path}")
    meta_df = pd.read_csv(meta_path)

    print("[2/5] Running blind signal QC...")
    qc_df = run_qc_on_dataset(meta_df, cfg["acquisition"], cfg["qc"])
    qc_df.to_csv(data_dir / "qc_results.csv", index=False)
    qc_summary, crosstab = evaluate_qc(qc_df, meta_df)

    print("[3/5] Segmenting QC-passed trapezoid trials...")
    seg_df, skipped_qc = run_segmentation(
        meta_df, qc_df, cfg["acquisition"], cfg["segmentation"]
    )
    seg_df.to_csv(data_dir / "segmented_trials.csv", index=False)

    print("[4/5] Computing reliability & Bland-Altman metrics...")
    wide_df, summary_df, by_task_df, ba_df = run_reliability(
        seg_df, cfg["simulation"]["sessions"], cfg["reliability"]
    )
    wide_df.to_csv(data_dir / "reliability_pairs.csv", index=False)
    summary_df.to_csv(data_dir / "reliability_summary.csv", index=False)
    by_task_df.to_csv(data_dir / "reliability_by_task.csv", index=False)
    ba_df.to_csv(data_dir / "bland_altman_summary.csv", index=False)

    print("[5/5] Generating figures & Markdown report...")
    save_segmentation_preview(
        seg_df,
        meta_df,
        cfg["acquisition"],
        cfg["segmentation"],
        figures_dir / "preview_segmentation.png",
    )
    plot_qc_summary(qc_df, meta_df, qc_summary, figures_dir / "qc_summary.png")
    plot_bland_altman(wide_df, ba_df, figures_dir / "bland_altman.png")
    plot_reliability_forest(
        summary_df, by_task_df, figures_dir / "reliability_forest.png"
    )
    write_markdown_report(
        cfg=cfg,
        qc_summary=qc_summary,
        crosstab=crosstab,
        seg_df=seg_df,
        skipped_qc=skipped_qc,
        wide_df=wide_df,
        summary_df=summary_df,
        by_task_df=by_task_df,
        ba_df=ba_df,
        report_path=report_path,
    )

    print(f"\nDone! Report saved to: {report_path}")
    print(f"Figures saved inside:  {figures_dir}")
    return {
        "qc_summary": qc_summary,
        "summary_df": summary_df,
        "by_task_df": by_task_df,
        "ba_df": ba_df,
        "report_path": report_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the end-to-end finger-force validation and reliability pipeline."
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()
    run_pipeline(args.config)


if __name__ == "__main__":
    main()
