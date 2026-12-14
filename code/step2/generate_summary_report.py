#!/usr/bin/env python3
"""Generate ID/OOD summary CSV and Markdown reports for Baseline vs Ours."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SPLITS = ["ID", "OOD"]
METRIC_KEYS = {
    "Mean_PSNR": "new_recon_psnr",
    "Mean_SSIM": "new_recon_ssim",
}


def load_summary(summary_path: Path) -> dict[str, Any]:
    if not summary_path.exists():
        raise FileNotFoundError(f"Evaluation summary not found: {summary_path}")
    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = data.get("records")
    if not isinstance(records, list):
        raise KeyError(f"{summary_path} does not contain a valid 'records' list")
    return data


def finite_mean(values: list[float]) -> float:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return float("nan")
    return float(np.mean(finite))


def split_metric(summary: dict[str, Any], split: str, metric_key: str) -> float:
    values = []
    for record in summary["records"]:
        if record.get("split") != split:
            continue
        if not record.get("has_ground_truth", False):
            continue
        value = record.get(metric_key)
        if value is not None:
            values.append(float(value))
    return finite_mean(values)


def delta_percent(value: float, baseline: float) -> float:
    if not math.isfinite(value) or not math.isfinite(baseline) or abs(baseline) < 1e-12:
        return float("nan")
    return 100.0 * (value - baseline) / abs(baseline)


def fmt_float(value: float, digits: int = 4) -> str:
    if not math.isfinite(value):
        return "N/A"
    return f"{value:.{digits}f}"


def fmt_delta(value: float) -> str:
    if not math.isfinite(value):
        return "N/A"
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.2f}%"


def build_rows(
    baseline_summary: dict[str, Any],
    ours_summary: dict[str, Any],
    splits: list[str],
) -> list[dict[str, Any]]:
    rows = []
    model_summaries = {
        "Baseline": baseline_summary,
        "Ours": ours_summary,
    }

    baseline_by_split = {
        split: {
            output_key: split_metric(baseline_summary, split, metric_key)
            for output_key, metric_key in METRIC_KEYS.items()
        }
        for split in splits
    }

    for model_name, summary in model_summaries.items():
        for split in splits:
            mean_psnr = split_metric(summary, split, METRIC_KEYS["Mean_PSNR"])
            mean_ssim = split_metric(summary, split, METRIC_KEYS["Mean_SSIM"])
            baseline_psnr = baseline_by_split[split]["Mean_PSNR"]
            baseline_ssim = baseline_by_split[split]["Mean_SSIM"]
            rows.append(
                {
                    "Model": model_name,
                    "Split": split,
                    "Mean_PSNR": mean_psnr,
                    "Mean_SSIM": mean_ssim,
                    "Delta_PSNR": delta_percent(mean_psnr, baseline_psnr),
                    "Delta_SSIM": delta_percent(mean_ssim, baseline_ssim),
                    "Delta": "0.00%" if model_name == "Baseline" else (
                        f"PSNR {fmt_delta(delta_percent(mean_psnr, baseline_psnr))}; "
                        f"SSIM {fmt_delta(delta_percent(mean_ssim, baseline_ssim))}"
                    ),
                }
            )
    return rows


def write_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Model", "Split", "Mean_PSNR", "Mean_SSIM", "Delta"]
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "Model": row["Model"],
                    "Split": row["Split"],
                    "Mean_PSNR": fmt_float(row["Mean_PSNR"], 4),
                    "Mean_SSIM": fmt_float(row["Mean_SSIM"], 4),
                    "Delta": row["Delta"],
                }
            )


def summarize_conclusion(rows: list[dict[str, Any]]) -> str:
    ours_rows = [row for row in rows if row["Model"] == "Ours"]
    if not ours_rows:
        return "No Ours rows were found; automated conclusion is unavailable."

    statements = []
    for row in ours_rows:
        split = row["Split"]
        psnr_delta = row["Delta_PSNR"]
        ssim_delta = row["Delta_SSIM"]
        if math.isfinite(psnr_delta) and math.isfinite(ssim_delta):
            direction = "improves" if psnr_delta >= 0 and ssim_delta >= 0 else "changes"
            statements.append(
                f"On {split}, Ours {direction} reconstruction quality relative to Baseline "
                f"with PSNR delta {fmt_delta(psnr_delta)} and SSIM delta {fmt_delta(ssim_delta)}."
            )
        else:
            statements.append(f"On {split}, delta metrics are unavailable because at least one mean metric is missing.")

    ood_row = next((row for row in ours_rows if row["Split"] == "OOD"), None)
    if ood_row is not None and math.isfinite(ood_row["Delta_PSNR"]):
        if ood_row["Delta_PSNR"] >= 0:
            statements.append(
                "The non-negative OOD PSNR delta supports the claim that the physics-informed objective improves or preserves cross-distribution robustness."
            )
        else:
            statements.append(
                "The negative OOD PSNR delta suggests that the current physics weight should be revisited before claiming improved OOD robustness."
            )

    return " ".join(statements)


def write_markdown(rows: list[dict[str, Any]], output_md: Path) -> None:
    output_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Baseline vs Ours Summary Report",
        "",
        "## ID/OOD quantitative summary",
        "",
        "| Model | Split | Mean PSNR (dB) | Mean SSIM | Delta vs Baseline |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['Model']} | {row['Split']} | "
            f"{fmt_float(row['Mean_PSNR'], 4)} | "
            f"{fmt_float(row['Mean_SSIM'], 4)} | "
            f"{row['Delta']} |"
        )

    lines.extend([
        "",
        "## Automated conclusion",
        "",
        summarize_conclusion(rows),
        "",
        "## Notes",
        "",
        "- Metrics are computed from `new_recon_psnr` and `new_recon_ssim` in `evaluation_summary.json`.",
        "- Only records with available ground truth are included in the mean metrics.",
        "- Real-case samples without ground truth are excluded from this quantitative summary and should be discussed qualitatively.",
        "",
    ])
    output_md.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Baseline vs Ours ID/OOD summary report")
    parser.add_argument("--baseline-dir", default="experiments/results/eval_baseline")
    parser.add_argument("--ours-dir", default="experiments/results/eval_ours")
    parser.add_argument("--baseline-json", default=None)
    parser.add_argument("--ours-json", default=None)
    parser.add_argument("--output-csv", default="experiments/results/summary_table.csv")
    parser.add_argument("--output-md", default="experiments/results/summary_report.md")
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_json = Path(args.baseline_json) if args.baseline_json else Path(args.baseline_dir) / "evaluation_summary.json"
    ours_json = Path(args.ours_json) if args.ours_json else Path(args.ours_dir) / "evaluation_summary.json"

    baseline_summary = load_summary(baseline_json)
    ours_summary = load_summary(ours_json)
    rows = build_rows(baseline_summary, ours_summary, args.splits)

    output_csv = Path(args.output_csv)
    output_md = Path(args.output_md)
    write_csv(rows, output_csv)
    write_markdown(rows, output_md)
    print(f"Summary CSV written to {output_csv}")
    print(f"Summary report written to {output_md}")


if __name__ == "__main__":
    main()
