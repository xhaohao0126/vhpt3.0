#!/usr/bin/env python3
"""Generate a dataset quality-control report for the fixed Phase 1 Step2 dataset."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io


@dataclass
class ArrayStats:
    minimum: float
    maximum: float
    mean: float
    has_nan: bool


@dataclass
class SplitStats:
    sample_count: int
    sino_blur: ArrayStats
    sino_clean: ArrayStats
    missing_required_keys: list[str]
    malformed_cases: list[str]


REQUIRED_KEYS = ("mu", "sino_clean", "sino_blur")
DEFAULT_SPLITS = ("train", "val", "test_ID", "test_OOD", "smoke_5")


def find_case_files(split_dir: Path) -> list[Path]:
    nested = sorted(split_dir.glob("case_*/case_*.mat"))
    if nested:
        return nested
    return sorted(path for path in split_dir.glob("*.mat") if path.is_file())


def summarize_values(values: list[np.ndarray]) -> ArrayStats:
    if not values:
        return ArrayStats(float("nan"), float("nan"), float("nan"), False)

    mins = []
    maxs = []
    sums = 0.0
    counts = 0
    has_nan = False
    for array in values:
        arr = np.asarray(array, dtype=np.float64)
        has_nan = has_nan or bool(np.isnan(arr).any())
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            continue
        mins.append(float(np.min(finite)))
        maxs.append(float(np.max(finite)))
        sums += float(np.sum(finite))
        counts += int(finite.size)

    if counts == 0:
        return ArrayStats(float("nan"), float("nan"), float("nan"), has_nan)
    return ArrayStats(min(mins), max(maxs), sums / counts, has_nan)


def analyze_split(split_dir: Path) -> SplitStats:
    case_files = find_case_files(split_dir)
    sino_blur_values = []
    sino_clean_values = []
    missing_required_keys = []
    malformed_cases = []

    for case_path in case_files:
        try:
            mat = scipy.io.loadmat(case_path)
        except Exception as exc:  # noqa: BLE001
            malformed_cases.append(f"{case_path}: load failed ({exc})")
            continue

        missing = [key for key in REQUIRED_KEYS if key not in mat]
        if missing:
            missing_required_keys.append(f"{case_path}: missing {missing}")
            continue

        sino_blur_values.append(np.asarray(mat["sino_blur"], dtype=np.float32))
        sino_clean_values.append(np.asarray(mat["sino_clean"], dtype=np.float32))

    return SplitStats(
        sample_count=len(case_files),
        sino_blur=summarize_values(sino_blur_values),
        sino_clean=summarize_values(sino_clean_values),
        missing_required_keys=missing_required_keys,
        malformed_cases=malformed_cases,
    )


def stats_to_dict(stats: ArrayStats) -> dict[str, Any]:
    return {
        "min": stats.minimum,
        "max": stats.maximum,
        "mean": stats.mean,
        "has_nan": stats.has_nan,
    }


def split_to_dict(stats: SplitStats) -> dict[str, Any]:
    return {
        "sample_count": stats.sample_count,
        "sino_blur": stats_to_dict(stats.sino_blur),
        "sino_clean": stats_to_dict(stats.sino_clean),
        "missing_required_keys": stats.missing_required_keys,
        "malformed_cases": stats.malformed_cases,
    }


def fmt_float(value: float) -> str:
    if not np.isfinite(value):
        return "N/A"
    return f"{value:.6f}"


def render_markdown(data_root: Path, split_stats: dict[str, SplitStats]) -> str:
    lines = [
        "# Dataset QC Report",
        "",
        f"Dataset root: `{data_root}`",
        "",
        "## Split summary",
        "",
        "| Split | Samples | sino_blur min | sino_blur max | sino_blur mean | sino_blur NaN | sino_clean min | sino_clean max | sino_clean mean | sino_clean NaN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for split, stats in split_stats.items():
        lines.append(
            "| "
            f"{split} | {stats.sample_count} | "
            f"{fmt_float(stats.sino_blur.minimum)} | "
            f"{fmt_float(stats.sino_blur.maximum)} | "
            f"{fmt_float(stats.sino_blur.mean)} | "
            f"{stats.sino_blur.has_nan} | "
            f"{fmt_float(stats.sino_clean.minimum)} | "
            f"{fmt_float(stats.sino_clean.maximum)} | "
            f"{fmt_float(stats.sino_clean.mean)} | "
            f"{stats.sino_clean.has_nan} |"
        )

    lines.extend(["", "## Integrity checks", ""])
    issue_count = 0
    for split, stats in split_stats.items():
        if stats.missing_required_keys or stats.malformed_cases:
            issue_count += len(stats.missing_required_keys) + len(stats.malformed_cases)
            lines.append(f"### {split}")
            for item in stats.missing_required_keys:
                lines.append(f"- Missing key: `{item}`")
            for item in stats.malformed_cases:
                lines.append(f"- Malformed case: `{item}`")
            lines.append("")

    if issue_count == 0:
        lines.append("No missing required keys or malformed `.mat` files were found.")

    lines.extend(["", "## Machine-readable summary", "", "```json"])
    lines.append(json.dumps({k: split_to_dict(v) for k, v in split_stats.items()}, indent=2, ensure_ascii=False))
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate QC report for Phase 1 Step2 dataset")
    parser.add_argument("--data-root", default="output/phase1_dataset")
    parser.add_argument("--output-md", default="experiments/qc/dataset_qc_report.md")
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    output_md = Path(args.output_md)
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    split_stats = {}
    for split in args.splits:
        split_dir = data_root / split
        if not split_dir.exists():
            continue
        split_stats[split] = analyze_split(split_dir)

    if not split_stats:
        raise FileNotFoundError(f"No requested split folders found under {data_root}: {args.splits}")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_markdown(data_root, split_stats), encoding="utf-8")
    print(f"QC report written to {output_md}")


if __name__ == "__main__":
    main()
