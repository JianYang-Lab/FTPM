#!/usr/bin/env python3
"""Audit and conservatively clean aligned survival and token-expression files.

The clinical file is assumed to contain one non-empty row per expression-matrix
column.  Cleaning therefore always applies the same row mask to the clinical
file and the same column mask to the expression matrix.

By default, only objectively invalid survival records are removed.  Excluding
short follow-up among censored patients is optional and is intended for a
prespecified sensitivity analysis, not for optimizing a survival result.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np


FORMATS = {
    "brca2048": {"sample": 0, "event": 3, "time": 4},
    "standard": {"sample": 2, "event": 1, "time": 3},
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit and clean an aligned clinical/expression pair without "
            "outcome-driven sample selection."
        )
    )
    parser.add_argument("--clinic-file", required=True)
    parser.add_argument("--expr-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--clinical-format", choices=sorted(FORMATS), default="brca2048"
    )
    parser.add_argument(
        "--min-censored-followup-days",
        type=float,
        default=0.0,
        help=(
            "Optional sensitivity-analysis filter. Remove only censored "
            "records with follow-up shorter than this value. Default 0 keeps "
            "all valid positive follow-up times."
        ),
    )
    parser.add_argument(
        "--duplicate-policy",
        choices=("error", "first"),
        default="error",
        help="How to handle duplicate patient IDs after validity filtering.",
    )
    parser.add_argument(
        "--patient-id-prefix-length",
        type=int,
        default=12,
        help=(
            "Characters used to identify a patient (12 for TCGA barcodes). "
            "Use 0 to treat the complete sample ID as the patient ID."
        ),
    )
    return parser


def finite_float(value: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError("non-finite number")
    return result


def quantiles(values: np.ndarray) -> dict[str, float]:
    if not len(values):
        return {}
    probabilities = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
    return {
        f"q{int(probability * 100):02d}": float(np.quantile(values, probability))
        for probability in probabilities
    }


def survival_summary(events: np.ndarray, times: np.ndarray) -> dict[str, object]:
    result: dict[str, object] = {
        "n": int(len(events)),
        "events": int(events.sum()),
        "censored": int((events == 0).sum()),
        "event_fraction": float(events.mean()) if len(events) else None,
        "time_days_quantiles_all": quantiles(times),
        "time_days_quantiles_event": quantiles(times[events == 1]),
        "time_days_quantiles_censored": quantiles(times[events == 0]),
    }
    short_followup = {}
    for cutoff in (7, 30, 90, 180, 365):
        short_followup[str(cutoff)] = {
            "all": int((times < cutoff).sum()),
            "events": int(((events == 1) & (times < cutoff)).sum()),
            "censored": int(((events == 0) & (times < cutoff)).sum()),
        }
    result["short_followup_days"] = short_followup

    horizon_support = {}
    for years in (1, 3, 5, 10, 15):
        horizon = years * 365.25
        horizon_support[str(years)] = {
            "cases_event_by_horizon": int(((events == 1) & (times <= horizon)).sum()),
            "controls_beyond_horizon": int((times > horizon).sum()),
            "censored_before_horizon": int(
                ((events == 0) & (times <= horizon)).sum()
            ),
            "at_risk_at_horizon": int((times >= horizon).sum()),
        }
    result["horizon_support_years"] = horizon_support
    return result


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.min_censored_followup_days < 0:
        raise ValueError("--min-censored-followup-days must be nonnegative")
    if args.patient_id_prefix_length < 0:
        raise ValueError("--patient-id-prefix-length must be nonnegative")

    clinic_path = Path(args.clinic_file).resolve()
    expr_path = Path(args.expr_file).resolve()
    output_dir = Path(args.out_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    clinical_lines = [
        line.rstrip("\r\n")
        for line in clinic_path.read_text().splitlines()
        if line.strip()
    ]
    expression = np.loadtxt(expr_path)
    if expression.ndim == 1:
        expression = expression.reshape(-1, 1)
    if expression.shape[1] != len(clinical_lines):
        raise ValueError(
            "expression columns and non-empty clinical rows are not aligned: "
            f"{expression.shape[1]} != {len(clinical_lines)}"
        )

    columns = FORMATS[args.clinical_format]
    required_column = max(columns.values())
    included: list[dict[str, object]] = []
    excluded: list[dict[str, object]] = []
    seen_patient_ids: set[str] = set()

    for zero_based_index, line in enumerate(clinical_lines):
        row_number = zero_based_index + 1
        parts = line.split("\t")
        reason = ""
        sample_id = parts[columns["sample"]].strip() if len(parts) > columns["sample"] else ""
        patient_id = (
            sample_id[: args.patient_id_prefix_length]
            if args.patient_id_prefix_length
            else sample_id
        )
        event: int | None = None
        time: float | None = None

        if len(parts) <= required_column:
            reason = "too_few_columns"
        elif sample_id in {"", "NA"}:
            reason = "missing_sample_id"
        elif parts[columns["event"]].strip() in {"", "NA"}:
            reason = "missing_event"
        elif parts[columns["time"]].strip() in {"", "NA"}:
            reason = "missing_time"
        else:
            try:
                event_value = finite_float(parts[columns["event"]].strip())
                time = finite_float(parts[columns["time"]].strip())
                if event_value not in {0.0, 1.0}:
                    reason = "event_not_binary"
                else:
                    event = int(event_value)
            except ValueError:
                reason = "nonnumeric_or_nonfinite_event_time"

        if not reason and time is not None and time <= 0:
            reason = "nonpositive_time"
        if (
            not reason
            and event == 0
            and time is not None
            and time < args.min_censored_followup_days
        ):
            reason = "short_censored_followup_sensitivity_filter"
        if not reason and patient_id in seen_patient_ids:
            if args.duplicate_policy == "error":
                raise ValueError(
                    f"duplicate patient ID {patient_id!r} at clinical row {row_number}; "
                    "inspect duplicates or rerun with --duplicate-policy first"
                )
            reason = "duplicate_patient_id_after_first"

        record = {
            "source_row": row_number,
            "expression_column": zero_based_index + 1,
            "sample_id": sample_id,
            "patient_id": patient_id,
            "event": event,
            "time_days": time,
            "reason": reason,
        }
        if reason:
            excluded.append(record)
        else:
            seen_patient_ids.add(patient_id)
            record["line"] = line
            record["zero_based_index"] = zero_based_index
            included.append(record)

    if len(included) < 10:
        raise ValueError(f"only {len(included)} records remain after cleaning")

    keep_indices = np.asarray(
        [int(record["zero_based_index"]) for record in included], dtype=int
    )
    cleaned_expression = expression[:, keep_indices]
    cleaned_clinical_path = output_dir / "clinical_cleaned.txt"
    cleaned_expr_path = output_dir / "expression_cleaned.txt"
    cleaned_sample_ids_path = output_dir / "expression_sample_ids.txt"
    cleaned_clinical_path.write_text(
        "\n".join(str(record["line"]) for record in included) + "\n"
    )
    np.savetxt(cleaned_expr_path, cleaned_expression.astype(np.int64), fmt="%d")
    cleaned_sample_ids_path.write_text(
        "\n".join(str(record["sample_id"]) for record in included) + "\n"
    )

    with (output_dir / "included_rows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "source_row",
                "expression_column",
                "sample_id",
                "patient_id",
                "event",
                "time_days",
            ),
        )
        writer.writeheader()
        for record in included:
            writer.writerow({key: record[key] for key in writer.fieldnames})

    with (output_dir / "excluded_rows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "source_row",
                "expression_column",
                "sample_id",
                "patient_id",
                "event",
                "time_days",
                "reason",
            ),
        )
        writer.writeheader()
        for record in excluded:
            writer.writerow({key: record[key] for key in writer.fieldnames})

    events = np.asarray([int(record["event"]) for record in included], dtype=int)
    times = np.asarray([float(record["time_days"]) for record in included])
    report = {
        "clinical_file": str(clinic_path),
        "expression_file": str(expr_path),
        "clinical_format": args.clinical_format,
        "expression_shape_before": list(expression.shape),
        "expression_shape_after": list(cleaned_expression.shape),
        "n_clinical_rows_before": len(clinical_lines),
        "n_included": len(included),
        "n_excluded": len(excluded),
        "exclusion_reasons": dict(Counter(record["reason"] for record in excluded)),
        "min_censored_followup_days": args.min_censored_followup_days,
        "patient_id_prefix_length": args.patient_id_prefix_length,
        "filter_interpretation": (
            "primary conservative validity cleaning"
            if args.min_censored_followup_days == 0
            else "short-censored-follow-up sensitivity analysis"
        ),
        "survival": survival_summary(events, times),
        "outputs": {
            "clinical": str(cleaned_clinical_path),
            "expression": str(cleaned_expr_path),
            "expression_sample_ids": str(cleaned_sample_ids_path),
        },
    }
    (output_dir / "clinical_qc.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
