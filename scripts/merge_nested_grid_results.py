#!/usr/bin/env python3
"""Merge compatible nested-CV hyperparameter-grid runs without retraining.

For each outer fold, the script selects the candidate with the highest inner-CV
score across all supplied runs. It then reuses that run's already-held-out
outer-test predictions and metrics. This is equivalent to a single expanded
grid only when run signatures, patient outcomes, fold assignments, and
candidate seeds are identical; these conditions are checked before output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


IGNORED_SIGNATURE_FIELDS = {"freeze_layers_grid"}
IDENTITY_COLUMNS = ["sample_id", "outer_fold", "event", "time_days"]


def read_signature(root: Path) -> dict:
    path = root / "run_config.json"
    payload = json.loads(path.read_text())
    signature = payload.get("signature")
    if not isinstance(signature, dict) or not signature:
        raise ValueError(f"missing run signature in {path}")
    return signature


def comparable_signature(signature: dict) -> dict:
    return {key: value for key, value in signature.items() if key not in IGNORED_SIGNATURE_FIELDS}


def validate_sources(roots: list[Path]) -> tuple[dict, pd.DataFrame]:
    if len(roots) < 2:
        raise ValueError("at least two source result directories are required")
    reference_signature = read_signature(roots[0])
    reference_comparable = comparable_signature(reference_signature)
    reference_identity: pd.DataFrame | None = None
    observed_layers: set[int] = set()
    for root in roots:
        signature = read_signature(root)
        differences = sorted(
            key
            for key in reference_comparable.keys() | comparable_signature(signature).keys()
            if reference_comparable.get(key) != comparable_signature(signature).get(key)
        )
        if differences:
            raise ValueError(f"{root} differs beyond the layer grid: {', '.join(differences)}")
        layers = {int(value) for value in signature.get("freeze_layers_grid", [])}
        overlap = observed_layers & layers
        if overlap:
            raise ValueError(f"layer candidates occur in multiple runs: {sorted(overlap)}")
        observed_layers.update(layers)
        identity = pd.read_csv(root / "nested_oof_predictions.csv", usecols=IDENTITY_COLUMNS)
        if identity.sample_id.astype(str).duplicated().any() or identity.isna().any().any():
            raise ValueError(f"invalid OOF patient mapping under {root}")
        identity = identity.sort_values("sample_id").reset_index(drop=True)
        if reference_identity is None:
            reference_identity = identity
        elif not reference_identity.equals(identity):
            raise ValueError(f"patient outcomes or outer-fold assignments differ under {root}")
    assert reference_identity is not None
    merged_signature = dict(reference_signature)
    merged_signature["freeze_layers_grid"] = sorted(observed_layers)
    merged_signature["merge_source_result_dirs"] = [str(root) for root in roots]
    return merged_signature, reference_identity


def read_all_tuning(roots: list[Path]) -> pd.DataFrame:
    tables = []
    for source_index, root in enumerate(roots):
        paths = sorted(root.glob("outer_fold_*/tuning_results.csv"))
        if not paths:
            raise FileNotFoundError(f"no outer-fold tuning tables under {root}")
        for path in paths:
            table = pd.read_csv(path)
            if "outer_fold" not in table:
                table["outer_fold"] = int(path.parent.name.rsplit("_", 1)[1])
            table["source_index"] = source_index
            table["source_result_dir"] = str(root)
            tables.append(table)
    tuning = pd.concat(tables, ignore_index=True)
    required = {"outer_fold", "candidate", "batch_size", "freeze_layers", "mean_inner_auc"}
    missing = required - set(tuning.columns)
    if missing:
        raise ValueError(f"tuning tables are missing: {sorted(missing)}")
    keys = ["outer_fold", "batch_size", "freeze_layers"]
    if tuning.duplicated(keys).any():
        raise ValueError("duplicate outer-fold/batch/layer candidates across sources")
    if not np.isfinite(pd.to_numeric(tuning.mean_inner_auc, errors="coerce")).all():
        raise ValueError("non-finite inner-CV tuning scores")
    return tuning


def select_candidates(tuning: pd.DataFrame) -> pd.DataFrame:
    selected = tuning.sort_values(
        ["outer_fold", "mean_inner_auc", "freeze_layers", "batch_size"],
        ascending=[True, False, True, True],
    ).drop_duplicates("outer_fold")
    return selected.sort_values("outer_fold").reset_index(drop=True)


def source_selected_pair(root: Path, fold: int) -> tuple[int, int]:
    table = pd.read_csv(root / "selected_hyperparameters.csv")
    row = table[table.outer_fold.astype(int) == fold]
    if len(row) != 1:
        raise ValueError(f"{root} must contain one selected row for outer fold {fold}")
    return int(row.iloc[0].batch_size), int(row.iloc[0].freeze_layers)


def copy_candidate_metrics(tuning: pd.DataFrame, output_root: Path) -> None:
    """Copy only small metric files needed by the tuning plots."""
    for _, row in tuning.iterrows():
        fold = int(row.outer_fold)
        candidate = str(row.candidate)
        source = Path(str(row.source_result_dir)) / f"outer_fold_{fold}" / "candidates" / candidate
        target = output_root / f"outer_fold_{fold}" / "candidates" / candidate
        target.mkdir(parents=True, exist_ok=True)
        for name in ("inner_fold_metrics.csv",):
            source_file = source / name
            if not source_file.exists():
                raise FileNotFoundError(source_file)
            shutil.copy2(source_file, target / name)


def performance_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    columns = [column for column in metrics if column == "c_index" or column.startswith("AUC_")]
    for column in columns:
        values = pd.to_numeric(metrics[column], errors="coerce").dropna().to_numpy(dtype=float)
        rows.append({
            "metric": column,
            "n_outer_folds": len(values),
            "mean": float(values.mean()) if len(values) else np.nan,
            "sd": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
            "se": float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-result-dir", action="append", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    roots = [Path(value).resolve() for value in args.source_result_dir]
    output_root = Path(args.out).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    print("Validating source runs...", flush=True)
    merged_signature, identity = validate_sources(roots)
    print("Reading and selecting the expanded tuning grid...", flush=True)
    tuning = read_all_tuning(roots)
    selected = select_candidates(tuning)
    expected_folds = sorted(identity.outer_fold.astype(int).unique())
    if selected.outer_fold.astype(int).tolist() != expected_folds:
        raise ValueError("expanded-grid selection does not cover every outer fold")

    prediction_parts, metric_parts, selected_rows = [], [], []
    for _, choice in selected.iterrows():
        fold = int(choice.outer_fold)
        batch = int(choice.batch_size)
        layer = int(choice.freeze_layers)
        source_root = Path(str(choice.source_result_dir))
        if source_selected_pair(source_root, fold) != (batch, layer):
            raise RuntimeError(
                f"expanded winner bs{batch}_freeze{layer} in fold {fold} was not the "
                "outer model trained by its source run"
            )
        source_predictions = pd.read_csv(source_root / "nested_oof_predictions.csv")
        fold_predictions = source_predictions[source_predictions.outer_fold.astype(int) == fold].copy()
        if fold_predictions.empty:
            raise ValueError(f"no outer-test predictions for fold {fold} under {source_root}")
        if set(fold_predictions.batch_size.astype(int)) != {batch} or set(
            fold_predictions.freeze_layers.astype(int)
        ) != {layer}:
            raise ValueError(f"prediction metadata mismatch for fold {fold}")
        prediction_parts.append(fold_predictions)

        source_metrics = pd.read_csv(source_root / "outer_fold_metrics.csv")
        fold_metrics = source_metrics[source_metrics.outer_fold.astype(int) == fold].copy()
        if len(fold_metrics) != 1:
            raise ValueError(f"outer metrics missing or duplicated for fold {fold}")
        if int(fold_metrics.iloc[0].batch_size) != batch or int(
            fold_metrics.iloc[0].freeze_layers
        ) != layer:
            raise ValueError(f"outer metric metadata mismatch for fold {fold}")
        metric_parts.append(fold_metrics)
        selected_rows.append({
            "outer_fold": fold,
            "batch_size": batch,
            "freeze_layers": layer,
            "mean_inner_auc": float(choice.mean_inner_auc),
            "source_result_dir": str(source_root),
        })

        outer_dir = output_root / f"outer_fold_{fold}"
        outer_dir.mkdir(parents=True, exist_ok=True)
        fold_tuning = tuning[tuning.outer_fold.astype(int) == fold].drop(
            columns=["source_index", "source_result_dir"]
        )
        fold_tuning.to_csv(outer_dir / "tuning_results.csv", index=False)
        # Carry both stages from the same winning source. A diagnostics-only
        # archive may lack inner predictions and remains usable for plotting.
        inner_path = source_root / outer_dir.name / "selected_inner_oof_predictions.csv"
        if inner_path.is_file():
            inner = pd.read_csv(inner_path)
            expected_train = set(identity.loc[identity.outer_fold != fold, "sample_id"])
            if (len(inner) != len(expected_train) or set(inner.sample_id) != expected_train
                    or not inner.outer_fold.eq(fold).all()
                    or not inner.batch_size.eq(batch).all()
                    or not inner.freeze_layers.eq(layer).all()
                    or inner.inner_fold.isna().any()):
                raise ValueError(f"incorrect training predictions for merged fold {fold}")
            shutil.copy2(inner_path, outer_dir / inner_path.name)
        fold_predictions.to_csv(outer_dir / "outer_test_predictions.csv", index=False)

    predictions = pd.concat(prediction_parts, ignore_index=True).sort_values("row_index")
    if len(predictions) != len(identity) or predictions.sample_id.astype(str).duplicated().any():
        raise RuntimeError("merged OOF predictions do not cover each patient exactly once")
    check_identity = predictions[IDENTITY_COLUMNS].sort_values("sample_id").reset_index(drop=True)
    if not check_identity.equals(identity):
        raise RuntimeError("merged OOF patient mapping changed")
    metrics = pd.concat(metric_parts, ignore_index=True).sort_values("outer_fold")
    selected_table = pd.DataFrame(selected_rows).sort_values("outer_fold")

    predictions.to_csv(output_root / "nested_oof_predictions.csv", index=False)
    metrics.to_csv(output_root / "outer_fold_metrics.csv", index=False)
    selected_table.to_csv(output_root / "selected_hyperparameters.csv", index=False)
    performance_summary(metrics).to_csv(output_root / "nested_performance_summary.csv", index=False)
    np.savetxt(output_root / "OOF_risk.txt", predictions.risk_scaled.to_numpy(), fmt="%.8f")
    np.savetxt(output_root / "OOF_sample_ids.txt", predictions.sample_id.astype(str), fmt="%s")
    np.savetxt(output_root / "OOF_fold_ids.txt", predictions.outer_fold.astype(int), fmt="%d")
    np.savetxt(output_root / "OOF_risk_group.txt", predictions.risk_group.astype(str), fmt="%s")

    for name in ("survival_horizon_support.csv", "clinical_qc.json"):
        source_file = roots[0] / name
        if source_file.exists():
            shutil.copy2(source_file, output_root / name)
    print("Copying inner-fold metric tables for tuning plots...", flush=True)
    copy_candidate_metrics(tuning, output_root)

    signature_payload = {"signature": merged_signature}
    signature_payload["signature_sha256"] = hashlib.sha256(
        json.dumps(merged_signature, sort_keys=True).encode("utf-8")
    ).hexdigest()
    (output_root / "run_config.json").write_text(
        json.dumps(signature_payload, indent=2, sort_keys=True) + "\n"
    )
    manifest = {
        "analysis": "merged compatible nested-CV hyperparameter grids",
        "source_result_dirs": [str(root) for root in roots],
        "selection_rule": "highest mean_inner_auc per outer fold; ties: fewer frozen layers, then smaller batch",
        "freeze_layers_grid": merged_signature["freeze_layers_grid"],
        "batch_sizes": merged_signature.get("batch_sizes"),
        "selected_outer_models": selected_rows,
        "outer_test_predictions_reused": True,
        "models_retrained_by_merge": False,
        "validity_condition": "source signatures, patients, outcomes, folds, and candidate seed policy match",
    }
    (output_root / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(selected_table.to_string(index=False))
    print("\nExpanded-grid performance:\n" + performance_summary(metrics).to_string(index=False))
    print(f"\nSaved merged result to {output_root}")


if __name__ == "__main__":
    main()
