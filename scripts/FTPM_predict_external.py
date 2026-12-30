#!/usr/bin/env python3
"""Apply the deployment-only FTPM model to an independent external cohort."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import Trainer, TrainingArguments


SCRIPT_DIR = Path(__file__).resolve().parent
VARIANTS = {
    "ftpm_v1_2048": ("FTPM_2048_brca.py", 2048),
    "ftpm_v2_4096": ("FTPM_4096_brca.py", 4096),
    "ftpm_cancer_4096": ("FTPM_cancer_4096_brca.py", 4096),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Predict an independent cohort and apply the unchanged TCGA-training "
            "median/IQR stored by FTPM_nested_cv.py."
        )
    )
    parser.add_argument("--deployment-model-dir", required=True)
    parser.add_argument("--expr-file", required=True)
    parser.add_argument(
        "--sample-id-file", required=True, help="One sample ID per line, in expression order."
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--pretrained-model-dir",
        help="Override the pretrained model directory recorded in deployment_manifest.json.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    return parser


def load_variant_module(variant: str):
    filename, _ = VARIANTS[variant]
    module_path = SCRIPT_DIR / filename
    spec = importlib.util.spec_from_file_location(f"ftpm_external_{variant}", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not import {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    model_dir = Path(args.deployment_model_dir).resolve()
    manifest_path = model_dir / "deployment_manifest.json"
    state_path = model_dir / "model_state.pt"
    if not manifest_path.exists() or not state_path.exists():
        raise FileNotFoundError(
            "deployment model directory must contain deployment_manifest.json and model_state.pt"
        )
    manifest = json.loads(manifest_path.read_text())
    variant = manifest["model_variant"]
    if variant not in VARIANTS:
        raise ValueError(f"unsupported model variant in manifest: {variant}")
    module = load_variant_module(variant)
    _, sequence_length = VARIANTS[variant]
    pretrained_model_dir = args.pretrained_model_dir or manifest["pretrained_model_dir"]

    expression = np.loadtxt(args.expr_file, ndmin=2).astype(int).T
    sample_ids = [
        line.strip()
        for line in Path(args.sample_id_file).read_text().splitlines()
        if line.strip()
    ]
    if expression.shape[0] != len(sample_ids):
        raise ValueError(
            f"expression/sample-ID mismatch: {expression.shape[0]} != {len(sample_ids)}"
        )
    if expression.shape[1] != sequence_length:
        raise ValueError(
            f"expected {sequence_length} tokens, found {expression.shape[1]}"
        )
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("external sample IDs are not unique")

    dataset = Dataset.from_dict(
        {
            "input_ids": expression.tolist(),
            "length": [sequence_length] * len(expression),
            "label": [0] * len(expression),
            "time": [1.0] * len(expression),
        }
    )
    model = module.GeneformerCox(
        pretrained_model_dir, int(manifest["freeze_layers"])
    )
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    # Earlier 4096 checkpoints also saved BERT's unused pooled-output layer.
    for key in ("bert.pooler.dense.weight", "bert.pooler.dense.bias"):
        state.pop(key, None)
    model.load_state_dict(state, strict=True)
    if torch.cuda.is_available():
        model = model.cuda()
    output_dir = Path(args.out).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_dir / "prediction_runtime"),
            per_device_eval_batch_size=args.batch_size,
            remove_unused_columns=False,
            report_to=[],
        ),
        data_collator=module.DataCollatorForCellClassification(),
    )
    raw_risk = np.asarray(trainer.predict(dataset).predictions).reshape(-1)
    oriented_risk = float(manifest["risk_sign"]) * raw_risk
    scaled_risk = (
        oriented_risk - float(manifest["training_median"])
    ) / float(manifest["training_iqr"])
    predictions = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "risk_raw": oriented_risk,
            "risk_scaled": scaled_risk,
            "risk_group": np.where(scaled_risk > 0, "High risk", "Low risk"),
            "cutpoint_source": "TCGA training cohort",
        }
    )
    predictions.to_csv(output_dir / "external_predictions.csv", index=False)
    (output_dir / "provenance.json").write_text(
        json.dumps(
            {
                "model_dir": str(model_dir),
                "model_variant": variant,
                "external_samples": len(predictions),
                "cutpoint_reestimated_in_external_cohort": False,
                "training_median": manifest["training_median"],
                "training_iqr": manifest["training_iqr"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
