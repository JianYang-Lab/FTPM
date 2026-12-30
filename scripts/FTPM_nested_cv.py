#!/usr/bin/env python3
"""Leakage-safe nested cross-validation for FTPM survival models.

This entry point separates hyperparameter selection (inner folds) from reported
performance (outer folds).  It also records, for every held-out patient, a risk
group defined by the median risk in the corresponding outer-training fold.

The selected candidate's inner-OOF predictions are retained inside each outer
fold.  Those predictions are the appropriate transcriptomic features for
training a second-stage multimodal Cox model without exposing the outer test
fold to either stage of model fitting.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import re
import shutil
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv
from torch.utils.data import Sampler
from transformers import Trainer, TrainingArguments


SCRIPT_DIR = Path(__file__).resolve().parent
TCGA_CANCERS = "BRCA KIRC LUSC LUAD OV GBM LAML PRAD THCA HNSC COAD LGG STAD LIHC SKCM BLCA CESC SARC ESCA PAAD"

VARIANTS = {
    "ftpm_v1_2048": {
        "module": "FTPM_2048_brca.py",
        "length": 2048,
        "default_clinical_format": "brca2048",
    },
    "ftpm_v2_4096": {
        "module": "FTPM_4096_brca.py",
        "length": 4096,
        "default_clinical_format": "standard",
    },
    "ftpm_cancer_4096": {
        "module": "FTPM_cancer_4096_brca.py",
        "length": 4096,
        "default_clinical_format": "standard",
    },
}


@dataclass(frozen=True)
class Candidate:
    batch_size: int
    freeze_layers: int

    @property
    def name(self) -> str:
        return f"bs{self.batch_size}_freeze{self.freeze_layers}"


class EventDistributedSampler(Sampler[int]):
    """Use every training sample once while spreading events across batches.

    This is not oversampling: the returned indices are a permutation of the
    training set.  It only reduces the number of Cox mini-batches that contain
    no observed event and therefore contribute a zero loss.
    """

    def __init__(self, events: Sequence[int], batch_size: int, seed: int) -> None:
        self.events = np.asarray(events, dtype=int)
        if self.events.ndim != 1 or not np.isin(self.events, [0, 1]).all():
            raise ValueError("events must be a one-dimensional 0/1 sequence")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.events)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        event_indices = np.flatnonzero(self.events == 1)
        censored_indices = np.flatnonzero(self.events == 0)
        rng.shuffle(event_indices)
        rng.shuffle(censored_indices)

        n = len(self.events)
        capacities = np.full(math.ceil(n / self.batch_size), self.batch_size, dtype=int)
        capacities[-1] = n - self.batch_size * (len(capacities) - 1)
        event_counts = np.zeros(len(capacities), dtype=int)
        batch_order = rng.permutation(len(capacities))
        remaining_events = len(event_indices)
        while remaining_events:
            allocated = False
            for batch_index in batch_order:
                if remaining_events == 0:
                    break
                if event_counts[batch_index] < capacities[batch_index]:
                    event_counts[batch_index] += 1
                    remaining_events -= 1
                    allocated = True
            if not allocated:
                raise RuntimeError("could not allocate all event samples to batches")

        ordered: list[int] = []
        event_cursor = 0
        censored_cursor = 0
        for capacity, n_events in zip(capacities, event_counts):
            n_censored = int(capacity - n_events)
            batch = np.concatenate(
                [
                    event_indices[event_cursor : event_cursor + n_events],
                    censored_indices[
                        censored_cursor : censored_cursor + n_censored
                    ],
                ]
            )
            rng.shuffle(batch)
            ordered.extend(int(index) for index in batch)
            event_cursor += int(n_events)
            censored_cursor += n_censored

        if len(ordered) != n or len(set(ordered)) != n:
            raise RuntimeError("event-distributed sampler did not return a permutation")
        return iter(ordered)


def breslow_batch_cox_loss(
    risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor
) -> torch.Tensor:
    """Negative Cox partial log-likelihood with Breslow handling of ties.

    Risk sets are formed within a mini-batch.  Event-distributed sampling makes
    those approximations less wasteful, but gradient accumulation does not turn
    separate mini-batches into one larger Cox risk set.
    """

    risk = risk.reshape(-1)
    time = time.reshape(-1).to(device=risk.device, dtype=risk.dtype)
    event = event.reshape(-1).to(device=risk.device)
    if not (len(risk) == len(time) == len(event)):
        raise ValueError("risk, time, and event must have equal lengths")
    if len(risk) == 0:
        raise ValueError("Cox loss received an empty batch")
    if not torch.isfinite(risk).all() or not torch.isfinite(time).all():
        raise ValueError("Cox loss received non-finite risk or time values")

    event_mask = event > 0
    n_events = int(event_mask.sum().item())
    if n_events == 0:
        return risk.sum() * 0.0

    log_likelihood = risk.new_zeros(())
    for event_time in torch.unique(time[event_mask]):
        deaths = event_mask & (time == event_time)
        death_count = deaths.sum().to(dtype=risk.dtype)
        risk_set = time >= event_time
        log_likelihood = log_likelihood + risk[deaths].sum()
        log_likelihood = log_likelihood - death_count * torch.logsumexp(
            risk[risk_set], dim=0
        )
    return -log_likelihood / float(n_events)


class NestedCoxTrainer(Trainer):
    """Trainer with auditable Cox loss and optional event-distributed batches."""

    def __init__(self, *args, event_distributed_batches: bool = True, **kwargs):
        self.event_distributed_batches = bool(event_distributed_batches)
        super().__init__(*args, **kwargs)

    def _get_train_sampler(self):
        if not self.event_distributed_batches or self.train_dataset is None:
            return super()._get_train_sampler()
        events = np.asarray(self.train_dataset["label"], dtype=int)
        return EventDistributedSampler(
            events,
            int(self.args.per_device_train_batch_size),
            int(self.args.data_seed if self.args.data_seed is not None else self.args.seed),
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels", None)
        if labels is None:
            labels = inputs.pop("label", None)
        times = inputs.pop("time")
        if labels is None:
            raise ValueError("training batch does not contain event labels")
        outputs = model(**inputs)
        if isinstance(outputs, dict):
            risk = outputs["logits"]
        elif hasattr(outputs, "logits"):
            risk = outputs.logits
        else:
            risk = outputs[0]
        loss = breslow_batch_cox_loss(risk, times, labels)
        return (loss, outputs) if return_outputs else loss


def comma_separated_ints(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return values


def comma_separated_nonnegative_ints(value: str) -> list[int]:
    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item < 0 for item in values):
        raise argparse.ArgumentTypeError(
            "expected comma-separated non-negative integers"
        )
    return values


def comma_separated_floats(value: str) -> list[float]:
    values = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected comma-separated positive numbers")
    return values


def build_parser(fixed_variant=None, pan_cancer=False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Nested CV for FTPM with inner-fold hyperparameter selection, "
            "outer-fold evaluation, and training-derived risk cut-points."
        )
    )
    if fixed_variant is None:
        parser.add_argument("--model-variant", choices=sorted(VARIANTS), required=True)
    else:
        parser.set_defaults(model_variant=fixed_variant)
    if pan_cancer:
        parser.add_argument("--data-root", "--data_root", required=True)
        parser.add_argument("--cancer-types", "--cancer_types",
                            default=",".join(TCGA_CANCERS.split()))
        parser.add_argument("--expr-sample-id-template",
                            help="Optional expression ID path with a {cancer} placeholder")
    else:
        parser.add_argument("--expr-file", "--expr_file", required=True)
        parser.add_argument("--clinic-file", "--clinic_file", required=True)
        parser.add_argument("--expr-sample-id-file",
                            help="One ID per expression column to verify sample order")
    parser.add_argument("--pretrained-model-dir", "--pretrained_model_dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--clinical-format",
        choices=("auto", "standard", "brca2048"),
        default="auto",
        help=(
            "standard: event=column 2, sample ID=column 3, time=column 4; "
            "brca2048: sample ID=column 1, event=column 4, time=column 5."
        ),
    )
    parser.add_argument(
        "--batch-sizes", "--geneformer_batch_size",
        type=comma_separated_ints,
        default=comma_separated_ints("16"),
        help="Comma-separated per-device batch sizes for inner CV.",
    )
    parser.add_argument(
        "--freeze-layers-grid", "--freeze_layers",
        type=comma_separated_nonnegative_ints,
        default=comma_separated_nonnegative_ints("0,1,2,3,4,5,6"),
    )
    parser.add_argument("--outer-splits", "--n_splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help=(
            "Prespecified epoch count. It is deliberately not selected on an "
            "outer test fold. Add epochs to the inner candidate grid before "
            "reporting if epoch count is also to be tuned."
        ),
    )
    parser.add_argument(
        "--tuning-horizons",
        type=comma_separated_floats,
        default=comma_separated_floats("3,5"),
        help=(
            "Years used in the support-based mean-AUC tuning objective. The "
            "BRCA default excludes 10/15 years because too few patients remain "
            "under observation at those horizons."
        ),
    )
    parser.add_argument(
        "--report-horizons",
        type=comma_separated_floats,
        default=comma_separated_floats("1,3,5,10,15"),
        help=(
            "Held-out AUC reporting horizons in years. Longer-horizon results "
            "are retained for manuscript continuity but must be interpreted "
            "with the accompanying case/control support table."
        ),
    )
    parser.add_argument("--learning-rate", "--max_lr", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", "--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", "--weight_decay", type=float, default=0.01)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=2,
        help=(
            "Optimizer accumulation only; it does not merge Cox risk sets across "
            "mini-batches. The default matches the original FTPM training script."
        ),
    )
    parser.add_argument(
        "--disable-event-distributed-batches",
        action="store_true",
        help=(
            "Disable deterministic distribution of observed events across training "
            "mini-batches. By default every sample is used once per epoch and events "
            "are spread as evenly as possible across batches."
        ),
    )
    parser.add_argument(
        "--expected-hidden-layers",
        type=int,
        help="Fail if the pretrained checkpoint does not have this many hidden layers.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed inner-candidate prediction files.",
    )
    parser.add_argument(
        "--skip-final-model",
        action="store_true",
        help="Do not fit the deployment-only full-cohort model after nested CV.",
    )
    if fixed_variant is not None:
        parser.set_defaults(
            batch_sizes=[2, 4, 8, 16],
            freeze_layers_grid=[0, 1, 2, 3, 4, 5, 6, 8, 10, 12],
            expected_hidden_layers=12,
            skip_final_model=True,
        )
    return parser


def run_variant(variant, argv=None, *, pan_cancer=False):
    """Use the V1 search protocol with a fixed network and separate cohort fits."""
    parser = build_parser(variant, pan_cancer)
    args = parser.parse_args(argv)
    if not pan_cancer:
        return run_nested(args)
    cancers = [item.strip().upper() for item in args.cancer_types.split(",")]
    if len(cancers) != len(set(cancers)) or not all(re.fullmatch("[A-Z0-9]+", c) for c in cancers):
        parser.error("provide distinct comma-separated cancer codes, e.g. BRCA,LUAD")
    if args.expr_sample_id_template and "{cancer}" not in args.expr_sample_id_template:
        parser.error("--expr-sample-id-template requires {cancer}")
    failed = []
    for cancer in cancers:
        cohort = argparse.Namespace(**vars(args))
        if cohort.clinical_format == "auto":
            cohort.clinical_format = "standard"
        root = Path(args.data_root) / f"TCGA-{cancer}"
        length = VARIANTS[variant]["length"]
        cohort.expr_file = str(root / f"{cancer}_expr_token_{length}_without_colnames.txt")
        cohort.clinic_file = str(root / f"{cancer}_sur_clinic_lnc_gene_without_colnames.txt")
        cohort.expr_sample_id_file = (
            args.expr_sample_id_template.format(cancer=cancer)
            if args.expr_sample_id_template else None
        )
        output = Path(args.out) / f"TCGA-{cancer}"
        cohort.out = str(output)
        cohort.resume = args.resume and (output / "run_config.json").is_file()
        print(f"Starting TCGA-{cancer} ({variant})", flush=True)
        try:
            run_nested(cohort)
        except Exception as exc:
            failed.append(cancer)
            print(f"TCGA-{cancer} failed: {type(exc).__name__}: {exc}", flush=True)
    if failed:
        raise RuntimeError("Failed cohorts: " + ", ".join(failed))


def load_variant_module(variant: str):
    module_path = SCRIPT_DIR / VARIANTS[variant]["module"]
    spec = importlib.util.spec_from_file_location(
        f"ftpm_variant_{variant}", module_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"could not import model implementation: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pretrained_config(pretrained_model_dir: str) -> dict[str, object]:
    config_path = Path(pretrained_model_dir).resolve() / "config.json"
    if not config_path.exists():
        return {"config_path": str(config_path), "config_found": False}
    config = json.loads(config_path.read_text())
    keys = (
        "architectures",
        "model_type",
        "num_hidden_layers",
        "hidden_size",
        "num_attention_heads",
        "max_position_embeddings",
        "vocab_size",
    )
    result = {key: config.get(key) for key in keys}
    result.update({"config_path": str(config_path), "config_found": True})
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path_value: str | Path) -> dict[str, object]:
    path = Path(path_value).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "sha256": sha256_file(path),
    }


def pretrained_inventory(pretrained_model_dir: str) -> list[dict[str, object]]:
    root = Path(pretrained_model_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    inventory = []
    for path in sorted(item for item in root.iterdir() if item.is_file()):
        stat = path.stat()
        inventory.append(
            {
                "name": path.name,
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return inventory


def build_run_signature(
    args: argparse.Namespace,
    variant: dict[str, object],
    clinical_format: str,
) -> dict[str, object]:
    module_path = SCRIPT_DIR / str(variant["module"])
    signature: dict[str, object] = {
        "schema_version": 2,
        "model_variant": args.model_variant,
        "sequence_length": int(variant["length"]),
        "clinical_format": clinical_format,
        "expression_file": file_fingerprint(args.expr_file),
        "clinical_file": file_fingerprint(args.clinic_file),
        "expression_sample_id_file": (
            file_fingerprint(args.expr_sample_id_file)
            if args.expr_sample_id_file
            else None
        ),
        "nested_script": file_fingerprint(Path(__file__)),
        "variant_module": file_fingerprint(module_path),
        "pretrained_model_dir": str(Path(args.pretrained_model_dir).resolve()),
        "pretrained_inventory": pretrained_inventory(args.pretrained_model_dir),
        "batch_sizes": list(args.batch_sizes),
        "freeze_layers_grid": list(args.freeze_layers_grid),
        "outer_splits": args.outer_splits,
        "inner_splits": args.inner_splits,
        "epochs": args.epochs,
        "tuning_horizons": list(args.tuning_horizons),
        "report_horizons": list(args.report_horizons),
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "event_distributed_batches": not args.disable_event_distributed_batches,
        "expected_hidden_layers": args.expected_hidden_layers,
        "seed": args.seed,
        "cox_loss": "mini-batch negative partial log-likelihood; Breslow ties",
    }
    return signature


def prepare_output_root(
    output_root: Path, signature: dict[str, object], resume: bool
) -> None:
    config_path = output_root / "run_config.json"
    if resume:
        if not config_path.exists():
            raise RuntimeError(
                f"cannot resume {output_root}: run_config.json is missing. "
                "Use a new output directory for this corrected implementation."
            )
        previous = json.loads(config_path.read_text()).get("signature")
        if previous != signature:
            previous_keys = set(previous or {})
            current_keys = set(signature)
            changed = sorted(
                key
                for key in previous_keys | current_keys
                if (previous or {}).get(key) != signature.get(key)
            )
            raise RuntimeError(
                "resume configuration does not match the cached run; changed fields: "
                + ", ".join(changed)
                + ". Use a new output directory or restore the original inputs/code."
            )
        return

    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {output_root}. "
            "Use a new directory; use --resume only for an identical signed run."
        )
    output_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "signature": signature,
        "signature_sha256": hashlib.sha256(
            json.dumps(signature, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    config_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_cohort(
    expr_file: str,
    clinic_file: str,
    sequence_length: int,
    clinical_format: str,
    expr_sample_id_file: str | None = None,
) -> Dataset:
    expr_raw = np.loadtxt(expr_file).astype(int).T
    nonempty_lines = [
        line.rstrip("\n")
        for line in Path(clinic_file).read_text().splitlines()
        if line.strip()
    ]
    if expr_raw.shape[0] != len(nonempty_lines):
        raise ValueError(
            "expression/clinical row mismatch: "
            f"{expr_raw.shape[0]} != {len(nonempty_lines)}"
        )

    if clinical_format == "standard":
        sample_col, event_col, time_col = 2, 1, 3
    elif clinical_format == "brca2048":
        sample_col, event_col, time_col = 0, 3, 4
    else:
        raise ValueError(f"unsupported clinical format: {clinical_format}")

    clinical_sample_ids = []
    for row_index, line in enumerate(nonempty_lines):
        parts = line.split("\t")
        if len(parts) <= sample_col:
            raise ValueError(
                f"clinical row {row_index + 1} does not contain sample-ID column "
                f"{sample_col + 1}"
            )
        clinical_sample_ids.append(str(parts[sample_col]))

    identity_status = "row_count_only"
    if expr_sample_id_file:
        expression_sample_ids = [
            line.strip()
            for line in Path(expr_sample_id_file).read_text().splitlines()
            if line.strip()
        ]
        if len(expression_sample_ids) != expr_raw.shape[0]:
            raise ValueError(
                "expression sample-ID count does not match expression columns: "
                f"{len(expression_sample_ids)} != {expr_raw.shape[0]}"
            )
        mismatches = [
            (index + 1, expression_id, clinical_id)
            for index, (expression_id, clinical_id) in enumerate(
                zip(expression_sample_ids, clinical_sample_ids)
            )
            if expression_id != clinical_id
        ]
        if mismatches:
            preview = "; ".join(
                f"row {index}: expression={expression_id!r}, clinical={clinical_id!r}"
                for index, expression_id, clinical_id in mismatches[:5]
            )
            raise ValueError(
                f"expression/clinical sample-ID order mismatch ({len(mismatches)} rows); "
                f"first mismatches: {preview}"
            )
        identity_status = "sample_ids_exact_match"

    rows: list[np.ndarray] = []
    events: list[int] = []
    times: list[float] = []
    sample_ids: list[str] = []
    source_row_indices: list[int] = []
    required_col = max(sample_col, event_col, time_col)
    for row_index, line in enumerate(nonempty_lines):
        parts = line.split("\t")
        if len(parts) <= required_col:
            continue
        if parts[time_col] in {"", "NA"} or parts[event_col] in {"", "NA"}:
            continue
        time = float(parts[time_col])
        event = int(parts[event_col])
        if time <= 0:
            continue
        if event not in {0, 1}:
            raise ValueError(f"event must be 0/1, got {event} on row {row_index + 1}")
        rows.append(expr_raw[row_index])
        events.append(event)
        times.append(time)
        sample_id = parts[sample_col].strip()
        if sample_id.upper() in {"", "NA", "NAN"}:
            raise ValueError(f"missing sample ID at clinical row {row_index + 1}")
        sample_ids.append(sample_id)
        source_row_indices.append(row_index)

    if len(rows) < 10:
        raise ValueError(f"only {len(rows)} valid survival records were loaded")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample IDs are not unique after survival filtering")
    # Different specimens from the same TCGA participant must not cross folds.
    patients = [sid[:12].upper() if re.match(r"^TCGA-\w{2}-\w{4}(?:-|$)", sid, re.I)
                else sid for sid in sample_ids]
    if len(set(patients)) != len(patients):
        raise ValueError("multiple specimens per TCGA patient; align one specimen per patient before CV")
    expression = np.asarray(rows)
    if expression.shape[1] != sequence_length:
        raise ValueError(
            f"expected {sequence_length} tokens, found {expression.shape[1]}"
        )
    return Dataset.from_dict(
        {
            "input_ids": expression.tolist(),
            "length": [sequence_length] * len(expression),
            "label": events,
            "time": times,
            "sample_ids": sample_ids,
            "row_index": list(range(len(expression))),
            "source_row_index": source_row_indices,
            "identity_status": [identity_status] * len(expression),
        }
    )


def validate_split_count(events: np.ndarray, n_splits: int, name: str) -> None:
    counts = np.bincount(events.astype(int), minlength=2)
    if n_splits < 2:
        raise ValueError(f"{name} must be at least 2")
    if counts.min() < n_splits:
        raise ValueError(
            f"{name}={n_splits} is larger than the smallest event stratum "
            f"({counts.min()})"
        )


def horizon_support_table(
    events: np.ndarray, times_days: np.ndarray, horizons: Sequence[float]
) -> pd.DataFrame:
    """Describe case/control support without using model predictions."""
    rows = []
    for horizon_years in sorted(set(float(value) for value in horizons)):
        horizon_days = horizon_years * 365.25
        rows.append(
            {
                "horizon_years": horizon_years,
                "cases_event_by_horizon": int(
                    ((events == 1) & (times_days <= horizon_days)).sum()
                ),
                "controls_beyond_horizon": int((times_days > horizon_days).sum()),
                "censored_before_horizon": int(
                    ((events == 0) & (times_days <= horizon_days)).sum()
                ),
                "at_risk_at_horizon": int((times_days >= horizon_days).sum()),
            }
        )
    return pd.DataFrame(rows)


def robust_scale_reference(values: np.ndarray) -> tuple[float, float]:
    median = float(np.median(values))
    q25, q75 = np.quantile(values, [0.25, 0.75])
    scale = float(q75 - q25)
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.std(values, ddof=1)) if len(values) > 1 else 1.0
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    return median, scale


def build_training_args(
    args: argparse.Namespace,
    output_dir: Path,
    batch_size: int,
    seed: int,
) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        group_by_length=args.disable_event_distributed_batches,
        length_column_name="length",
        remove_unused_columns=False,
        weight_decay=args.weight_decay,
        evaluation_strategy="no",
        save_strategy="no",
        logging_strategy="no",
        disable_tqdm=True,
        report_to=[],
        seed=seed,
        data_seed=seed,
        dataloader_drop_last=False,
    )


def fit_and_predict(
    args: argparse.Namespace,
    module,
    train_dataset: Dataset,
    test_dataset: Dataset,
    candidate: Candidate,
    output_dir: Path,
    seed: int,
    save_model: bool = False,
) -> dict[str, object]:
    metadata_columns = (
        "sample_ids",
        "row_index",
        "source_row_index",
        "identity_status",
    )
    train_for_model = train_dataset.remove_columns(
        [column for column in metadata_columns if column in train_dataset.column_names]
    )
    test_for_model = test_dataset.remove_columns(
        [column for column in metadata_columns if column in test_dataset.column_names]
    )

    def model_init():
        model = module.GeneformerCox(
            args.pretrained_model_dir, candidate.freeze_layers
        )
        return model.cuda() if torch.cuda.is_available() else model

    trainer = NestedCoxTrainer(
        model_init=model_init,
        args=build_training_args(args, output_dir, candidate.batch_size, seed),
        data_collator=module.DataCollatorForCellClassification(),
        train_dataset=train_for_model,
        event_distributed_batches=not args.disable_event_distributed_batches,
    )
    trainer.train()
    train_risk = np.asarray(trainer.predict(train_for_model).predictions).reshape(-1)
    test_risk = np.asarray(trainer.predict(test_for_model).predictions).reshape(-1)
    train_event = np.asarray(train_dataset["label"], dtype=int)
    train_time_years = np.asarray(train_dataset["time"], dtype=float) / 365.25

    train_cindex = module.c_index_harrell(
        train_event, train_time_years, train_risk
    )
    sign = -1.0 if np.isfinite(train_cindex) and train_cindex < 0.5 else 1.0
    train_risk = sign * train_risk
    test_risk = sign * test_risk
    median, iqr = robust_scale_reference(train_risk)
    train_scaled = (train_risk - median) / iqr
    test_scaled = (test_risk - median) / iqr

    if save_model:
        output_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(output_dir))
        torch.save(trainer.model.state_dict(), output_dir / "model_state.pt")

    return {
        "trainer": trainer,
        "train_risk": train_risk,
        "test_risk": test_risk,
        "train_scaled": train_scaled,
        "test_scaled": test_scaled,
        "train_median": median,
        "train_iqr": iqr,
        "sign": sign,
    }


def calculate_auc(
    train_dataset: Dataset,
    test_dataset: Dataset,
    test_risk: np.ndarray,
    horizons: Sequence[float],
    *,
    strict: bool,
    context: str,
) -> dict[str, float]:
    train_survival = Surv.from_arrays(
        np.asarray(train_dataset["label"], dtype=bool),
        np.asarray(train_dataset["time"], dtype=float) / 365.25,
    )
    test_survival = Surv.from_arrays(
        np.asarray(test_dataset["label"], dtype=bool),
        np.asarray(test_dataset["time"], dtype=float) / 365.25,
    )
    risk = np.asarray(test_risk, dtype=float).reshape(-1)
    if len(risk) != len(test_dataset) or not np.isfinite(risk).all():
        raise ValueError(f"{context}: risk predictions are missing or non-finite")
    results: dict[str, float] = {}
    for horizon in horizons:
        key = f"AUC_{float(horizon)}yr"
        try:
            auc, _ = cumulative_dynamic_auc(
                train_survival,
                test_survival,
                risk,
                np.asarray([float(horizon)], dtype=float),
            )
            value = float(np.asarray(auc).reshape(-1)[0])
            if not np.isfinite(value):
                raise ValueError("metric returned a non-finite value")
            results[key] = value
        except Exception as exc:
            message = f"{context}: AUC at {float(horizon):g} years failed: {exc}"
            if strict:
                raise RuntimeError(message) from exc
            warnings.warn(message, RuntimeWarning)
            results[key] = float("nan")
    return results


def finite_mean(values: Iterable[float]) -> float:
    finite = [float(value) for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def prediction_frame(
    dataset: Dataset,
    raw_risk: np.ndarray,
    scaled_risk: np.ndarray,
    outer_fold: int,
    inner_fold: int | None,
    candidate: Candidate,
    train_median: float,
    train_iqr: float,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "sample_id": dataset["sample_ids"],
            "row_index": dataset["row_index"],
            "source_row_index": dataset["source_row_index"],
            "outer_fold": outer_fold,
            "risk_raw": raw_risk,
            "risk_scaled": scaled_risk,
            "risk_group": np.where(scaled_risk > 0, "High risk", "Low risk"),
            "event": dataset["label"],
            "time_days": dataset["time"],
            "batch_size": candidate.batch_size,
            "freeze_layers": candidate.freeze_layers,
            "training_median": train_median,
            "training_iqr": train_iqr,
        }
    )
    if inner_fold is not None:
        frame["inner_fold"] = inner_fold
    return frame


def validate_cached_candidate(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    outer_train: Dataset,
    outer_fold: int,
    candidate: Candidate,
    inner_splits: int,
    tuning_horizons: Sequence[float],
) -> None:
    required_predictions = {
        "sample_id",
        "row_index",
        "outer_fold",
        "inner_fold",
        "risk_raw",
        "risk_scaled",
        "event",
        "time_days",
        "batch_size",
        "freeze_layers",
    }
    missing_predictions = required_predictions - set(predictions.columns)
    if missing_predictions:
        raise RuntimeError(
            f"cached predictions for {candidate.name} are missing columns: "
            f"{sorted(missing_predictions)}"
        )
    expected_ids = set(str(value) for value in outer_train["sample_ids"])
    observed_ids = set(predictions["sample_id"].astype(str))
    if (
        len(predictions) != len(outer_train)
        or predictions["sample_id"].astype(str).duplicated().any()
        or observed_ids != expected_ids
    ):
        raise RuntimeError(
            f"cached predictions for {candidate.name} do not exactly cover "
            f"outer fold {outer_fold}'s training patients"
        )
    if set(predictions["outer_fold"].astype(int)) != {outer_fold}:
        raise RuntimeError(f"cached predictions have the wrong outer fold: {candidate.name}")
    if set(predictions["batch_size"].astype(int)) != {candidate.batch_size}:
        raise RuntimeError(f"cached predictions have the wrong batch size: {candidate.name}")
    if set(predictions["freeze_layers"].astype(int)) != {candidate.freeze_layers}:
        raise RuntimeError(f"cached predictions have the wrong freeze value: {candidate.name}")

    required_metrics = {
        "outer_fold",
        "inner_fold",
        "candidate",
        "batch_size",
        "freeze_layers",
        "tuning_mean_auc",
        "c_index",
    } | {f"AUC_{float(horizon)}yr" for horizon in tuning_horizons}
    missing_metrics = required_metrics - set(metrics.columns)
    if missing_metrics:
        raise RuntimeError(
            f"cached metrics for {candidate.name} are missing columns: "
            f"{sorted(missing_metrics)}"
        )
    if len(metrics) != inner_splits or set(metrics["inner_fold"].astype(int)) != set(
        range(inner_splits)
    ):
        raise RuntimeError(
            f"cached metrics for {candidate.name} do not contain exactly "
            f"{inner_splits} inner folds"
        )
    if set(metrics["candidate"].astype(str)) != {candidate.name}:
        raise RuntimeError(f"cached metrics name mismatch: {candidate.name}")


def evaluate_candidate(
    args: argparse.Namespace,
    module,
    outer_train: Dataset,
    outer_fold: int,
    candidate: Candidate,
    candidate_dir: Path,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    prediction_path = candidate_dir / "inner_oof_predictions.csv"
    metrics_path = candidate_dir / "inner_fold_metrics.csv"
    if args.resume and prediction_path.exists() and metrics_path.exists():
        cached_predictions = pd.read_csv(prediction_path)
        cached_metrics = pd.read_csv(metrics_path)
        validate_cached_candidate(
            cached_predictions,
            cached_metrics,
            outer_train,
            outer_fold,
            candidate,
            args.inner_splits,
            args.tuning_horizons,
        )
        return cached_predictions, cached_metrics.to_dict("records")

    events = np.asarray(outer_train["label"], dtype=int)
    validate_split_count(events, args.inner_splits, "inner_splits")
    splitter = StratifiedKFold(
        n_splits=args.inner_splits,
        shuffle=True,
        random_state=args.seed + 1000 * (outer_fold + 1),
    )
    predictions: list[pd.DataFrame] = []
    metrics: list[dict[str, object]] = []
    for inner_fold, (fit_positions, validation_positions) in enumerate(
        splitter.split(np.arange(len(outer_train)), events)
    ):
        fit_dataset = outer_train.select(fit_positions)
        validation_dataset = outer_train.select(validation_positions)
        fold_dir = candidate_dir / f"inner_fold_{inner_fold}"
        result = fit_and_predict(
            args,
            module,
            fit_dataset,
            validation_dataset,
            candidate,
            fold_dir,
            seed=args.seed + outer_fold * 10000 + inner_fold * 100,
        )
        aucs = calculate_auc(
            fit_dataset,
            validation_dataset,
            result["test_scaled"],
            args.tuning_horizons,
            strict=True,
            context=(
                f"outer fold {outer_fold}, inner fold {inner_fold}, "
                f"candidate {candidate.name}"
            ),
        )
        validation_event = np.asarray(validation_dataset["label"], dtype=int)
        validation_time = (
            np.asarray(validation_dataset["time"], dtype=float) / 365.25
        )
        cindex = module.c_index_harrell(
            validation_event, validation_time, result["test_scaled"]
        )
        score = finite_mean(aucs.values())
        metric_row: dict[str, object] = {
            "outer_fold": outer_fold,
            "inner_fold": inner_fold,
            "candidate": candidate.name,
            "batch_size": candidate.batch_size,
            "freeze_layers": candidate.freeze_layers,
            "tuning_mean_auc": score,
            "c_index": cindex,
        }
        metric_row.update(aucs)
        metrics.append(metric_row)
        predictions.append(
            prediction_frame(
                validation_dataset,
                result["test_risk"],
                result["test_scaled"],
                outer_fold,
                inner_fold,
                candidate,
                result["train_median"],
                result["train_iqr"],
            )
        )
        del result
        shutil.rmtree(fold_dir, ignore_errors=True)

    prediction_table = pd.concat(predictions, ignore_index=True).sort_values("row_index")
    if len(prediction_table) != len(outer_train):
        raise RuntimeError("inner OOF predictions do not cover the outer-training set")
    candidate_dir.mkdir(parents=True, exist_ok=True)
    prediction_table.to_csv(prediction_path, index=False)
    pd.DataFrame(metrics).to_csv(metrics_path, index=False)
    return prediction_table, metrics


def select_candidate(summary: pd.DataFrame) -> Candidate:
    ranked = summary.copy()
    ranked["rank_score"] = ranked["mean_inner_auc"].fillna(-np.inf)
    ranked = ranked.sort_values(
        ["rank_score", "freeze_layers", "batch_size"],
        ascending=[False, True, True],
    )
    if not np.isfinite(ranked.iloc[0]["rank_score"]):
        raise RuntimeError("all inner-CV candidate scores are missing")
    row = ranked.iloc[0]
    return Candidate(int(row["batch_size"]), int(row["freeze_layers"]))


def choose_deployment_candidate(selected: Sequence[Candidate]) -> Candidate:
    counts = Counter((item.batch_size, item.freeze_layers) for item in selected)
    best_count = max(counts.values())
    tied = sorted(key for key, count in counts.items() if count == best_count)
    batch_size, freeze_layers = tied[0]
    return Candidate(batch_size, freeze_layers)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_nested(args)


def run_nested(args: argparse.Namespace) -> None:
    if len(set(args.batch_sizes)) != len(args.batch_sizes) or len(set(args.freeze_layers_grid)) != len(args.freeze_layers_grid):
        raise ValueError("duplicate batch sizes or freezing depths in the candidate grid")
    if args.outer_splits < 2 or args.inner_splits < 2:
        raise ValueError("outer-splits and inner-splits must both be at least 2")
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("gradient-accumulation-steps must be positive")
    if args.expected_hidden_layers is not None and args.expected_hidden_layers <= 0:
        raise ValueError("expected-hidden-layers must be positive")
    if len(set(args.tuning_horizons)) != len(args.tuning_horizons):
        raise ValueError("tuning-horizons must not contain duplicates")
    if len(set(args.report_horizons)) != len(args.report_horizons):
        raise ValueError("report-horizons must not contain duplicates")

    variant = VARIANTS[args.model_variant]
    clinical_format = (
        variant["default_clinical_format"]
        if args.clinical_format == "auto"
        else args.clinical_format
    )
    output_root = Path(args.out).resolve()
    run_signature = build_run_signature(args, variant, clinical_format)
    pretrained_config = load_pretrained_config(args.pretrained_model_dir)
    num_hidden_layers = pretrained_config.get("num_hidden_layers")
    if args.expected_hidden_layers is not None:
        if not isinstance(num_hidden_layers, int):
            raise ValueError(
                "--expected-hidden-layers was supplied but num_hidden_layers could "
                "not be read from the checkpoint config.json"
            )
        if num_hidden_layers != args.expected_hidden_layers:
            raise ValueError(
                "pretrained checkpoint depth does not match --expected-hidden-layers: "
                f"{num_hidden_layers} != {args.expected_hidden_layers}"
            )
    if isinstance(num_hidden_layers, int) and max(args.freeze_layers_grid) > num_hidden_layers:
        raise ValueError(
            "freeze layer candidate exceeds pretrained model depth: "
            f"{max(args.freeze_layers_grid)} > {num_hidden_layers}"
        )
    module = load_variant_module(args.model_variant)
    dataset = load_cohort(
        args.expr_file,
        args.clinic_file,
        int(variant["length"]),
        clinical_format,
        args.expr_sample_id_file,
    )
    events = np.asarray(dataset["label"], dtype=int)
    times_days = np.asarray(dataset["time"], dtype=float)
    validate_split_count(events, args.outer_splits, "outer_splits")
    prepare_output_root(output_root, run_signature, args.resume)
    support_table = horizon_support_table(
        events,
        times_days,
        list(args.tuning_horizons) + list(args.report_horizons),
    )
    support_table.to_csv(output_root / "survival_horizon_support.csv", index=False)
    candidates = [
        Candidate(batch_size, freeze_layers)
        for batch_size, freeze_layers in itertools.product(
            args.batch_sizes, args.freeze_layers_grid
        )
    ]
    splitter = StratifiedKFold(
        n_splits=args.outer_splits, shuffle=True, random_state=args.seed
    )

    all_outer_predictions: list[pd.DataFrame] = []
    all_outer_metrics: list[dict[str, object]] = []
    all_selected: list[dict[str, object]] = []
    selected_candidates: list[Candidate] = []

    for outer_fold, (train_positions, test_positions) in enumerate(
        splitter.split(np.arange(len(dataset)), events)
    ):
        print(f"\n========== Outer fold {outer_fold} ==========")
        outer_dir = output_root / f"outer_fold_{outer_fold}"
        candidate_root = outer_dir / "candidates"
        outer_train = dataset.select(train_positions)
        outer_test = dataset.select(test_positions)
        candidate_summaries: list[dict[str, object]] = []

        for candidate in candidates:
            print(f"  inner CV: {candidate.name}", flush=True)
            candidate_dir = candidate_root / candidate.name
            _, inner_metrics = evaluate_candidate(
                args,
                module,
                outer_train,
                outer_fold,
                candidate,
                candidate_dir,
            )
            candidate_summaries.append(
                {
                    "outer_fold": outer_fold,
                    "candidate": candidate.name,
                    "batch_size": candidate.batch_size,
                    "freeze_layers": candidate.freeze_layers,
                    "mean_inner_auc": finite_mean(
                        row["tuning_mean_auc"] for row in inner_metrics
                    ),
                    "mean_inner_c_index": finite_mean(
                        row["c_index"] for row in inner_metrics
                    ),
                }
            )

        summary_table = pd.DataFrame(candidate_summaries)
        outer_dir.mkdir(parents=True, exist_ok=True)
        summary_table.to_csv(outer_dir / "tuning_results.csv", index=False)
        selected = select_candidate(summary_table)
        selected_candidates.append(selected)
        print(f"  selected: {selected.name}")

        selected_inner_path = (
            candidate_root / selected.name / "inner_oof_predictions.csv"
        )
        selected_inner = pd.read_csv(selected_inner_path)
        selected_inner.to_csv(
            outer_dir / "selected_inner_oof_predictions.csv", index=False
        )

        model_dir = outer_dir / "selected_outer_model"
        outer_result = fit_and_predict(
            args,
            module,
            outer_train,
            outer_test,
            selected,
            model_dir,
            seed=args.seed + 100000 + outer_fold,
            save_model=True,
        )
        outer_predictions = prediction_frame(
            outer_test,
            outer_result["test_risk"],
            outer_result["test_scaled"],
            outer_fold,
            None,
            selected,
            outer_result["train_median"],
            outer_result["train_iqr"],
        )
        outer_predictions.to_csv(
            outer_dir / "outer_test_predictions.csv", index=False
        )
        prediction_frame(
            outer_train,
            outer_result["train_risk"],
            outer_result["train_scaled"],
            outer_fold,
            None,
            selected,
            outer_result["train_median"],
            outer_result["train_iqr"],
        ).to_csv(outer_dir / "outer_train_reference_predictions.csv", index=False)

        outer_aucs = calculate_auc(
            outer_train,
            outer_test,
            outer_result["test_scaled"],
            args.report_horizons,
            strict=False,
            context=f"outer fold {outer_fold}",
        )
        test_event = np.asarray(outer_test["label"], dtype=int)
        test_time = np.asarray(outer_test["time"], dtype=float) / 365.25
        outer_cindex = module.c_index_harrell(
            test_event, test_time, outer_result["test_scaled"]
        )
        metric_row: dict[str, object] = {
            "outer_fold": outer_fold,
            "n_train": len(outer_train),
            "n_test": len(outer_test),
            "batch_size": selected.batch_size,
            "freeze_layers": selected.freeze_layers,
            "c_index": outer_cindex,
            "training_median": outer_result["train_median"],
            "training_iqr": outer_result["train_iqr"],
        }
        metric_row.update(outer_aucs)
        all_outer_metrics.append(metric_row)
        del outer_result
        all_outer_predictions.append(outer_predictions)
        all_selected.append(
            {
                "outer_fold": outer_fold,
                "batch_size": selected.batch_size,
                "freeze_layers": selected.freeze_layers,
            }
        )

    nested_predictions = pd.concat(all_outer_predictions, ignore_index=True).sort_values(
        "row_index"
    )
    if len(nested_predictions) != len(dataset):
        raise RuntimeError("outer-fold predictions do not cover the full cohort")
    nested_predictions.to_csv(output_root / "nested_oof_predictions.csv", index=False)
    outer_metrics_table = pd.DataFrame(all_outer_metrics)
    outer_metrics_table.to_csv(output_root / "outer_fold_metrics.csv", index=False)
    summary_rows = []
    for metric in [
        column
        for column in outer_metrics_table.columns
        if column == "c_index" or column.startswith("AUC_")
    ]:
        values = outer_metrics_table[metric].dropna().to_numpy(dtype=float)
        summary_rows.append(
            {
                "metric": metric,
                "n_outer_folds": len(values),
                "mean": float(np.mean(values)) if len(values) else np.nan,
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                "se": (
                    float(np.std(values, ddof=1) / np.sqrt(len(values)))
                    if len(values) > 1
                    else np.nan
                ),
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        output_root / "nested_performance_summary.csv", index=False
    )
    pd.DataFrame(all_selected).to_csv(
        output_root / "selected_hyperparameters.csv", index=False
    )
    np.savetxt(
        output_root / "OOF_risk.txt",
        nested_predictions["risk_scaled"].to_numpy(),
        fmt="%.8f",
    )
    np.savetxt(
        output_root / "OOF_sample_ids.txt",
        nested_predictions["sample_id"].to_numpy(dtype=str),
        fmt="%s",
    )
    np.savetxt(
        output_root / "OOF_fold_ids.txt",
        nested_predictions["outer_fold"].to_numpy(dtype=int),
        fmt="%d",
    )
    np.savetxt(
        output_root / "OOF_risk_group.txt",
        nested_predictions["risk_group"].to_numpy(dtype=str),
        fmt="%s",
    )

    provenance = {
        "analysis": "nested_cross_validation",
        "model_variant": args.model_variant,
        "pretrained_model_config": pretrained_config,
        "clinical_format": clinical_format,
        "outer_splits": args.outer_splits,
        "inner_splits": args.inner_splits,
        "seed": args.seed,
        "epochs_prespecified": args.epochs,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "gradient_accumulation_interpretation": (
            "optimizer accumulation only; Cox risk sets remain per mini-batch"
        ),
        "cox_loss": "mini-batch negative partial log-likelihood with Breslow ties",
        "event_distributed_batches": not args.disable_event_distributed_batches,
        "event_batch_policy": (
            "all training patients used exactly once per epoch; observed events "
            "distributed as evenly as possible; no patient duplication"
            if not args.disable_event_distributed_batches
            else "standard Trainer sampling"
        ),
        "candidate_seed_policy": (
            "same random seed for every hyperparameter candidate within an inner fold"
        ),
        "tuning_metric": "mean time-dependent AUC across support-based tuning horizons",
        "tuning_horizons_years": args.tuning_horizons,
        "report_horizons_years": args.report_horizons,
        "batch_size_candidates": args.batch_sizes,
        "batch_size_selection": (
            "fixed before nested CV"
            if len(args.batch_sizes) == 1
            else "selected within inner CV"
        ),
        "freeze_layer_candidates": args.freeze_layers_grid,
        "horizon_support_file": "survival_horizon_support.csv",
        "long_horizon_policy": (
            "10/15-year AUCs are reported from held-out predictions but are "
            "excluded from hyperparameter selection and interpreted with the "
            "case/control counts in survival_horizon_support.csv"
        ),
        "risk_cutpoint": "median of the corresponding fitted model's outer-training predictions",
        "risk_scaling": "(risk - outer-training median) / outer-training IQR",
        "reported_predictions": "outer-fold held-out only",
        "expression_clinical_identity_check": dataset[0]["identity_status"],
        "run_config_file": "run_config.json",
        "n_samples": len(dataset),
    }
    (output_root / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )

    if not args.skip_final_model:
        deployment_candidate = choose_deployment_candidate(selected_candidates)
        print(f"\nDeployment-only full model: {deployment_candidate.name}")
        full_model_dir = output_root / "deployment_full_model"
        deployment_result = fit_and_predict(
            args,
            module,
            dataset,
            dataset,
            deployment_candidate,
            full_model_dir,
            seed=args.seed + 999999,
            save_model=True,
        )
        deployment_reference = prediction_frame(
            dataset,
            deployment_result["train_risk"],
            deployment_result["train_scaled"],
            -1,
            None,
            deployment_candidate,
            deployment_result["train_median"],
            deployment_result["train_iqr"],
        )
        deployment_reference.to_csv(
            full_model_dir / "training_reference_DO_NOT_REPORT.csv", index=False
        )
        deployment_manifest = {
            "purpose": "external-cohort inference only; training metrics must not be reported",
            "selection_rule": "modal hyperparameter pair across outer folds; deterministic tie-break",
            "batch_size": deployment_candidate.batch_size,
            "freeze_layers": deployment_candidate.freeze_layers,
            "epochs": args.epochs,
            "training_median": deployment_result["train_median"],
            "training_iqr": deployment_result["train_iqr"],
            "risk_sign": deployment_result["sign"],
            "model_variant": args.model_variant,
            "pretrained_model_dir": str(Path(args.pretrained_model_dir).resolve()),
            "pretrained_model_config": pretrained_config,
        }
        (full_model_dir / "deployment_manifest.json").write_text(
            json.dumps(deployment_manifest, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
