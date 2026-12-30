#!/usr/bin/env python3
"""Run the BRCA V1 nested evaluation or a separate BS8/L3 deployment refit."""

import argparse
import json
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("nested", "refit"))
    parser.add_argument("--expr-file", required=True)
    parser.add_argument("--clinic-file", required=True)
    parser.add_argument("--expr-sample-id-file")
    parser.add_argument("--pretrained-model-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true", help="Resume an identical nested run")
    args = parser.parse_args(argv)
    if args.resume and args.mode != "nested":
        parser.error("--resume is only available for nested evaluation")
    return args


def training_options(args):
    nested = args.mode == "nested"
    options = [
        "--model-variant", "ftpm_v1_2048", "--clinical-format", "brca2048",
        "--expr-file", args.expr_file, "--clinic-file", args.clinic_file,
        "--pretrained-model-dir", args.pretrained_model_dir, "--out", args.out,
        "--expected-hidden-layers", "12",
        "--batch-sizes", "2,4,8,16" if nested else "8",
        "--freeze-layers-grid", "0,1,2,3,4,5,6,8,10,12" if nested else "3",
        "--outer-splits", "5", "--inner-splits", "3", "--epochs", "30",
        "--learning-rate", "5e-5", "--gradient-accumulation-steps", "2",
        "--tuning-horizons", "3,5", "--report-horizons", "1,3,5,10,15",
        "--seed", "42",
    ]
    if args.expr_sample_id_file:
        options.extend(["--expr-sample-id-file", args.expr_sample_id_file])
    if nested:
        options.append("--skip-final-model")
    if args.resume:
        options.append("--resume")
    return options


def refit(cv, args):
    """Train once using the existing V1 trainer. Never emit performance metrics."""
    root = Path(args.out).resolve()
    config = cv.load_pretrained_config(args.pretrained_model_dir)
    if config.get("num_hidden_layers") != args.expected_hidden_layers:
        raise ValueError("BRCA V1 requires a 12-layer Geneformer checkpoint")
    variant = cv.VARIANTS[args.model_variant]
    candidate = cv.Candidate(args.batch_sizes[0], args.freeze_layers_grid[0])
    module = cv.load_variant_module(args.model_variant)
    cohort = cv.load_cohort(args.expr_file, args.clinic_file, variant["length"],
                            args.clinical_format, args.expr_sample_id_file)
    if not any(cohort["label"]):
        raise ValueError("Cox fitting requires observed events")
    seed = args.seed + 999999  # Same offset as the nested trainer's deployment step.
    signature = cv.build_run_signature(args, variant, args.clinical_format)
    signature.update(analysis="fixed_refit", fit_seed=seed,
                     entry_point=cv.file_fingerprint(__file__))
    cv.prepare_output_root(root, signature, resume=False)
    model_dir = root / "deployment_full_model"
    result = cv.fit_and_predict(args, module, cohort, cohort, candidate,
                                model_dir, seed=seed, save_model=True)
    manifest = {
        "purpose": "External inference only. All BRCA patients were used for fitting.",
        "selection_rule": "Fixed BRCA V1 refit configuration",
        "model_variant": args.model_variant,
        "batch_size": candidate.batch_size,
        "freeze_layers": candidate.freeze_layers,
        "epochs": args.epochs,
        "fit_seed": seed,
        "n_train": len(cohort),
        "training_median": result["train_median"],
        "training_iqr": result["train_iqr"],
        "risk_sign": result["sign"],
        "pretrained_model_dir": str(Path(args.pretrained_model_dir).resolve()),
        "pretrained_model_config": config,
    }
    (model_dir / "deployment_manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    print(f"Saved {candidate.name} for external inference in {model_dir}")


def main(argv=None):
    args = parse_args(argv)
    import FTPM_nested_cv as cv

    options = training_options(args)
    if args.mode == "nested":
        cv.main(options)
    else:
        refit(cv, cv.build_parser().parse_args(options))


if __name__ == "__main__":
    main()
