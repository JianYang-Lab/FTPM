# FTPM V1 for TCGA-BRCA

Use [run_brca_v1.py](../scripts/run_brca_v1.py) from the repository root.
It reuses the [nested trainer](../scripts/FTPM_nested_cv.py) and the
[GeneformerCox network](../scripts/FTPM_2048_brca.py). The network applies
masked mean pooling to the final hidden states and a linear risk head.
Training uses mini-batch Cox partial likelihood with Breslow ties.

| Mode | Hyperparameters | Intended use |
| --- | --- | --- |
| `nested` | 4 batch sizes × 10 freezing depths, selected independently per outer fold | Held-out BRCA predictions, ROC, KM and C-index |
| `refit` | Batch size 8, first 3 encoder layers frozen | One full-cohort fit for independent external prediction |

BS8/L3 is the chosen refit configuration. It won outer fold 1 in the expanded
BRCA search. The five-fold performance estimates describe the entire selection
procedure. They cannot be attributed to the single refit configuration.
The generic trainer has a separate optional modal-pair rule, which the V1
entry point bypasses.

## Environment and inputs

Use the original training environment if available. The reported cluster stack
used PyTorch 2.0.1, Transformers 4.31.0 and Accelerate 0.21.0. For local tests,
the following Python 3.11 environment uses a small synthetic BERT and a stand-in
collator. The requirements file records the test environment, not a historical
cluster lockfile.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-brca-v1.txt
MPLBACKEND=Agg python -m unittest discover -s tests -p 'test_brca_v1.py'
```

For real runs install the matching Geneformer V1 source exposing
`geneformer.DataCollatorForCellClassification` and supply the local
`geneformer-12L-30M` checkpoint with its config and weights. Use one GPU.
Provide the following local files or adjust the paths below.

- `data/brca/tokens.txt` contains 2,048 rows × N columns of numeric Geneformer
  V1 token IDs, one patient per column, without headers. The BRCA workflow
  uses bulk profiles ranked with the original single-cell median factors.
  Tokenization occurs upstream.
- `data/brca/clinical.txt` is a headerless, tab-separated file in the same
  order. Columns 1, 4 and 5 give the unique patient ID, OS event (1 for death,
  0 for censoring) and follow-up in days. Resolve multiple specimens per
  patient before splitting.
- If available, add `--expr-sample-id-file data/brca/ids.txt` to both commands
  below. Supply one independently recorded ID per expression column in order.
  Without this file, the loader can check the count but cannot verify alignment.

## Evaluation and figures

```bash
inputs=(--expr-file data/brca/tokens.txt --clinic-file data/brca/clinical.txt
        --pretrained-model-dir checkpoints/geneformer-12L-30M)
run=results/brca-v1/nested
figures=results/brca-v1/figures
python scripts/run_brca_v1.py nested "${inputs[@]}" --out "$run"
```

The five outer folds and three inner folds are stratified by event status.
Each outer training set compares batch sizes 2, 4, 8, 16 and freezing depths
0, 1, 2, 3, 4, 5, 6, 8, 10, 12. The criterion is mean inner-validation
time-dependent AUC at 3 and 5 years. Ties favor fewer frozen layers, then a
smaller batch. The training settings are 30 epochs, learning rate 5e-5, two
gradient accumulation steps and base seed 42. Cox risk sets stay within each
mini-batch. Each outer fit estimates risk orientation, median and scale from
its training predictions. A score above the training median defines high risk.

Use `--resume` only with an identical signed nested run. For two existing
compatible runs with disjoint freezing grids, replace the training command
with the following merge into a **new** directory. The merge reuses the
matching source winner's held-out predictions for each fold. Keep the
source runs for their checkpoints and inner-OOF predictions.

```bash
run=results/brca-v1/merged
python scripts/merge_nested_grid_results.py \
  --source-result-dir results/brca-v1/even \
  --source-result-dir results/brca-v1/layers-1-3-5 --out "$run"
```

Run these commands with `run` pointing to one completed evaluation or merge.

```bash
export MPLBACKEND=Agg
python scripts/plot_nested_python_figures.py --result-dir "$run" \
  --out-dir "$figures" --panels abcd --horizons 1,3,5,10,15
python scripts/plot_nested_revision_diagnostics.py --batch-result-dir "$run" \
  --freeze-result-dir "$run" --out-dir "$figures" --tuning-horizons 3,5
python scripts/plot_outerfold_selection_combined.py --result-dir "$run" \
  --out "$figures/selection.pdf" --final-batch-size 8 --final-freeze-layers 3
```

Check `selected_hyperparameters.csv`, `nested_oof_predictions.csv`,
`outer_fold_metrics.csv`, `nested_performance_summary.csv` and
`survival_horizon_support.csv`. The KM plot uses the stored fold-specific
groups. The selection figure summarizes inner scores across overlapping
outer training sets with descriptive SD. Its highlighted configuration must
be among the fold winners. The highlight does not determine model training.

## Full-cohort refit and external prediction

Reuse the Bash input array above. This step runs once in a separate directory.
Keep the training cohort out of external evaluation.

```bash
python scripts/run_brca_v1.py refit "${inputs[@]}" --out results/brca-v1/refit
python scripts/FTPM_predict_external.py \
  --deployment-model-dir results/brca-v1/refit/deployment_full_model \
  --expr-file data/external/tokens.txt --sample-id-file data/external/ids.txt \
  --out results/brca-v1/external
```

Use the same tokenization and checkpoint for external samples. The predictor
applies the training sign, median and scale saved in `deployment_manifest.json`.
Keep patient data, model files and run outputs local.

## Historical runs

The expanded grid combines an even-layer search and a later extension with
layers 1, 3 and 5. Document that sequence when reporting it. This repository
packages the local V1 implementation. Some cluster outputs include extra
fields such as `freeze_backbone` that this trainer does not write. Before
claiming exact reproduction, compare the original `run_config.json` script and
variant SHA-256 values with the files used for the rerun, and check the
checkpoint, preprocessing, environment and patient order.
