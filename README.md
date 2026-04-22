<p align="center">
  <h1 align="center">FTPM: Fine-Tuning Pre-trained Model to advance precision prognosis</h1>
  <p align="center">
    A Cox survival analysis framework built on Geneformer for cancer prognosis prediction using gene expression data
  </p>
</p>

<div align="center">

|              |                                                                                                                                                                    |
|--------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| __Status__     | [![Project Status][status-badge]][status-url] [![Maintenance][maintenance-badge]][maintenance-url]                                                                |
| __Activity__   | [![GitHub commits][commits-badge]][commits-url] [![Last Commit][last-commit-badge]][last-commit-url]                                                             |
| __Community__  | [![GitHub stars][stars-badge]][stars-url] [![GitHub forks][forks-badge]][forks-url]                                                                               |
| __Downloads__  | [![Downloads][downloads-badge]][downloads-url]                                                                                                                    |
| __License__    | [![License: MIT][license-badge]][license-url]                                                                                                                     |
| __Platform__   | [![Linux][linux-badge]][linux-url]                                                                                                                                 |
| __Contribute__ | [![Issues][issues-badge]][issues-url] [![PRs Welcome][pr-badge]][pr-url]                                                                                         |

</div>

<!-- Badges -->
[status-badge]: https://img.shields.io/badge/status-active-success.svg
[status-url]: https://github.com/JianYang-Lab/FTMP
[maintenance-badge]: https://img.shields.io/badge/Maintained%3F-yes-green.svg
[maintenance-url]: https://github.com/JianYang-Lab/FTMP/graphs/commit-activity
[commits-badge]: https://img.shields.io/github/commit-activity/m/JianYang-Lab/FTMP
[commits-url]: https://github.com/JianYang-Lab/FTMP/commits/main
[last-commit-badge]: https://img.shields.io/github/last-commit/JianYang-Lab/FTMP
[last-commit-url]: https://github.com/JianYang-Lab/FTMP/commits/main
[stars-badge]: https://img.shields.io/github/stars/JianYang-Lab/FTMP?style=social
[stars-url]: https://github.com/JianYang-Lab/FTMP/stargazers
[forks-badge]: https://img.shields.io/github/forks/JianYang-Lab/FTMP?style=social
[forks-url]: https://github.com/JianYang-Lab/FTMP/network/members
[downloads-badge]: https://img.shields.io/github/downloads/JianYang-Lab/FTMP/total
[downloads-url]: https://github.com/JianYang-Lab/FTMP/releases
[license-badge]: https://img.shields.io/badge/License-MIT-yellow.svg
[license-url]: https://opensource.org/licenses/MIT
[linux-badge]: https://img.shields.io/badge/platform-Linux-blue.svg
[linux-url]: https://www.linux.org/
[issues-badge]: https://img.shields.io/github/issues/JianYang-Lab/FTMP
[issues-url]: https://github.com/JianYang-Lab/FTMP/issues
[pr-badge]: https://img.shields.io/badge/PRs-welcome-brightgreen.svg
[pr-url]: https://github.com/JianYang-Lab/FTMP/pulls

---

## Overview

**FTPM** (Fine-Tuning Models for Cancer Prognosis) is a computational framework that fine-tunes [Geneformer](https://huggingface.co/ctheodoris/Geneformer) -- a transformer-based foundation model pretrained on large-scale single-cell transcriptomes -- for cancer survival prediction using Cox proportional hazards regression.

The framework supports:

- **Single-cancer analysis** (e.g., BRCA) and **pan-cancer analysis** across 20 TCGA cancer types
- **Two token resolutions**: 2048-token and 4096-token input sequences
- **Two pooling strategies**: mean pooling (2048 models) and attention-based pooling (4096 models)
- **5-fold stratified cross-validation** with comprehensive survival metrics
- **Early stopping** (4096 pan-cancer variant) for robust model selection

## Architecture

```
Gene Expression Tokens (2048 or 4096)
         │
         ▼
┌─────────────────────┐
│  Geneformer Encoder  │  (Pretrained BERT-based, 12 layers)
│  (Partial Freezing)  │  Freeze first N layers
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   Pooling Layer      │  Mean Pooling (2048) / Attention Pooling (4096)
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   Linear Head        │  hidden_size → 1
└─────────┬───────────┘
          │
          ▼
     Risk Score  ──→  Cox Partial Likelihood Loss
```

## Models

FTPM provides four model variants with increasing complexity:

| Model | Script | Resolution | Pooling | Cancer Scope | Early Stopping | GPU VRAM |
|-------|--------|-----------|---------|-------------|---------------|----------|
| FTPM-2048-BRCA | `FTPM_2048_brca.py` | 2048 | Mean | Single (BRCA) | No | >= 40 GB |
| FTPM-4096-BRCA | `FTPM_4096_brca.py` | 4096 | Attention | Single (BRCA) | No | >= 80 GB |
| FTPM-2048-Pan | `FTPM_2048_pan-caner.py` | 2048 | Mean | 20 cancer types | No | >= 40 GB |
| FTPM-4096-Pan | `FTPM_4096_pan-caner.py` | 4096 | Attention | 20 cancer types | No | >= 80 GB |
| CLcancer-4096-BRCA | `FTPM_cancer_4096_brca.py` | 4096 | Attention | Single (BRCA) | Yes | >= 80 GB |
| CLcancer-4096-Pan | `FTPM_cancer_4096_pan-caner.py` | 4096 | Attention | 20 cancer types | Yes | >= 80 GB |

### Supported TCGA Cancer Types (Pan-cancer models)

BRCA, KIRC, LUSC, LUAD, OV, GBM, LAML, PRAD, THCA, HNSC, COAD, LGG, STAD, LIHC, SKCM, BLCA, CESC, SARC, ESCA, PAAD

## Parameters

### Common Parameters (All Models)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--pretrained_model_dir` | str | *required* | Path to pretrained Geneformer model directory |
| `--out` | str | *required* | Output directory for results and models |
| `--freeze_layers` | int | model-dependent | Number of BERT encoder layers to freeze |
| `--epochs` | int | model-dependent | Number of training epochs |
| `--max_lr` | float | 5e-5 | Maximum learning rate |
| `--warmup_ratio` | float | 0.1 | Warmup ratio for learning rate scheduler |
| `--weight_decay` | float | 0.01 | L2 regularization weight decay |
| `--n_splits` | int | 5 | Number of cross-validation folds |

### Single-Cancer Model Parameters (BRCA)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--expr_file` | str | *required* | Path to gene expression token file (tab-separated, no header) |
| `--clinic_file` | str | *required* | Path to clinical survival data file |
| `--geneformer_batch_size` | int | 8 (2048) / 4 (4096) | Training batch size |

### Early Stopping Parameters (CLcancer models only)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--patience` | int | 5 | Number of epochs to wait for improvement before stopping |
| `--es_threshold` | float | 0.001 | Minimum improvement threshold for early stopping |

### Pan-Cancer Model Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--data_root` | str | *required* | Root directory containing TCGA data subdirectories |
| `--cancer_types` | str | None (all 20) | Comma-separated list of cancer types to process (e.g., `BRCA,LUAD,KIRC`) |
| `--geneformer_batch_size` | int | 8 (2048) / 4 (4096) | Training batch size |

### Early Stopping Parameters (CLcancer-4096-Pan only)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--patience` | int | 5 | Number of epochs to wait for improvement before stopping |
| `--es_threshold` | float | 0.001 | Minimum improvement threshold for early stopping |

### Model-Specific Defaults

| Parameter | FTPM-2048-BRCA | FTPM-4096-BRCA | FTPM-2048-Pan | FTPM-4096-Pan | CLcancer-4096-BRCA | CLcancer-4096-Pan |
|-----------|:---:|:---:|:---:|:---:|:---:|:---:|
| `freeze_layers` | 4 | 2 | 4 | 2 | 8 | 8 |
| `geneformer_batch_size` | 8 | 4 | 8 | 4 | 4 | 4 |
| `epochs` | 50 | 30 | 50 | 30 | 40 | 40 |
| `patience` | — | — | — | — | 5 | 5 |
| `es_threshold` | — | — | — | — | 0.001 | 0.001 |

## Installation

### Prerequisites

- Python >= 3.8
- CUDA-compatible GPU (>= 40 GB VRAM for 2048 models, >= 80 GB for 4096 models)

### Dependencies

```bash
pip install torch transformers datasets scikit-learn scikit-survival numpy geneformer
```

## Data

### Data Format

**Gene Expression Token File** (`expr_token_*.txt`):
- Tab-separated values, no column headers
- Each row represents one sample
- Each column contains a gene expression token ID (integer)
- 2048 columns for 2048-token models, 4096 columns for 4096-token models

**Clinical Survival File** (`sur_clinic.txt`):
- Tab-separated values
- Single-cancer format: `sample_id \t col2 \t col3 \t event(0/1) \t time_in_days`
- Pan-cancer format: `col1 \t event(0/1) \t sample_id \t time_in_days`
- Samples with `NA` or missing time/event values are automatically excluded

### Data Directory Structure (Pan-cancer models)

```
data_root/
├── TCGA-BRCA/
│   ├── expr_token_2048_without_colnames.txt   # or 4096
│   └── sur_clinic.txt
├── TCGA-KIRC/
│   ├── expr_token_2048_without_colnames.txt
│   └── sur_clinic.txt
├── TCGA-LUAD/
│   └── ...
└── ... (20 cancer types)
```

### Data Download

- **TCGA gene expression data**: [GDC Data Portal](https://portal.gdc.cancer.gov/)
- **TCGA clinical data**: [GDC Data Portal - Clinical](https://portal.gdc.cancer.gov/exploration?filters=%7B%22op%22%3A%22and%22%2C%22content%22%3A%5B%7B%22op%22%3A%22in%22%2C%22content%22%3A%7B%22field%22%3A%22cases.project.program.name%22%2C%22value%22%3A%5B%22TCGA%22%5D%7D%7D%5D%7D)
- **Geneformer pretrained models**: [Hugging Face - Geneformer](https://huggingface.co/ctheodoris/Geneformer)

## Usage

### Single-Cancer Analysis (BRCA, 2048 tokens)

```bash
python FTPM_2048_brca.py \
    --expr_file /path/to/expr_token_2048_without_colnames.txt \
    --clinic_file /path/to/sur_clinic.txt \
    --pretrained_model_dir /path/to/geneformer-12L-30M/ \
    --out /path/to/output/ \
    --freeze_layers 4 \
    --epochs 50 \
    --max_lr 5e-5
```

### Single-Cancer Analysis (BRCA, 4096 tokens)

```bash
python FTPM_4096_brca.py \
    --expr_file /path/to/expr_token_4096_without_colnames.txt \
    --clinic_file /path/to/sur_clinic.txt \
    --pretrained_model_dir /path/to/gf-12L-95M-i4096/ \
    --out /path/to/output/ \
    --freeze_layers 2 \
    --epochs 30
```

### Pan-Cancer Analysis (2048 tokens, all 20 cancer types)

```bash
python FTPM_2048_pan-caner.py \
    --data_root /path/to/TCGA_2048/ \
    --pretrained_model_dir /path/to/geneformer-12L-30M/ \
    --out /path/to/output/ \
    --freeze_layers 4 \
    --epochs 50
```

### Pan-Cancer Analysis (4096 tokens, selected cancer types)

```bash
python FTPM_4096_pan-caner.py \
    --data_root /path/to/TCGA_4096/ \
    --pretrained_model_dir /path/to/gf-12L-95M-i4096/ \
    --out /path/to/output/ \
    --freeze_layers 2 \
    --epochs 30
```

### CLcancer Single-Cancer Analysis (BRCA, 4096 tokens, early stopping)

```bash
python FTPM_cancer_4096_brca.py \
    --expr_file /path/to/expr_token_4096_without_colnames.txt \
    --clinic_file /path/to/sur_clinic.txt \
    --pretrained_model_dir /path/to/gf-12L-95M-i4096_CLcancer/ \
    --out /path/to/output/ \
    --freeze_layers 8 \
    --epochs 40 \
    --patience 5 \
    --es_threshold 0.001
```

### CLcancer Pan-Cancer Analysis (4096 tokens, early stopping, selected cancer types)

```bash
python FTPM_cancer_4096_pan-caner.py \
    --data_root /path/to/TCGA_4096/ \
    --pretrained_model_dir /path/to/gf-12L-95M-i4096_CLcancer/ \
    --out /path/to/output/ \
    --cancer_types BRCA,LUAD,KIRC \
    --patience 5 \
    --es_threshold 0.001
```

## Output

Each model produces the following output structure:

```
output_dir/
├── [TCGA-CANCER_TYPE/]          # Pan-cancer only
│   └── freeze{N}_bs{B}/
│       ├── fold_0/ ~ fold_4/
│       │   ├── table/
│       │   │   ├── risk_score.txt
│       │   │   ├── y_label.txt
│       │   │   └── survival_metrics.txt
│       │   └── model/
│       └── FINAL/
│           ├── OOF_risk_score.txt
│           ├── OOF_y_label.txt
│           ├── OOF_survival_metrics.txt
│           ├── FINAL_risk_score.txt
│           ├── FINAL_y_label.txt
│           ├── FINAL_apparent_metrics.txt
│           └── model/
```

### Evaluation Metrics

- **Harrell's C-index**: Concordance between predicted risk and actual survival
- **Time-dependent AUC**: Cumulative dynamic AUC at 1, 3, 5, 10, and 15-year horizons

## AI-Assisted Analysis

### ftmp_vibe: MCP Integration for Claude Code

FTMP includes `ftmp_vibe`, an MCP (Model Context Protocol) server that exposes all FTMP models as tools usable by [Claude Code](https://claude.ai/claude-code). This lets Claude directly run survival predictions, check your environment, and search documentation.

#### Installation

```bash
# 1. Install the MCP package
cd FTMP/ftmp_vibe
pip install -e .

# 2. Register as a Claude Code MCP server
claude mcp add ftmp -- python -m ftmp_mcp

# 3. Install the skill guide for Claude
cp -r ftmp_skill ~/.claude/skills/
```

#### Available MCP Tools

| Tool | Description |
|------|-------------|
| `check_ftmp_installation` | Verify environment (Python, torch, CUDA, GPU VRAM, geneformer, scripts) |
| `run_ftmp_cox_2048_brca` | Single-cancer BRCA, 2048 tokens, mean pooling, GPU >= 40 GB |
| `run_ftmp_cox_4096_brca` | Single-cancer BRCA, 4096 tokens, attention pooling, GPU >= 80 GB |
| `run_ftmp_cox_2048_pan_cancer` | Pan-cancer (20 types), 2048 tokens, GPU >= 40 GB |
| `run_ftmp_cox_4096_pan_cancer` | Pan-cancer, 4096 tokens, GPU >= 80 GB |
| `run_ftmp_cox_cancer_4096_brca` | Single-cancer BRCA, 4096 tokens, early stopping, GPU >= 80 GB |
| `run_ftmp_cox_cancer_4096_pan_cancer` | Pan-cancer, 4096 tokens, early stopping, GPU >= 80 GB |
| `search_ftmp_docs` | Search README documentation |

#### Usage with Claude Code

After installation, ask Claude naturally:

```
"Run FTMP survival prediction on my BRCA data"
"Check if my GPU environment is ready for FTMP"
"Search FTMP docs for clinical file format"
```

Claude will use the MCP tools to check your environment, run models, and interpret results.

### Prompt Templates

FTMP also includes a [SKILL.md](SKILL.md) prompt template for manual AI-assisted interpretation of survival analysis results. You can use it with Claude or other LLMs to:

- Interpret C-index and time-dependent AUC metrics
- Compare model performance across cancer types and folds
- Identify potential overfitting from OOF vs. FINAL metric discrepancies
- Generate publication-ready summaries of results
- Suggest hyperparameter tuning strategies

See [SKILL.md](SKILL.md) for the full prompt template and usage instructions.

## Citation

If you use FTMP in your research, please cite:


## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
