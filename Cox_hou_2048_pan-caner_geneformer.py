######################################################
## pan-cancer_5_fold_cv_geneformer_OS.event.py
## Author: Shuhua Chen
## Version: 2.5 (Fixed)
## GPU VRAM >= 40GB
######################################################

######################################################
#python /chenshuhua/project/Hou-test/scripts/v1_old_fpkm_expr/5_fold_cv/Cox_hou_2048_pan-caner_geneformer.py \
#  --data_root /chenshuhua/project/MMM/data/TCGA/ \
#  --out /chenshuhua/project/Hou-test/scripts/v1_old_fpkm_expr/2048Pan_Cox_result/ \
#  --pretrained_model_dir /chenshuhua/software/src/Geneformer_d20230801/Geneformer/geneformer-12L-30M/
######################################################


import os
import argparse
import numpy as np
import torch
import torch.nn as nn

from datasets import Dataset
from sklearn.model_selection import StratifiedKFold
from transformers import BertModel, Trainer, TrainingArguments
from geneformer import DataCollatorForCellClassification
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv


# ================= Cancer types =================
CANCER_TYPES = [
    "BRCA","KIRC","LUSC","LUAD","OV","GBM","LAML",
    "PRAD","THCA","HNSC","COAD","LGG","STAD",
    "LIHC","SKCM","BLCA","CESC","SARC",
    "ESCA","PAAD"
]


# ================= Args =================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze_layers', type=int, default=4)
    parser.add_argument('--geneformer_batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--max_lr', type=float, default=5e-5)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--n_splits', type=int, default=5)
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--out', type=str, required=True)
    parser.add_argument('--pretrained_model_dir', type=str, required=True)
    parser.add_argument('--cancer_types', type=str, default=None)
    parser.add_argument('--weight_decay', type=float, default=0.01)

    args = parser.parse_args()

    if args.cancer_types is None:
        args.cancer_types = CANCER_TYPES
    else:
        args.cancer_types = args.cancer_types.split(",")

    return args


# ================= Utils =================
def days_to_years(days):
    return np.array(days, dtype=float) / 365.25


def compute_time_auc(train_y_struct, test_y_struct, risk_score, horizons=[1, 3, 5, 10, 15]):
    aucs = {}
    for h in horizons:
        try:
            auc, _ = cumulative_dynamic_auc(
              train_y_struct,
              test_y_struct,
              risk_score,
              times=[h]
            )
            aucs[f"AUC_{h}yr"] = float(auc[0])
        except:
            aucs[f"AUC_{h}yr"] = np.nan
    return aucs


def c_index_harrell(event, time, risk):
    event = np.asarray(event)
    time  = np.asarray(time)
    risk  = np.asarray(risk)
    num, den = 0.0, 0.0
    n = len(time)
    for i in range(n):
        for j in range(i + 1, n):
            if event[i] == 1 and time[i] < time[j]:
                den += 1
                if risk[i] > risk[j]:   num += 1
                elif risk[i] == risk[j]: num += 0.5
            elif event[j] == 1 and time[j] < time[i]:
                den += 1
                if risk[j] > risk[i]:   num += 1
                elif risk[i] == risk[j]: num += 0.5
    return np.nan if den == 0 else num / den


# ================= Model =================
class GeneformerCox(nn.Module):
    def __init__(self, pretrained_dir, freeze_layers=0):
        super().__init__()
        self.bert = BertModel.from_pretrained(pretrained_dir)
        hidden = self.bert.config.hidden_size
        self.linear = nn.Linear(hidden, 1)
        for layer in self.bert.encoder.layer[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # mean pooling
        last_hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (last_hidden * mask).sum(1) / mask.sum(1)
        risk = self.linear(pooled).squeeze(-1)
        return {"logits": risk}


# ================= Cox Trainer =================
class CoxTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        device = next(model.parameters()).device
        time  = inputs["time"].to(device).float()
        event = inputs["labels"].to(device).float()
        outputs = model(
          input_ids=inputs["input_ids"].to(device),
          attention_mask=inputs["attention_mask"].to(device)
        )
        risk = outputs["logits"]

        if torch.isnan(risk).any():
            print("Warning: NaN in risk scores")

        order = torch.argsort(time, descending=True)
        risk  = risk[order]
        event = event[order]

        log_cumsum = torch.logcumsumexp(risk, dim=0)
        loss = -(risk - log_cumsum) * event

        if event.sum() > 0:
            loss = loss.sum() / event.sum()
        else:
            loss = torch.tensor(0.0, device=device, requires_grad=True)

        return (loss, outputs) if return_outputs else loss


# ================= Data =================
def load_tcga_data(data_root, cancer_type):
    data_dir = os.path.join(data_root, f"TCGA-{cancer_type}")

    expr_file = os.path.join(data_dir, f"{cancer_type}_expr_token_2048_without_colnames.txt")
    if not os.path.exists(expr_file):
        raise FileNotFoundError(f"Expression file not found: {expr_file}")
    expr_raw = np.loadtxt(expr_file).astype(int).T  # (n_samples, 2048)

    clinic_file = os.path.join(data_dir, f"{cancer_type}_sur_clinic_lnc_gene_without_colnames.txt")
    if not os.path.exists(clinic_file):
        raise FileNotFoundError(f"Clinical file not found: {clinic_file}")

    labels, times, sample_ids, expr_keep = [], [], [], []
    skipped = 0

    with open(clinic_file) as f:
        for i, line in enumerate(f):
            if line.strip() == "":
                continue
            parts = line.strip().split("\t")
            if len(parts) < 4:
                skipped += 1
                continue
            time_str = parts[3]
            if time_str in ["NA", ""]:
                skipped += 1
                continue
            try:
                time_val = float(time_str)
            except ValueError:
                skipped += 1
                continue
            if time_val <= 0:
                skipped += 1
                continue
            labels.append(int(parts[1]))
            times.append(time_val)
            sample_ids.append(parts[2])
            expr_keep.append(expr_raw[i])

    print(f"  Loaded {len(labels)} valid samples (skipped {skipped})")
    return np.array(expr_keep), labels, times, sample_ids


# ================= Main =================
def run_geneformer_5fold(args, cancer_type):

    try:
        expr, labels, times, sample_ids = load_tcga_data(args.data_root, cancer_type)
    except Exception as e:
        print(f"[ERROR] Failed to load {cancer_type}: {e}")
        return

    times_np  = np.array(times, dtype=float)
    labels_np = np.array(labels)
    n_samples = len(labels)

    print(f"  Expr shape:  {expr.shape}")
    print(f"  Event rate:  {labels_np.mean():.1%} ({labels_np.sum()}/{n_samples})")

    dataset = Dataset.from_dict({
        "input_ids":  expr.tolist(),
        "length":     [2048] * n_samples,
        "label":      labels,
        "time":       times,
        "sample_ids": sample_ids,
    })
    dataset_for_train = dataset.remove_columns(["sample_ids"])

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=42)

    OOF_train_events = []
    OOF_train_times  = []
    OOF_risk         = np.zeros(n_samples)
    OOF_sample_ids   = np.array(sample_ids)

    exp_name    = f"freeze{args.freeze_layers}_bs{args.geneformer_batch_size}"
    result_root = os.path.join(args.out, f"TCGA-{cancer_type}", exp_name)
    os.makedirs(result_root, exist_ok=True)

    # ================= CV =================
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(n_samples), labels_np)):
        print(f"\n========== Fold {fold} ==========")

        train_ds = dataset_for_train.select(train_idx)
        val_ds   = dataset_for_train.select(val_idx)

        fold_dir        = os.path.join(result_root, f"fold_{fold}")
        table_dir       = os.path.join(fold_dir, "table")
        model_table_dir = os.path.join(fold_dir, "model_table")
        model_dir       = os.path.join(model_table_dir, "model")
        os.makedirs(table_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        def model_init():
            return GeneformerCox(args.pretrained_model_dir, args.freeze_layers).cuda()

        training_args = TrainingArguments(
          output_dir=model_dir,
          per_device_train_batch_size=args.geneformer_batch_size,
          per_device_eval_batch_size=args.geneformer_batch_size,
          num_train_epochs=args.epochs,
          learning_rate=args.max_lr,
          warmup_ratio=args.warmup_ratio,
          evaluation_strategy="no",
          group_by_length=True,
          length_column_name="length",
          remove_unused_columns=False,
          gradient_accumulation_steps=2,
          weight_decay=args.weight_decay,
          disable_tqdm=True,
          seed=42,
        )

        trainer = CoxTrainer(
          model_init=model_init,
          args=training_args,
          data_collator=DataCollatorForCellClassification(),
          train_dataset=train_ds,
          eval_dataset=val_ds,
        )
        trainer.train()

        # ========== Predictions & Risk Sign ==========
        val_risk   = trainer.predict(val_ds).predictions.reshape(-1)
        train_risk = trainer.predict(train_ds).predictions.reshape(-1)
        train_event = np.array(train_ds["label"])
        val_event   = np.array(val_ds["label"])

        # sign flip based on train
        if train_risk[train_event == 1].mean() < train_risk[train_event == 0].mean():
            val_risk   = -val_risk
            train_risk = -train_risk

        train_time = days_to_years(train_ds["time"])
        val_time   = days_to_years(val_ds["time"])

        train_y_struct = Surv.from_arrays(train_event.astype(bool), train_time)
        val_y_struct   = Surv.from_arrays(val_event.astype(bool), val_time)

        fold_auc    = compute_time_auc(train_y_struct, val_y_struct, val_risk)
        fold_cindex = c_index_harrell(val_event, val_time, val_risk)
        print(f"  C-index: {fold_cindex:.4f}")

        with open(os.path.join(table_dir, "survival_metrics.txt"), "w") as f:
            f.write(f"C-index: {fold_cindex}\n")
            for k, v in fold_auc.items():
                f.write(f"{k}: {v}\n")

        np.savetxt(os.path.join(table_dir, "train_sample_ids.txt"), OOF_sample_ids[train_idx], fmt="%s")
        np.savetxt(os.path.join(table_dir, "val_sample_ids.txt"),   OOF_sample_ids[val_idx],   fmt="%s")
        np.savetxt(os.path.join(table_dir, "risk_score.txt"),       val_risk,                  fmt="%.6f")
        np.savetxt(os.path.join(table_dir, "y_label.txt"),          val_event,                 fmt="%d")

        trainer.save_model(model_dir)

        OOF_risk[val_idx] = val_risk
        OOF_train_events.extend(train_event.tolist())
        OOF_train_times.extend(train_time.tolist())

    # ================= OOF =================
    final_dir = os.path.join(result_root, "FINAL")
    os.makedirs(final_dir, exist_ok=True)

    oof_time     = days_to_years(times_np)
    oof_y_struct = Surv.from_arrays(labels_np.astype(bool), oof_time)
    oof_train_struct = Surv.from_arrays(
      np.array(OOF_train_events).astype(bool),
      np.array(OOF_train_times)
    )

    oof_cindex = c_index_harrell(labels_np, oof_time, OOF_risk)
    oof_auc    = compute_time_auc(oof_train_struct, oof_y_struct, OOF_risk)
    print(f"\n  OOF C-index: {oof_cindex:.4f}")

    np.savetxt(os.path.join(final_dir, "OOF_risk.txt"),       OOF_risk,       fmt="%.6f")
    np.savetxt(os.path.join(final_dir, "OOF_y_label.txt"),    labels_np,      fmt="%d")
    np.savetxt(os.path.join(final_dir, "OOF_sample_ids.txt"), OOF_sample_ids, fmt="%s")

    with open(os.path.join(final_dir, "OOF_survival_metrics.txt"), "w") as f:
        f.write(f"C-index: {oof_cindex}\n")
        for k, v in oof_auc.items():
            f.write(f"{k}: {v}\n")

    # ================= FINAL MODEL =================
    print("\n========== Training Final Cox Model ==========")

    final_model_dir = os.path.join(final_dir, "FINAL_MODEL")
    os.makedirs(final_model_dir, exist_ok=True)

    final_args = TrainingArguments(
      output_dir=final_model_dir,
      per_device_train_batch_size=args.geneformer_batch_size,
      num_train_epochs=args.epochs,
      learning_rate=args.max_lr,
      warmup_ratio=args.warmup_ratio,
      evaluation_strategy="no",
      gradient_accumulation_steps=2,
      group_by_length=True,
      length_column_name="length",
      remove_unused_columns=False,
      weight_decay=args.weight_decay,
      disable_tqdm=True,
      seed=42,
    )

    final_trainer = CoxTrainer(
      model_init=lambda: GeneformerCox(args.pretrained_model_dir, args.freeze_layers).cuda(),
      args=final_args,
      data_collator=DataCollatorForCellClassification(),
      train_dataset=dataset_for_train,
    )
    final_trainer.train()
    final_trainer.save_model(final_model_dir)

    final_risk = final_trainer.predict(dataset_for_train).predictions.reshape(-1)

    if final_risk[labels_np == 1].mean() < final_risk[labels_np == 0].mean():
        final_risk = -final_risk

    np.savetxt(os.path.join(final_dir, "FINAL_risk.txt"),       final_risk,     fmt="%.6f")
    np.savetxt(os.path.join(final_dir, "FINAL_y_label.txt"),    labels_np,      fmt="%d")
    np.savetxt(os.path.join(final_dir, "FINAL_sample_ids.txt"), OOF_sample_ids, fmt="%s")

    final_struct = Surv.from_arrays(labels_np.astype(bool), oof_time)
    final_auc    = compute_time_auc(final_struct, final_struct, final_risk)
    final_cindex = c_index_harrell(labels_np, oof_time, final_risk)

    with open(os.path.join(final_dir, "FINAL_apparent_metrics.txt"), "w") as f:
        f.write("# WARNING: Training set performance (DATA LEAKAGE - DO NOT REPORT)\n")
        f.write(f"C-index: {final_cindex}\n")
        for k, v in final_auc.items():
            f.write(f"{k}: {v}\n")

    print(f"\nDone. Results saved to {result_root}")


# ================= Entry =================
def main():
    args = parse_args()
    for cancer_type in args.cancer_types:
        print(f"\n\n================ TCGA-{cancer_type} =================")
        try:
            run_geneformer_5fold(args, cancer_type)
        except Exception as e:
            print(f"[ERROR] Failed to process {cancer_type}: {e}")
            import traceback
            traceback.print_exc()
            continue


if __name__ == "__main__":
    main()