######################################################
## Cox_hou_2048_brca_geneformer.py
## Author: Shuhua Chen
## Version: 3.0
## GPU VRAM >= 40GB
######################################################

######################################################
#python /chenshuhua/project/Hou-test/scripts/v1_old_fpkm_expr/5_fold_cv/Cox_hou_2048_brca_geneformer.py \
#  --expr_file /chenshuhua/project/MMM/data/expr_token_2048_without_colnames.txt \
#  --clinic_file /chenshuhua/project/MMM/data/sur_clinic_lnc_gene_without_colnames.txt \
#  --out /chenshuhua/project/Hou-test/scripts/v1_old_fpkm_expr/2048_result/ \
#  --pretrained_model_dir /chenshuhua/software/src/Geneformer_d20230801/Geneformer/geneformer-12L-30M/
######################################################

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn

from datasets import Dataset
from sklearn.model_selection import StratifiedKFold
from transformers import BertModel, Trainer, TrainingArguments, EarlyStoppingCallback
from geneformer import DataCollatorForCellClassification
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv


# ================= Args =================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze_layers', type=int, default=4)
    parser.add_argument('--geneformer_batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--max_lr', type=float, default=5e-5)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--n_splits', type=int, default=5)
    parser.add_argument('--expr_file', type=str, required=True)
    parser.add_argument('--clinic_file', type=str, required=True)
    parser.add_argument('--pretrained_model_dir', type=str, required=True)
    parser.add_argument('--out', type=str, required=True)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    return parser.parse_args()

# ================= Utils =================
def days_to_years(days):
    return np.array(days, dtype=float) / 365.25

def compute_time_auc(train_y_struct, test_y_struct, risk_score, horizons=[1,3,5,10,15]):
    aucs = {}
    for h in horizons:
        try:
            auc,_ = cumulative_dynamic_auc(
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
    num, den = 0.0, 0.0
    n = len(time)
    for i in range(n):
        for j in range(i+1,n):
            if event[i]==1 and time[i]<time[j]:
                den+=1; num+=(risk[i]>risk[j])+0.5*(risk[i]==risk[j])
            elif event[j]==1 and time[j]<time[i]:
                den+=1; num+=(risk[j]>risk[i])+0.5*(risk[i]==risk[j])
    return np.nan if den==0 else num/den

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
        outputs = model(input_ids=inputs["input_ids"].to(device),
                          attention_mask=inputs["attention_mask"].to(device))
        risk = outputs["logits"]

        if torch.isnan(risk).any():
            print("Warning: NaN in risk scores")
            
        #按时间从大到小排序（从晚到早）
        order = torch.argsort(time, descending=True)
        risk = risk[order]
        event = event[order]

        #计算累积风险和的对数
        # log_cumsum[i] = log(Σ_{j>=i} exp(risk[j]))
        # 即：从 i 往后所有样本的 exp(risk) 之和
        log_cumsum = torch.logcumsumexp(risk, dim=0)
        loss = -(risk - log_cumsum) * event

        #加epsilon避免除0
        event_sum = event.sum()
        if event_sum > 0:
              loss = loss.sum() / event_sum #只对发生事件的样本求和，按事件数归一化
        else:
              loss = torch.tensor(0.0, requires_grad=True, device=device)

        return (loss, outputs) if return_outputs else loss
    

# ================= Main =================
def run_geneformer_5fold(args):
    expr_raw = np.loadtxt(args.expr_file).astype(int).T
    clinic_line_count = 0
    with open(args.clinic_file) as f:
        for line in f:
            if line.strip() != "":
                clinic_line_count += 1

    # 检查行数是否一致
    if expr_raw.shape[0] != clinic_line_count:
        raise ValueError(
              f"Row count mismatch!\n"
              f"  Expr file: {expr_raw.shape[0]} rows\n"
              f"  Clinic file: {clinic_line_count} rows (excluding empty lines)\n"
              f"  These two files must have the same number of rows.\n"
              f"  Please check your input files."
        )
        
    labels, times, sample_ids, expr_keep = [], [], [], []

    with open(args.clinic_file) as f:
        for i,line in enumerate(f):
            if line.strip() == "": continue
            parts = line.strip().split("\t")
            if parts[4] in ["NA",""] or float(parts[4]) <= 0:continue 
            labels.append(int(parts[3]))
            times.append(float(parts[4]))
            sample_ids.append(parts[0])
            expr_keep.append(expr_raw[i])

    expr = np.array(expr_keep)
    dataset = Dataset.from_dict({
        "input_ids": expr.tolist(),
        "length": [2048] * expr.shape[0],
        "label": labels,
        "time": times,
        "sample_ids": sample_ids
    })
    # dataset = dataset.rename_column("labels", "label")
    dataset_for_train = dataset.remove_columns(["sample_ids"])
    labels_np = np.array(labels)
    n_samples = len(dataset)

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=42)

    OOF_train_events = []
    OOF_train_times = []
    OOF_y_score = np.zeros(n_samples)
    OOF_fold_auc = {}
    OOF_fold_cindex = []
    OOF_sample_ids = np.array(dataset["sample_ids"])

    result_root = os.path.join(args.out, f"freeze{args.freeze_layers}_bs{args.geneformer_batch_size}")
    os.makedirs(result_root, exist_ok=True)

    # ================= CV =================
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(n_samples), labels_np)):
        print(f"\n========== Fold {fold} ==========")
        train_ds = dataset_for_train.select(train_idx)
        val_ds   = dataset_for_train.select(val_idx)
        fold_dir = os.path.join(result_root, f"fold_{fold}")
        table_dir = os.path.join(fold_dir, "table")
        model_dir = os.path.join(fold_dir, "model")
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
            remove_unused_columns=False,
            evaluation_strategy="no",        
            group_by_length=True,          # ← 加速训练
            length_column_name="length",
            weight_decay=args.weight_decay,
            gradient_accumulation_steps=2,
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
        val_risk = trainer.predict(val_ds).predictions.reshape(-1)
        train_risk = trainer.predict(train_ds).predictions.reshape(-1)
        train_event = np.array(train_ds["label"])
        val_event   = np.array(val_ds["label"])

        # sign flip only based on train
        if train_risk[train_event==1].mean() < train_risk[train_event==0].mean():
            val_risk = -val_risk
            train_risk = -train_risk

        train_time = days_to_years(train_ds["time"])
        val_time   = days_to_years(val_ds["time"])

        train_y_struct = Surv.from_arrays(train_event.astype(bool), train_time)
        val_y_struct   = Surv.from_arrays(val_event.astype(bool), val_time)

        # ================= Save fold results =================
        np.savetxt(os.path.join(table_dir,"risk_score.txt"), val_risk, fmt="%.6f")
        np.savetxt(os.path.join(table_dir,"y_label.txt"), val_event, fmt="%d")
        np.savetxt(os.path.join(table_dir,"val_sample_ids.txt"), OOF_sample_ids[val_idx], fmt="%s")

        # Survival metrics
        fold_auc = compute_time_auc(train_y_struct, val_y_struct, val_risk)
        fold_cindex = c_index_harrell(val_event, val_time, val_risk)
        with open(os.path.join(table_dir,"survival_metrics.txt"), "w") as f:
            f.write(f"C-index: {fold_cindex}\n")
            for k,v in fold_auc.items():
                f.write(f"{k}: {v}\n")

        OOF_y_score[val_idx] = val_risk
        OOF_fold_cindex.append(fold_cindex)
        OOF_train_events.extend(train_event.tolist())
        OOF_train_times.extend(train_time.tolist())
        for k,v in fold_auc.items():
            OOF_fold_auc.setdefault(k, []).append(v)

    # ================= OOF + FINAL =================
    final_dir = os.path.join(result_root, "FINAL")
    os.makedirs(final_dir, exist_ok=True)

    np.savetxt(os.path.join(final_dir,"OOF_risk_score.txt"), OOF_y_score, fmt="%.6f")
    np.savetxt(os.path.join(final_dir,"OOF_y_label.txt"), labels_np, fmt="%d")
    np.savetxt(os.path.join(final_dir,"OOF_sample_ids.txt"), OOF_sample_ids, fmt="%s")

    # OOF metrics
    oof_event = labels_np
    oof_time = days_to_years(dataset["time"])
    oof_y_struct = Surv.from_arrays(oof_event.astype(bool), oof_time)

    oof_cindex = c_index_harrell(oof_event, oof_time, OOF_y_score)
    oof_train_struct = Surv.from_arrays(
      np.array(OOF_train_events).astype(bool),
      np.array(OOF_train_times)
    )
    oof_auc = compute_time_auc(oof_train_struct, oof_y_struct, OOF_y_score)

    with open(os.path.join(final_dir,"OOF_survival_metrics.txt"), "w") as f:
        f.write(f"C-index: {oof_cindex}\n")
        for k,v in oof_auc.items():
            f.write(f"{k}: {v}\n")

    # ================= FINAL model =================
    final_model_dir = os.path.join(final_dir, "model")
    os.makedirs(final_model_dir, exist_ok=True)
    
    final_training_args = TrainingArguments(
         output_dir=final_model_dir,
         per_device_train_batch_size=args.geneformer_batch_size,
         per_device_eval_batch_size=args.geneformer_batch_size,
         num_train_epochs=args.epochs,
         learning_rate=args.max_lr,
         warmup_ratio=args.warmup_ratio,
         remove_unused_columns=False,
         evaluation_strategy="no",
         group_by_length=True,          # ← 加速训练
         length_column_name="length",
         weight_decay=args.weight_decay,
         gradient_accumulation_steps=2,
         seed=42,
     )
    
    final_trainer = CoxTrainer(
         model_init=lambda: GeneformerCox(args.pretrained_model_dir, args.freeze_layers).cuda(),
         args=final_training_args,
         data_collator=DataCollatorForCellClassification(),
         train_dataset=dataset_for_train,
    )
    final_trainer.train()
    final_trainer.save_model(final_model_dir)  # FIX: 保存最终模型

    final_risk  = final_trainer.predict(dataset_for_train).predictions.reshape(-1)
    final_label = labels_np
    final_time  = days_to_years(dataset["time"])

    # Sign flip based on train apparent
    if final_risk[final_label==1].mean() < final_risk[final_label==0].mean():
        final_risk = -final_risk

    np.savetxt(os.path.join(final_dir,"FINAL_risk_score.txt"), final_risk, fmt="%.6f")
    np.savetxt(os.path.join(final_dir,"FINAL_y_label.txt"), final_label, fmt="%d")
    np.savetxt(os.path.join(final_dir,"FINAL_sample_ids.txt"), OOF_sample_ids, fmt="%s")

    # FINAL survival metrics
    final_struct = Surv.from_arrays(final_label.astype(bool), final_time)
    final_auc = compute_time_auc(final_struct, final_struct, final_risk)
    final_cindex = c_index_harrell(final_label, final_time, final_risk)

    with open(os.path.join(final_dir, "FINAL_apparent_metrics.txt"), "w") as f:
        f.write("# WARNING: Training set performance (DATA LEAKAGE - DO NOT REPORT)\n")
        f.write(f"C-index: {final_cindex}\n")
        for k, v in final_auc.items():
            f.write(f"{k}: {v}\n")

def main():
    args = parse_args()
    run_geneformer_5fold(args)

if __name__=="__main__":
    main()

