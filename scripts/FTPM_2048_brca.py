######################################################
## FTPM_2048_brca.py
## Author: Shuhua Chen
## Version: 1.0
## GPU VRAM >= 40GB
######################################################
"""BRCA nested CV for ftpm_v1_2048."""


import numpy as np
import torch
import torch.nn as nn
from transformers import BertModel


def DataCollatorForCellClassification():
    # Defer Geneformer resource loading until the trainer needs the collator.
    from geneformer import DataCollatorForCellClassification as Collator

    return Collator()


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
        # FTPM pools last_hidden_state directly; an unused randomly initialized
        # BERT pooler only creates a misleading checkpoint warning.
        self.bert = BertModel.from_pretrained(
            pretrained_dir, add_pooling_layer=False
        )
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


def main(argv=None):
    from FTPM_nested_cv import run_variant

    run_variant("ftpm_v1_2048", argv)


if __name__ == "__main__":
    main()

