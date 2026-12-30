######################################################
## FTPM_cancer_4096_brca.py
## Author: Shuhua Chen
## Version: 1.0
## GPU VRAM >= 80GB
######################################################
"""BRCA nested CV for ftpm_cancer_4096."""


import numpy as np
import torch
import torch.nn as nn
from transformers import BertModel


def DataCollatorForCellClassification():
    # Defer Geneformer resource loading until the trainer needs the collator.
    from geneformer import DataCollatorForCellClassification as Collator

    return Collator()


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
                num += (risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])
            elif event[j] == 1 and time[j] < time[i]:
                den += 1
                num += (risk[j] > risk[i]) + 0.5 * (risk[i] == risk[j])
    return np.nan if den == 0 else num / den


# ================= Model =================
class GeneformerCox(nn.Module):
    def __init__(self, pretrained_dir, freeze_layers=0):
        super().__init__()
        # FTPM uses last_hidden_state and never consumes pooler_output.
        self.bert = BertModel.from_pretrained(
            pretrained_dir, add_pooling_layer=False
        )
        hidden = self.bert.config.hidden_size
        self.attn = nn.Linear(hidden, 1)
        self.linear = nn.Linear(hidden, 1)

        for layer in self.bert.encoder.layer[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state  # (B, L, H)

        attn_scores = self.attn(last_hidden).squeeze(-1)
        attn_scores = attn_scores.masked_fill(
            attention_mask == 0,
            torch.finfo(attn_scores.dtype).min
        )
        attn_weights = torch.softmax(attn_scores, dim=1)

        pooled = torch.sum(
            last_hidden * attn_weights.unsqueeze(-1),
            dim=1
        )
        risk = self.linear(pooled).squeeze(-1)

        return {"logits": risk}


def main(argv=None):
    from FTPM_nested_cv import run_variant

    run_variant("ftpm_cancer_4096", argv)


if __name__ == "__main__":
    main()
