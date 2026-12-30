"""CPU checks with synthetic tokens, a small BERT and a stand-in collator."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from transformers import BertConfig, BertModel, default_data_collator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import FTPM_nested_cv as cv
import FTPM_predict_external as external
import run_brca_v1 as v1


class BrcaV1Tests(unittest.TestCase):
    def options(self, mode, root):
        cli = v1.parse_args([
            mode, "--expr-file", str(root / "tokens.txt"),
            "--clinic-file", str(root / "clinical.txt"),
            "--pretrained-model-dir", str(root / "bert"),
            "--out", str(root / "output"),
        ])
        return cv.build_parser().parse_args(v1.training_options(cli))

    def test_nested_and_refit_use_different_settings(self):
        nested = self.options("nested", Path("."))
        self.assertEqual(nested.batch_sizes, [2, 4, 8, 16])
        self.assertEqual(nested.freeze_layers_grid, [0, 1, 2, 3, 4, 5, 6, 8, 10, 12])
        self.assertEqual((nested.outer_splits, nested.inner_splits), (5, 3))
        self.assertEqual(nested.tuning_horizons, [3, 5])
        self.assertEqual(nested.report_horizons, [1, 3, 5, 10, 15])
        self.assertTrue(nested.skip_final_model)
        refit = self.options("refit", Path("."))
        self.assertEqual((refit.batch_sizes, refit.freeze_layers_grid), ([8], [3]))
        self.assertEqual(refit.epochs, 30)

    def test_inner_selection_ignores_outer_scores(self):
        candidates = pd.DataFrame({
            "batch_size": [4, 8, 16], "freeze_layers": [0, 3, 6],
            "mean_inner_auc": [0.58, 0.63, 0.63], "outer_auc": [0.72, 0.49, 0.61],
        })
        self.assertEqual(cv.select_candidate(candidates), cv.Candidate(8, 3))

    def test_refit_and_external_single_patient(self):
        def collate(rows):
            batch = default_data_collator(rows)
            batch["attention_mask"] = torch.ones_like(batch["input_ids"])
            return batch

        stub = SimpleNamespace(DataCollatorForCellClassification=lambda: collate)
        key = "ftpm_v1_2048"
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"geneformer": stub}), \
                patch.dict(cv.VARIANTS[key], length=8), \
                patch.dict(external.VARIANTS, {key: ("FTPM_2048_brca.py", 8)}):
            root = Path(tmp)
            config = BertConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                                num_attention_heads=2, num_hidden_layers=12)
            BertModel(config, add_pooling_layer=False).save_pretrained(root / "bert")
            args = self.options("refit", root)
            args.epochs = 1
            np.savetxt(args.expr_file, np.random.default_rng(42).integers(1, 32, (8, 16)))
            Path(args.clinic_file).write_text("".join(
                f"P{i}\tF\t50\t{i % 2}\t{100 + i}\n" for i in range(16)
            ))
            v1.refit(cv, args)
            directory = Path(args.out) / "deployment_full_model"
            manifest = json.loads((directory / "deployment_manifest.json").read_text())
            self.assertEqual((manifest["batch_size"], manifest["freeze_layers"]), (8, 3))
            self.assertFalse((Path(args.out) / "nested_oof_predictions.csv").exists())
            with self.assertRaises(FileExistsError):
                v1.refit(cv, args)
            np.savetxt(root / "external.txt", np.arange(1, 9))
            (root / "ids.txt").write_text("external-1\n")
            external.main(["--deployment-model-dir", str(directory),
                           "--expr-file", str(root / "external.txt"),
                           "--sample-id-file", str(root / "ids.txt"),
                           "--out", str(root / "scores")])
            result = pd.read_csv(root / "scores" / "external_predictions.csv")
            self.assertEqual(result.sample_id.tolist(), ["external-1"])
            expected = (result.risk_raw[0] - manifest["training_median"]) / manifest["training_iqr"]
            self.assertAlmostEqual(result.risk_scaled[0], expected, places=4)
            self.assertEqual(result.risk_group[0], "High risk" if expected > 0 else "Low risk")


if __name__ == "__main__":
    unittest.main()
