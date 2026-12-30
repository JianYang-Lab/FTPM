"""Exercise public entry points, inner selection and second-stage Cox scoring."""

import json
import runpy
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

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import FTPM_nested_cv as cv
import crossfit_multimodal_survival as multi


def collate(rows):
    batch = default_data_collator(rows)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    return batch


class NestedVariants(unittest.TestCase):
    def test_all_six_entry_points(self):
        for key, spec in cv.VARIANTS.items():
            for pan in (False, True):
                name = spec["module"].replace("brca", "pan-caner") if pan else spec["module"]
                entry = runpy.run_path(str(SCRIPTS / name))["main"]
                cli = ["--out", "output", "--pretrained_model_dir", "model"]
                if pan:
                    cli += ["--data_root", "data", "--cancer_types", "LUAD,KIRC"]
                else:
                    cli += ["--expr_file", "tokens", "--clinic_file", "clinic"]
                with self.subTest(name=name), patch.object(cv, "run_nested") as run:
                    entry(cli)
                    self.assertEqual(run.call_count, 2 if pan else 1)
                    args = run.call_args.args[0]
                    self.assertEqual(args.model_variant, key)
                    self.assertEqual((args.outer_splits, args.inner_splits), (5, 3))
                    self.assertTrue(args.skip_final_model)
                    self.assertEqual(args.epochs, 30)
                    self.assertEqual(args.batch_sizes, [2, 4, 8, 16])
                    self.assertEqual(args.freeze_layers_grid, [0, 1, 2, 3, 4, 5, 6, 8, 10, 12])
                    self.assertEqual(args.tuning_horizons, [3, 5])
                    if pan:
                        self.assertEqual(args.clinical_format, "standard")
                        self.assertIn(f"KIRC_expr_token_{spec['length']}_", args.expr_file)
                        self.assertEqual([call.args[0].out for call in run.call_args_list],
                                         ["output/TCGA-LUAD", "output/TCGA-KIRC"])

    def test_distinct_barcodes_for_one_patient_fail_before_splitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = ["TCGA-ZZ-0001-01A", "TCGA-ZZ-0001-11A"] + [f"P{i}" for i in range(10)]
            np.savetxt(root / "expr", np.ones((8, len(ids))))
            (root / "clinic").write_text("".join(f"x\t1\t{sid}\t500\n" for sid in ids))
            with self.assertRaisesRegex(ValueError, "multiple specimens"):
                cv.load_cohort(root / "expr", root / "clinic", 8, "standard")

    def test_categories_follow_training_reference(self):
        train = pd.DataFrame({"gender": ["A", "B", "A"]})
        test = pd.DataFrame({"gender": ["B", "C", None]})
        _, design, _ = multi.design_matrices(train, test, ["gender"], ["gender"])
        self.assertEqual(design.iloc[0, 0], 1.0)
        self.assertTrue(design.iloc[1:, 0].isna().all())

    def test_attention_variants_nested_and_multimodal(self):
        stub = SimpleNamespace(DataCollatorForCellClassification=lambda: collate)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"geneformer": stub}):
            root = Path(tmp)
            config = BertConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                                num_attention_heads=2, num_hidden_layers=12)
            BertModel(config, add_pooling_layer=False).save_pretrained(root / "bert")
            rng = np.random.default_rng(42)
            n = 60
            np.savetxt(root / "tokens", rng.integers(1, 32, (8, n)))
            ids = [f"P{i}" for i in range(n)]
            events = np.arange(n) % 2
            days = np.where(events, 300 + np.arange(n), 7305)
            (root / "clinic").write_text("".join(
                f"x\t{event}\t{sid}\t{time}\n" for sid, event, time in zip(ids, events, days)
            ))
            for variant in ("ftpm_v2_4096", "ftpm_cancer_4096"):
                out = root / variant
                with patch.dict(cv.VARIANTS[variant], length=8):
                    cv.run_variant(variant, [
                        "--expr-file", str(root / "tokens"), "--clinic-file", str(root / "clinic"),
                        "--pretrained-model-dir", str(root / "bert"), "--out", str(out),
                        "--epochs", "1", "--geneformer_batch_size", "16",
                        "--freeze_layers", "3,12", "--gradient-accumulation-steps", "1",
                    ])
                oof = pd.read_csv(out / "nested_oof_predictions.csv")
                self.assertEqual(oof.sample_id.nunique(), n)
                self.assertEqual(len(oof), n)
                self.assertFalse((out / "deployment_full_model").exists())
                self.assertEqual(json.loads((out / "provenance.json").read_text())["outer_splits"], 5)
                for fold in range(5):
                    directory = out / f"outer_fold_{fold}"
                    train, test = multi.load_fold_predictions(out, directory)
                    self.assertEqual(train.inner_fold.nunique(), 3)
                    self.assertFalse(set(train.sample_id) & set(test.sample_id))
                    best = cv.select_candidate(pd.read_csv(directory / "tuning_results.csv"))
                    self.assertTrue(test.freeze_layers.eq(best.freeze_layers).all())
                    reference = pd.read_csv(directory / "outer_train_reference_predictions.csv")
                    median = reference.risk_raw.median()
                    np.testing.assert_allclose(test.training_median, median, atol=1e-6)
                    np.testing.assert_array_equal(test.risk_group.eq("High risk"), test.risk_raw > median)

            pd.DataFrame({"Tumor_Sample_Barcode": ids, "event": events, "time": days,
                          "TMB": rng.random(n), "gender": rng.choice(["A", "B"], n),
                          "age_group": rng.choice(["young", "old"], n)}).to_csv(root / "meta.csv", index=False)
            multi.main(["--cancers", "BRCA", "--nested-template", str(out),
                        "--meta-template", str(root / "meta.csv"), "--time-unit", "days",
                        "--penalizer", "0.1", "--out", str(root / "multi")])
            scored = pd.read_csv(root / "multi/predictions/all_heldout_predictions.csv")
            self.assertEqual(set(scored.model), set(multi.MODEL_SPECS))
            self.assertEqual(len(scored), n * len(multi.MODEL_SPECS))
            self.assertFalse(scored.duplicated(["model", "sample_id"]).any())


if __name__ == "__main__":
    unittest.main()
