import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "merge_nested_grid_results.py"


class MergeNestedGridResultsTests(unittest.TestCase):
    def make_run(self, root: Path, layers: list[int], scores: dict, risks: dict) -> None:
        root.mkdir()
        signature = {
            "seed": 42,
            "epochs": 30,
            "batch_sizes": [2, 4],
            "freeze_layers_grid": layers,
            "candidate_seed_policy": "same within fold",
        }
        (root / "run_config.json").write_text(json.dumps({"signature": signature}))
        selected_rows, metric_rows, prediction_rows = [], [], []
        for fold in (0, 1):
            outer = root / f"outer_fold_{fold}"
            outer.mkdir()
            tuning_rows = []
            for batch in (2, 4):
                for layer in layers:
                    score = scores[(fold, batch, layer)]
                    candidate = f"bs{batch}_freeze{layer}"
                    tuning_rows.append({
                        "outer_fold": fold,
                        "candidate": candidate,
                        "batch_size": batch,
                        "freeze_layers": layer,
                        "mean_inner_auc": score,
                    })
                    candidate_dir = outer / "candidates" / candidate
                    candidate_dir.mkdir(parents=True)
                    pd.DataFrame({"AUC_3.0yr": [score], "AUC_5.0yr": [score]}).to_csv(
                        candidate_dir / "inner_fold_metrics.csv", index=False
                    )
                    pd.DataFrame({"sample_id": [f"inner-{fold}"]}).to_csv(
                        candidate_dir / "inner_oof_predictions.csv", index=False
                    )
            tuning = pd.DataFrame(tuning_rows)
            tuning.to_csv(outer / "tuning_results.csv", index=False)
            winner = tuning.sort_values(
                ["mean_inner_auc", "freeze_layers", "batch_size"],
                ascending=[False, True, True],
            ).iloc[0]
            batch, layer = int(winner.batch_size), int(winner.freeze_layers)
            pd.DataFrame({
                "sample_id": [f"P{1-fold}"], "outer_fold": [fold], "inner_fold": [0],
                "batch_size": [batch], "freeze_layers": [layer],
                "risk_scaled": [risks[(fold, layer)] + 0.5],
            }).to_csv(outer / "selected_inner_oof_predictions.csv", index=False)
            selected_rows.append({"outer_fold": fold, "batch_size": batch, "freeze_layers": layer})
            metric_rows.append({
                "outer_fold": fold,
                "n_train": 2,
                "n_test": 1,
                "batch_size": batch,
                "freeze_layers": layer,
                "c_index": 0.55 + 0.1 * fold + 0.01 * layer,
                "AUC_3.0yr": 0.56 + 0.1 * fold + 0.01 * layer,
            })
            prediction_rows.append({
                "sample_id": f"P{fold}",
                "row_index": fold,
                "outer_fold": fold,
                "risk_scaled": risks[(fold, layer)],
                "risk_group": "High risk" if risks[(fold, layer)] > 0 else "Low risk",
                "event": fold,
                "time_days": 100 + fold,
                "batch_size": batch,
                "freeze_layers": layer,
            })
        pd.DataFrame(selected_rows).to_csv(root / "selected_hyperparameters.csv", index=False)
        pd.DataFrame(metric_rows).to_csv(root / "outer_fold_metrics.csv", index=False)
        pd.DataFrame(prediction_rows).to_csv(root / "nested_oof_predictions.csv", index=False)

    def test_merge_reselects_one_fold_and_reuses_correct_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            base_scores = {
                (fold, batch, layer): 0.50 + 0.01 * layer + 0.001 * batch
                for fold in (0, 1) for batch in (2, 4) for layer in (0, 2)
            }
            odd_scores = {
                (fold, batch, layer): 0.40 + 0.01 * layer + 0.001 * batch
                for fold in (0, 1) for batch in (2, 4) for layer in (1, 3)
            }
            # The added grid wins only outer fold 1 at bs4/freeze3.
            odd_scores[(1, 4, 3)] = 0.70
            base_risks = {(fold, layer): 1.0 + fold for fold in (0, 1) for layer in (0, 2)}
            odd_risks = {(fold, layer): 10.0 + fold for fold in (0, 1) for layer in (1, 3)}
            base, odd, output = parent / "base", parent / "odd", parent / "merged"
            self.make_run(base, [0, 2], base_scores, base_risks)
            self.make_run(odd, [1, 3], odd_scores, odd_risks)
            subprocess.run(
                [sys.executable, str(SCRIPT), "--source-result-dir", str(base),
                 "--source-result-dir", str(odd), "--out", str(output)],
                check=True, capture_output=True, text=True,
            )
            selected = pd.read_csv(output / "selected_hyperparameters.csv")
            self.assertEqual(selected.freeze_layers.tolist(), [2, 3])
            predictions = pd.read_csv(output / "nested_oof_predictions.csv")
            self.assertEqual(predictions.risk_scaled.tolist(), [1.0, 11.0])
            train = pd.read_csv(output / "outer_fold_1/selected_inner_oof_predictions.csv")
            test = pd.read_csv(output / "outer_fold_1/outer_test_predictions.csv")
            self.assertEqual(train.risk_scaled.tolist(), [11.5])
            self.assertEqual(test.risk_scaled.tolist(), [11.0])
            self.assertFalse(set(train.sample_id) & set(test.sample_id))
            self.assertEqual(len(predictions), predictions.sample_id.nunique())
            tuning = pd.read_csv(output / "outer_fold_1" / "tuning_results.csv")
            self.assertEqual(set(tuning.freeze_layers), {0, 1, 2, 3})
            manifest = json.loads((output / "merge_manifest.json").read_text())
            self.assertEqual(manifest["freeze_layers_grid"], [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
