"""Numerical checks for the Python survival ROC plot."""

import importlib.util
from pathlib import Path
import sys
import json
import tempfile
import unittest

import numpy as np
import pandas as pd


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    "plot_nested_python_figures", SCRIPTS / "plot_nested_python_figures.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class WeightedSurvivalRocTests(unittest.TestCase):
    def test_area_matches_weighted_case_control_concordance(self):
        time = np.array([1, 2, 1, 7, 8, 9], dtype=float)
        event = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
        risk = np.array([0.8, 0.4, 1.5, 0.4, 0.6, 0.2])
        ipcw = np.array([1.2, 2.5, 0, 0, 4, 0])
        cases = (time <= 3) & event
        controls = time > 3
        differences = risk[cases, None] - risk[controls][None, :]
        pairwise = np.sum(
            ((differences > 0) + 0.5 * (differences == 0)) * ipcw[cases, None]
        ) / (ipcw[cases].sum() * controls.sum())
        _, _, area = MODULE.weighted_roc(time, event, risk, ipcw, 3)
        self.assertAlmostEqual(area, pairwise, places=12)

    def test_censored_before_horizon_does_not_become_a_control(self):
        # A high-risk censored observation before t must not lower the AUC.
        _, _, area = MODULE.weighted_roc(
            np.array([1, 1.5, 8]), np.array([1, 0, 0]),
            np.array([0.8, 10, 0.2]), np.array([1.5, 0, 0]), 3,
        )
        self.assertAlmostEqual(area, 1.0)

    def test_no_controls_is_unavailable_not_zero(self):
        with self.assertRaisesRegex(ValueError, "no cases or no controls"):
            MODULE.weighted_roc(
                np.array([1, 2]), np.array([1, 1]),
                np.array([0.8, 0.2]), np.ones(2), 3,
            )


class TuningExtensionTests(unittest.TestCase):
    def make_run(self, root, layers, epochs=30):
        root.mkdir()
        (root / "run_config.json").write_text(json.dumps({"signature": {
            "seed": 42, "epochs": epochs, "freeze_layers_grid": layers,
        }}))
        pd.DataFrame({"sample_id": ["A", "B"], "outer_fold": [0, 1],
                      "event": [1, 0], "time_days": [10, 20]}).to_csv(
            root / "nested_oof_predictions.csv", index=False)
        pd.DataFrame({"outer_fold": [0, 1], "batch_size": [4, 4],
                      "freeze_layers": [layers[0], layers[0]]}).to_csv(
            root / "selected_hyperparameters.csv", index=False)
        for fold in (0, 1):
            outer = root / f"outer_fold_{fold}"
            outer.mkdir()
            pd.DataFrame([dict(outer_fold=fold, batch_size=batch, freeze_layers=layer,
                               candidate=f"bs{batch}_freeze{layer}",
                               mean_inner_auc=0.5 + 0.02 * layer + 0.001 * batch)
                          for batch in (4, 16) for layer in layers]).to_csv(
                outer / "tuning_results.csv", index=False)

    def test_extension_rejects_changed_training_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root / "old", [0, 2])
            self.make_run(root / "new", [3], epochs=10)
            with self.assertRaisesRegex(ValueError, "epochs"):
                MODULE.validate_tuning_extension(root / "old", root / "new")

    def test_extension_reselects_for_display_without_overwriting_old_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root / "old", [0, 2])
            self.make_run(root / "new", [3])
            out = root / "figures"
            out.mkdir()
            before = (root / "old" / "selected_hyperparameters.csv").read_bytes()
            MODULE.plot_heatmap(root / "old", out, [root / "new"])
            summary = pd.read_csv(out / "Figure2d_batch_layer_summary.csv")
            selected = pd.read_csv(out / "expanded_grid_inner_selections_NOT_updated_OOF.csv")
            self.assertEqual(set(summary.freeze_layers), {0, 2, 3})
            self.assertEqual(set(selected.freeze_layers), {3})
            self.assertEqual(int(summary.selected_count.sum()), 2)
            self.assertEqual(before, (root / "old" / "selected_hyperparameters.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
