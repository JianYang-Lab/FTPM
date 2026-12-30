import importlib.machinery
import importlib.util
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

import pandas as pd


if importlib.util.find_spec("lifelines") is None:
    root = types.ModuleType("lifelines")
    plotting = types.ModuleType("lifelines.plotting")
    statistics = types.ModuleType("lifelines.statistics")
    root.__spec__ = importlib.machinery.ModuleSpec("lifelines", loader=None)
    plotting.__spec__ = importlib.machinery.ModuleSpec(
        "lifelines.plotting", loader=None
    )
    statistics.__spec__ = importlib.machinery.ModuleSpec(
        "lifelines.statistics", loader=None
    )
    root.KaplanMeierFitter = object
    plotting.add_at_risk_counts = lambda *args, **kwargs: None
    statistics.logrank_test = lambda *args, **kwargs: None
    sys.modules["lifelines"] = root
    sys.modules["lifelines.plotting"] = plotting
    sys.modules["lifelines.statistics"] = statistics


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "plot_nested_oof_km.py"
SPEC = importlib.util.spec_from_file_location("nested_km_test_target", MODULE_PATH)
TARGET = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = TARGET
SPEC.loader.exec_module(TARGET)


class FoldStratifiedLogrankTests(unittest.TestCase):
    def test_two_identical_strata(self):
        predictions = pd.DataFrame(
            {
                "outer_fold": [0, 0, 1, 1],
                "time_days": [1.0, 2.0, 1.0, 2.0],
                "event": [1, 0, 1, 0],
                "risk_group": [
                    "High risk",
                    "Low risk",
                    "High risk",
                    "Low risk",
                ],
            }
        )
        result = TARGET.fold_stratified_logrank(predictions)
        self.assertAlmostEqual(result["observed_minus_expected"], 1.0)
        self.assertAlmostEqual(result["variance"], 0.5)
        self.assertAlmostEqual(result["chi_square"], 2.0)
        self.assertAlmostEqual(
            result["p_value"], math.erfc(math.sqrt(2.0 / 2.0))
        )

    def test_fixed_batch_tuning_plot_accepts_pandas_series(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for outer_fold in range(2):
                fold_dir = root / f"outer_fold_{outer_fold}"
                fold_dir.mkdir()
                pd.DataFrame(
                    {
                        "outer_fold": [outer_fold] * 3,
                        "batch_size": [16] * 3,
                        "freeze_layers": [0, 1, 2],
                        "mean_inner_auc": [0.50, 0.52, 0.51],
                    }
                ).to_csv(fold_dir / "tuning_results.csv", index=False)
            output = root / "tuning.pdf"
            TARGET.plot_tuning_heatmap(root, output)
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
