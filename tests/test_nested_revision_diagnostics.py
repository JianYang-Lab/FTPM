import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_nested_revision_diagnostics.py"
SPEC = importlib.util.spec_from_file_location("plot_nested_revision_diagnostics", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

COLLECT_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "collect_nested_method_metrics.py"
)
COLLECT_SPEC = importlib.util.spec_from_file_location(
    "collect_nested_method_metrics", COLLECT_SCRIPT
)
COLLECT_MODULE = importlib.util.module_from_spec(COLLECT_SPEC)
assert COLLECT_SPEC.loader is not None
COLLECT_SPEC.loader.exec_module(COLLECT_MODULE)


class NestedRevisionDiagnosticsTests(unittest.TestCase):
    def test_outer_performance_reads_requested_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame(
                {
                    "outer_fold": [0, 1],
                    "c_index": [0.55, 0.60],
                    "AUC_1.0yr": [0.58, 0.62],
                    "AUC_3.0yr": [0.56, 0.64],
                }
            ).to_csv(root / "outer_fold_metrics.csv", index=False)
            table, columns, labels = MODULE.read_outer_performance(
                root, [1.0, 3.0]
            )
            self.assertEqual(columns, ["c_index", "AUC_1.0yr", "AUC_3.0yr"])
            self.assertEqual(labels, ["C-index", "AUC\n1 y", "AUC\n3 y"])
            self.assertEqual(len(table), 2)

    def test_method_metrics_accept_wide_outer_fold_table(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "methods.csv"
            pd.DataFrame(
                {
                    "method": ["FTPM", "FTPM"],
                    "outer_fold": [0, 1],
                    "AUC_1.0yr": [0.60, 0.70],
                    "AUC_3.0yr": [0.55, 0.65],
                }
            ).to_csv(path, index=False)
            result = MODULE.read_method_metrics(path, [1.0, 3.0])
            self.assertEqual(len(result), 4)
            self.assertEqual(set(result["horizon_years"]), {1.0, 3.0})

    def test_tuning_table_uses_candidate_inner_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for fold in (0, 1):
                outer = root / f"outer_fold_{fold}"
                rows = []
                for batch, score in ((4, 0.60), (8, 0.65)):
                    candidate = f"bs{batch}_freeze0"
                    rows.append(
                        {
                            "outer_fold": fold,
                            "candidate": candidate,
                            "batch_size": batch,
                            "freeze_layers": 0,
                            "mean_inner_auc": score,
                        }
                    )
                    candidate_dir = outer / "candidates" / candidate
                    candidate_dir.mkdir(parents=True)
                    pd.DataFrame(
                        {
                            "AUC_3.0yr": [score - 0.01, score + 0.01],
                            "AUC_5.0yr": [score - 0.02, score + 0.02],
                        }
                    ).to_csv(candidate_dir / "inner_fold_metrics.csv", index=False)
                pd.DataFrame(rows).to_csv(outer / "tuning_results.csv", index=False)
            long, summary = MODULE.tuning_long_table(
                root, "batch_size", [3.0, 5.0]
            )
            self.assertEqual(len(long), 8)
            self.assertEqual(set(summary["batch_size"]), {4.0, 8.0})
            self.assertEqual(set(summary["horizon_years"]), {3.0, 5.0})

    def test_collect_method_metrics_requires_matching_outer_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = []
            for label in ("FTPM", "SVM"):
                run = root / label
                run.mkdir()
                pd.DataFrame(
                    {
                        "outer_fold": [0, 1],
                        "c_index": [0.55, 0.60],
                        "AUC_1.0yr": [0.58, 0.62],
                    }
                ).to_csv(run / "outer_fold_metrics.csv", index=False)
                runs.append((label, run))
            result = COLLECT_MODULE.collect(runs)
            self.assertEqual(set(result["method"]), {"FTPM", "SVM"})
            self.assertEqual(len(result), 4)


if __name__ == "__main__":
    unittest.main()
