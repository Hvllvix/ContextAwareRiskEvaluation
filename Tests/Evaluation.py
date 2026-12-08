import runpy
import unittest
from pathlib import Path

import numpy as np


Evaluation = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "Scripts" / "Evaluate-CARE.py"),
    run_name="care_evaluation",
)


class EvaluationMetricTests(unittest.TestCase):
    def test_binary_metrics_ignore_missing_labels_and_report_auc(self):
        metrics = Evaluation["BinaryMetrics"](
            [0.0, 1.0, np.nan, 1.0],
            [0.1, 0.8, 0.9, 0.7],
            threshold=0.5,
        )

        self.assertEqual(metrics["Rows"], 3)
        self.assertEqual(metrics["AUCROC"], 1.0)
        self.assertAlmostEqual(metrics["F1"], 1.0)

    def test_threshold_selection_uses_validation_operating_point(self):
        labels = [0.0, 0.0, 1.0, 1.0]
        probabilities = [0.1, 0.4, 0.6, 0.9]

        review = Evaluation["SelectThreshold"](
            labels, probabilities, "recall", 0.9
        )
        block = Evaluation["SelectThreshold"](
            labels, probabilities, "precision", 0.95
        )

        self.assertEqual(review, 0.6)
        self.assertEqual(block, 0.6)


if __name__ == "__main__":
    unittest.main()
