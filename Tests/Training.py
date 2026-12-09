import runpy
import unittest
from pathlib import Path

import numpy as np


Training = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "Scripts" / "Train-CARE.py"),
    run_name="care_training",
)


class TrainingMetricTests(unittest.TestCase):
    def test_macro_auc_binarizes_fractional_labels_at_half(self):
        prediction = np.asarray([0.0, 1.0, 2.0, -1.0])
        target = np.asarray([0.2, 0.8, 0.5, 0.4])
        outputs = {
            "Harm": prediction,
            "Categories": np.tile(prediction[:, None], (1, 7)),
            "Severity": np.zeros((4, 3)),
            "Targeted": prediction,
            "Escalation": prediction,
        }
        labels = {
            "Harm": target,
            "Categories": np.tile(target[:, None], (1, 7)),
            "Severity": np.zeros(4),
            "Targeted": target,
            "Escalation": target,
        }

        self.assertEqual(Training["MacroAUC"](outputs, labels), 1.0)


if __name__ == "__main__":
    unittest.main()
