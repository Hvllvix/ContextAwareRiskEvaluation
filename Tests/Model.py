import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Packages" / "Python"))

from CARE.Inference import CARE
from CARE.Model import CAREModel


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=8)
        self.embedding = torch.nn.Embedding(64, 8)

    def forward(self, input_ids, attention_mask):
        hidden = self.embedding(input_ids) * attention_mask.unsqueeze(-1)
        return types.SimpleNamespace(last_hidden_state=hidden)


class FakeTokenizer:
    sep_token = "[SEP]"
    pad_token_id = 0

    def __call__(self, prompts, max_length, **_kwargs):
        self.prompts = getattr(self, "prompts", []) + prompts
        self.calls = getattr(self, "calls", []) + [
            {"prompts": list(prompts), "max_length": max_length}
        ]
        return {
            "input_ids": np.zeros((len(prompts), max_length), dtype=np.int64),
            "attention_mask": np.ones((len(prompts), max_length), dtype=np.int64),
        }


class FakeSession:
    Names = ("Harm", "Categories", "Severity", "Targeted", "Escalation")

    def run(self, _, inputs):
        self.inputs = inputs
        batch_size = inputs["input_ids"].shape[0]
        if inputs["input_ids"].shape[1] != 5:
            raise AssertionError("inference must encode five head prompts")
        return [
            np.zeros(batch_size, dtype=np.float32),
            np.zeros((batch_size, 7), dtype=np.float32),
            np.tile(np.asarray([[1.0, 0.0, -1.0]], dtype=np.float32), (batch_size, 1)),
            np.zeros(batch_size, dtype=np.float32),
            np.zeros(batch_size, dtype=np.float32),
        ]

    def get_outputs(self):
        return [types.SimpleNamespace(name=name) for name in self.Names]


class CAREModelTests(unittest.TestCase):
    def test_forward_and_loss_support_missing_severity_labels(self):
        model = CAREModel(TinyEncoder())
        input_ids = torch.randint(0, 64, (2, 5, 6))
        outputs = model(input_ids, torch.ones_like(input_ids))
        labels = {
            "Harm": torch.tensor([1.0, 0.0]),
            "Categories": torch.zeros((2, 7)),
            "Severity": torch.tensor([0.0, float("nan")]),
            "Targeted": torch.tensor([0.0, 1.0]),
            "Escalation": torch.tensor([0.0, 1.0]),
        }

        losses = model.compute_loss(outputs, labels)
        self.assertEqual(outputs["Severity"].shape, (2, 3))
        self.assertTrue(torch.isfinite(losses["Loss"]))
        losses["Loss"].backward()

    def test_python_inference_matches_output_schema(self):
        tokenizer = FakeTokenizer()
        care = CARE(FakeSession(), tokenizer)
        result = care.Score("sample message")

        self.assertEqual(
            set(result),
            {
                "Harm",
                "Categories",
                "Severity",
                "Targeted",
                "Escalation",
                "Spans",
                "LatencyMs",
                "ModelVersion",
            },
        )
        self.assertEqual(len(result["Categories"]), 7)
        self.assertIsNone(result["Categories"]["Doxxing"])
        self.assertEqual(
            [call["max_length"] for call in tokenizer.calls],
            [256, 512],
        )
        self.assertEqual(len(tokenizer.prompts), 5)

    def test_batch_inference_keeps_head_and_context_shapes(self):
        tokenizer = FakeTokenizer()
        session = FakeSession()
        care = CARE(session, tokenizer)
        results = care.ScoreBatch(["first", "second"], [[], ["prior turn"]])

        self.assertEqual(len(results), 2)
        self.assertEqual(len(tokenizer.prompts), 10)
        self.assertEqual(
            [call["max_length"] for call in tokenizer.calls],
            [256, 512],
        )
        self.assertIn("[ESC] prior turn [SEP] second", tokenizer.calls[1]["prompts"])
        self.assertEqual(session.inputs["input_ids"].shape, (2, 5, 512))


if __name__ == "__main__":
    unittest.main()
