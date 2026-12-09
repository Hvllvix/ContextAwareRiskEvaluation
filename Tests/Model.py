import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Packages" / "Python"))

from CARE.Inference import CARE
from CARE.Model import CAREModel
from CARE.Tokenizer import (
    CharacterNgramLimit,
    CharacterVocabularySize,
    HashBucket,
    Tokenize,
    TokenizeContext,
    TurnSeparatorId,
    WordVocabularySize,
)

class FakeSession:
    Names = ("Harm", "Categories", "Severity", "Targeted", "Escalation")

    def run(self, _, inputs):
        self.inputs = inputs
        batch_size = inputs["message_word_ids"].shape[0]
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
    @classmethod
    def setUpClass(cls):
        cls.OriginalTorchThreads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.OriginalTorchThreads)

    def test_hash_tokenization_is_deterministic_and_character_aware(self):
        word_ids, character_ids = Tokenize("HÄRM!", 8)
        self.assertEqual(len(word_ids), 1)
        self.assertEqual(len(character_ids), 1)
        self.assertEqual(word_ids, [28115])
        self.assertEqual(
            character_ids[0],
            [
                44745,
                59746,
                3790,
                48500,
                32642,
                17699,
                52375,
                57031,
                28389,
                23878,
                47459,
                800,
            ],
        )
        self.assertTrue(all(0 < value < CharacterVocabularySize for value in character_ids[0]))
        self.assertLessEqual(len(character_ids[0]), CharacterNgramLimit)

    def test_context_tokenization_keeps_turn_boundaries_and_current_message(self):
        word_ids, character_ids = TokenizeContext(["earlier"], "current", 8)
        self.assertIn(TurnSeparatorId, word_ids)
        self.assertEqual(len(word_ids), len(character_ids))
        self.assertEqual(word_ids[-1], HashBucket("current", WordVocabularySize - 1))

    def test_forward_and_loss_support_missing_labels(self):
        model = CAREModel()
        message_words = torch.randint(1, 100, (2, 8))
        message_characters = torch.randint(
            0, 100, (2, 8, CharacterNgramLimit)
        )
        context_words = torch.randint(1, 100, (2, 12))
        context_characters = torch.randint(
            0, 100, (2, 12, CharacterNgramLimit)
        )
        outputs = model(
            message_words,
            message_characters,
            context_words,
            context_characters,
        )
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

    def test_python_inference_preserves_schema_and_context_features(self):
        session = FakeSession()
        care = CARE(session)
        result = care.Score("sample message", context=["prior turn"])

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
        self.assertEqual(session.inputs["message_word_ids"].shape, (1, 128))
        self.assertEqual(
            session.inputs["message_character_ids"].shape, (1, 128, 16)
        )
        self.assertEqual(session.inputs["context_word_ids"].shape, (1, 256))
        self.assertEqual(
            session.inputs["context_character_ids"].shape, (1, 256, 16)
        )
        self.assertIn(TurnSeparatorId, session.inputs["context_word_ids"])

    def test_batch_inference_builds_aligned_message_and_context_batches(self):
        session = FakeSession()
        care = CARE(session)
        results = care.ScoreBatch(["first", "second"], [[], ["prior turn"]])

        self.assertEqual(len(results), 2)
        self.assertEqual(session.inputs["message_word_ids"].shape, (2, 128))
        self.assertEqual(session.inputs["context_word_ids"].shape, (2, 256))
        self.assertEqual(
            session.inputs["context_character_ids"].shape, (2, 256, 16)
        )


if __name__ == "__main__":
    unittest.main()
