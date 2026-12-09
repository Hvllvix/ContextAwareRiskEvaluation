from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .Calibration import (
    CalibratedProbabilities,
    CategoryNames,
    SupportedCategoryNames,
)
from .Tokenizer import PadFeatures, Tokenize, TokenizeContext

HeadNames = ("Harm", "Categories", "Severity", "Targeted", "Escalation")


class CARE:
    def __init__(
        self,
        session: Any,
        calibration: dict[str, float] | None = None,
        model_version: str = "CARE-Model-v2.0-char-gru-fp32",
        max_message_length: int = 128,
        max_context_length: int = 256,
        supported_categories: Sequence[str] | None = None,
    ) -> None:
        if max_message_length <= 0 or max_context_length < max_message_length:
            raise ValueError("context length must be at least the positive message length")
        categories = (
            SupportedCategoryNames
            if supported_categories is None
            else tuple(supported_categories)
        )
        unknown_categories = set(categories) - set(CategoryNames)
        if unknown_categories:
            raise ValueError(f"unknown supported categories: {sorted(unknown_categories)}")
        self.Session = session
        self.Calibration = calibration or {}
        self.ModelVersion = model_version
        self.MaxMessageLength = max_message_length
        self.MaxContextLength = max_context_length
        self.SupportedCategories = frozenset(categories)

    @classmethod
    def FromPretrained(cls, identifier: str | Path) -> CARE:
        from huggingface_hub import snapshot_download
        from onnxruntime import InferenceSession

        model_directory = Path(identifier)
        if not model_directory.is_dir():
            model_directory = Path(
                snapshot_download(
                    repo_id=str(identifier),
                    allow_patterns=[
                        "model.onnx",
                        "Calibration.json",
                        "Model-Config.json",
                    ],
                )
            )

        model_path = model_directory / "model.onnx"
        calibration_path = model_directory / "Calibration.json"
        config_path = model_directory / "Model-Config.json"
        required_paths = (model_path, calibration_path, config_path)
        missing = [str(path) for path in required_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"model repository is missing required files: {missing}")

        config = json.loads(config_path.read_text(encoding="utf-8"))
        calibration_data = json.loads(calibration_path.read_text(encoding="utf-8"))
        session = InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        return cls(
            session=session,
            calibration=calibration_data["Temperatures"],
            model_version=config["ModelVersion"],
            max_message_length=config.get("MaxMessageLength", 128),
            max_context_length=config.get("MaxContextLength", 256),
            supported_categories=config.get(
                "SupportedCategories", SupportedCategoryNames
            ),
        )

    def Score(self, text: str, context: Sequence[str] | None = None) -> dict[str, Any]:
        return self.ScoreBatch([text], [context or []])[0]

    def ScoreBatch(
        self,
        texts: Sequence[str],
        contexts: Sequence[Sequence[str]] | None = None,
    ) -> list[dict[str, Any]]:
        if not texts:
            raise ValueError("texts must contain at least one message")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("texts must contain only non-empty strings")
        if contexts is None:
            contexts = [[] for _ in texts]
        if len(contexts) != len(texts):
            raise ValueError("contexts and texts must contain the same number of items")
        if any(
            not isinstance(context, Sequence)
            or isinstance(context, str)
            or any(not isinstance(turn, str) for turn in context)
            for context in contexts
        ):
            raise TypeError("each context must be a sequence of strings")

        started = time.perf_counter()
        contexts = [list(context)[-3:] for context in contexts]
        message_features = [
            Tokenize(text, self.MaxMessageLength) for text in texts
        ]
        context_features = [
            TokenizeContext(context, text, self.MaxContextLength)
            for text, context in zip(texts, contexts)
        ]
        message_words, message_characters = PadFeatures(
            message_features, self.MaxMessageLength
        )
        context_words, context_characters = PadFeatures(
            context_features, self.MaxContextLength
        )
        inputs = {
            "message_word_ids": np.asarray(message_words, dtype=np.int64),
            "message_character_ids": np.asarray(message_characters, dtype=np.int64),
            "context_word_ids": np.asarray(context_words, dtype=np.int64),
            "context_character_ids": np.asarray(context_characters, dtype=np.int64),
        }

        outputs = self.Session.run(None, inputs)
        elapsed_ms = (time.perf_counter() - started) * 1000
        output_names = [output.name for output in self.Session.get_outputs()]
        tensors = {
            name: self._head_array(name, value)
            for name, value in zip(output_names, outputs)
        }
        probabilities = CalibratedProbabilities(tensors, self.Calibration)
        return [
            self._BuildResult(probabilities, index, elapsed_ms / len(texts))
            for index in range(len(texts))
        ]

    def _BuildResult(self, probabilities, index, latency_ms):
        severity_probabilities = probabilities["SeverityProbabilities"][index]
        severity = int(severity_probabilities.argmax())
        category_probabilities = probabilities["Categories"][index]
        return {
            "Harm": float(probabilities["Harm"][index]),
            "Categories": {
                name: (
                    float(category_probabilities[category_index])
                    if name in self.SupportedCategories
                    else None
                )
                for category_index, name in enumerate(CategoryNames)
            },
            "Severity": severity,
            "Targeted": float(probabilities["Targeted"][index]),
            "Escalation": float(probabilities["Escalation"][index]),
            "Spans": [],
            "LatencyMs": round(latency_ms, 2),
            "ModelVersion": self.ModelVersion,
        }

    def ScoreConversation(self, turns: Sequence[str]) -> dict[str, Any]:
        if not turns or any(not isinstance(turn, str) or not turn.strip() for turn in turns):
            raise ValueError("turns must contain non-empty strings")
        results = []
        for index, turn in enumerate(turns):
            results.append(self.Score(turn, context=turns[max(0, index - 3) : index]))
        cumulative_risk = []
        running_max = 0.0
        for result in results:
            running_max = max(running_max, result["Harm"])
            cumulative_risk.append(running_max)
        return {
            "Turns": results,
            "HarmCurve": [result["Harm"] for result in results],
            "EscalationCurve": [result["Escalation"] for result in results],
            "CumulativeRisk": cumulative_risk,
            "ModelVersion": self.ModelVersion,
        }

    @staticmethod
    def _head_array(name: str, value: np.ndarray) -> np.ndarray:
        if name not in ("Harm", "Categories", "Severity", "Targeted", "Escalation"):
            raise ValueError(f"unexpected model output: {name}")
        return np.asarray(value)
