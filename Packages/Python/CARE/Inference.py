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

HeadNames = ("Harm", "Categories", "Severity", "Targeted", "Escalation")


class CARE:
    def __init__(
        self,
        session: Any,
        tokenizer: Any,
        calibration: dict[str, float] | None = None,
        model_version: str = "CARE-Model-v1.0-int8",
        max_message_length: int = 256,
        max_context_length: int = 512,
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
        self.Tokenizer = tokenizer
        self.Calibration = calibration or {}
        self.ModelVersion = model_version
        self.MaxMessageLength = max_message_length
        self.MaxContextLength = max_context_length
        self.SupportedCategories = frozenset(categories)

    @classmethod
    def FromPretrained(cls, identifier: str | Path) -> CARE:
        from huggingface_hub import snapshot_download
        from onnxruntime import InferenceSession
        from transformers import AutoTokenizer

        model_directory = Path(identifier)
        if not model_directory.is_dir():
            model_directory = Path(
                snapshot_download(
                    repo_id=str(identifier),
                    allow_patterns=[
                        "model.onnx",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "special_tokens_map.json",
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
        tokenizer = AutoTokenizer.from_pretrained(str(model_directory), local_files_only=True)
        session = InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        return cls(
            session=session,
            tokenizer=tokenizer,
            calibration=calibration_data["Temperatures"],
            model_version=config["ModelVersion"],
            max_message_length=config.get("MaxMessageLength", 256),
            max_context_length=config.get("MaxContextLength", 512),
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

        separator = self.Tokenizer.sep_token or "[SEP]"
        contexts = [list(context)[-3:] for context in contexts]
        message_prompts = []
        context_prompts = []
        for text, context in zip(texts, contexts):
            context_text = f" {separator} ".join(context + [text])
            message_prompts.extend(
                [
                    f"[HARM] {text}",
                    f"[CAT] {text}",
                    f"[SEV] {text}",
                    f"[TGT] {text}",
                ]
            )
            context_prompts.append(f"[ESC] {context_text}")
        message_encoded = self.Tokenizer(
            message_prompts,
            max_length=self.MaxMessageLength,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )
        context_encoded = self.Tokenizer(
            context_prompts,
            max_length=self.MaxContextLength,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )
        message_ids = message_encoded["input_ids"].astype(np.int64, copy=False)
        message_masks = message_encoded["attention_mask"].astype(np.int64, copy=False)
        context_ids = context_encoded["input_ids"].astype(np.int64, copy=False)
        context_masks = context_encoded["attention_mask"].astype(np.int64, copy=False)
        sequence_length = max(message_ids.shape[1], context_ids.shape[1])
        padding_id = getattr(self.Tokenizer, "pad_token_id", None) or 0
        input_ids = np.full(
            (len(texts), len(HeadNames), sequence_length),
            padding_id,
            dtype=np.int64,
        )
        attention_mask = np.zeros_like(input_ids)
        input_ids[:, :4, : message_ids.shape[1]] = message_ids.reshape(
            len(texts), 4, message_ids.shape[1]
        )
        attention_mask[:, :4, : message_masks.shape[1]] = message_masks.reshape(
            len(texts), 4, message_masks.shape[1]
        )
        input_ids[:, 4, : context_ids.shape[1]] = context_ids
        attention_mask[:, 4, : context_masks.shape[1]] = context_masks
        marker_positions = np.ones((len(texts), len(HeadNames)), dtype=np.int64)
        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "marker_positions": marker_positions,
        }

        started = time.perf_counter()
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
