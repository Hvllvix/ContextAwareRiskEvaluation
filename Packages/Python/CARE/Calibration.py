from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np


CategoryNames = (
    "Harassment",
    "Threat",
    "IdentityAttack",
    "Sexual",
    "Doxxing",
    "SelfHarm",
    "Cyberstalking",
)
SupportedCategoryNames = (
    "Harassment",
    "Threat",
    "IdentityAttack",
    "Sexual",
)


def FitTemperature(
    logits: np.ndarray,
    labels: np.ndarray,
    minimum: float = 0.5,
    maximum: float = 3.0,
    steps: int = 101,
) -> float:
    if minimum <= 0 or maximum < minimum or steps < 2:
        raise ValueError("temperature search bounds must be positive and ordered")
    values = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.float64)
    if values.shape != targets.shape:
        raise ValueError("logits and labels must have matching shapes")
    mask = np.isfinite(targets)
    if not mask.any():
        raise ValueError("temperature cannot be fit without finite validation labels")

    selected_logits = values[mask]
    selected_labels = targets[mask]
    candidates = np.linspace(minimum, maximum, steps)
    losses = []
    for temperature in candidates:
        scaled = selected_logits / temperature
        losses.append(np.mean(np.logaddexp(0.0, scaled) - selected_labels * scaled))
    return float(candidates[int(np.argmin(losses))])


def CalibratedProbabilities(
    outputs: Mapping[str, np.ndarray],
    temperatures: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    temperatures = temperatures or {}
    required = ("Harm", "Categories", "Severity", "Targeted", "Escalation")
    if set(outputs) != set(required):
        raise ValueError(f"outputs must contain exactly: {', '.join(required)}")
    scaled = {}
    for name in required:
        temperature = float(temperatures.get(name, 1.0))
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"{name} temperature must be a finite positive number")
        scaled[name] = np.asarray(outputs[name], dtype=np.float64) / temperature
    if scaled["Severity"].shape[-1] != 3:
        raise ValueError("Severity logits must contain three ordinal thresholds")

    severity_threshold_probabilities = _Sigmoid(scaled["Severity"])
    severity_classes = np.concatenate(
        (
            1.0 - severity_threshold_probabilities[..., :1],
            severity_threshold_probabilities[..., :-1]
            - severity_threshold_probabilities[..., 1:],
            severity_threshold_probabilities[..., -1:],
        ),
        axis=-1,
    )
    severity_classes = np.maximum(severity_classes, 0.0)
    totals = severity_classes.sum(axis=-1, keepdims=True)
    severity_classes = severity_classes / np.maximum(totals, np.finfo(np.float64).eps)

    return {
        "Harm": _Sigmoid(scaled["Harm"]),
        "Categories": _Sigmoid(scaled["Categories"]),
        "SeverityProbabilities": severity_classes,
        "Targeted": _Sigmoid(scaled["Targeted"]),
        "Escalation": _Sigmoid(scaled["Escalation"]),
    }


def _Sigmoid(values: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -values))
