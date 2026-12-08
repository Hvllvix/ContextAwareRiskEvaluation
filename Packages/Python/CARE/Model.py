from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CAREModel(nn.Module):
    """Five-head CARE classifier with one batched encoder invocation."""

    HeadNames = ("Harm", "Categories", "Severity", "Targeted", "Escalation")

    def __init__(self, encoder: nn.Module, category_count: int = 7) -> None:
        super().__init__()
        hidden_size = getattr(encoder.config, "hidden_size", None)
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("encoder.config.hidden_size must be a positive integer")
        if category_count <= 0:
            raise ValueError("category_count must be positive")

        self.Encoder = encoder
        self.CategoryCount = category_count
        self.HarmHead = nn.Linear(hidden_size, 1)
        self.CategoryHead = nn.Linear(hidden_size, category_count)
        self.SeverityScore = nn.Linear(hidden_size, 1)
        self.SeverityBaseThreshold = nn.Parameter(torch.tensor(-1.0))
        self.SeverityThresholdDeltas = nn.Parameter(torch.zeros(2))
        self.TargetHead = nn.Linear(hidden_size, 1)
        self.EscalationHead = nn.Linear(hidden_size, 1)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "answerdotai/ModernBERT-base",
        category_count: int = 7,
        vocabulary_size: int | None = None,
    ) -> CAREModel:
        from transformers import AutoModel

        encoder = AutoModel.from_pretrained(model_name)
        if vocabulary_size is not None:
            if vocabulary_size <= 0:
                raise ValueError("vocabulary_size must be positive")
            encoder.resize_token_embeddings(vocabulary_size)
        return cls(encoder, category_count=category_count)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        marker_positions: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if input_ids.ndim != 3 or attention_mask.shape != input_ids.shape:
            raise ValueError("input_ids and attention_mask must have matching [batch, 5, tokens] shapes")
        if input_ids.shape[1] != len(self.HeadNames):
            raise ValueError(f"the head dimension must contain {len(self.HeadNames)} sequences")

        batch_size, head_count, sequence_length = input_ids.shape
        if marker_positions is None:
            marker_positions = torch.ones(
                (batch_size, head_count), dtype=torch.long, device=input_ids.device
            )
        if marker_positions.shape != (batch_size, head_count):
            raise ValueError("marker_positions must have shape [batch, 5]")

        encoded = self.Encoder(
            input_ids=input_ids.reshape(batch_size * head_count, sequence_length),
            attention_mask=attention_mask.reshape(batch_size * head_count, sequence_length),
        )
        hidden = encoded.last_hidden_state
        flat_positions = marker_positions.reshape(-1)
        row_indices = torch.arange(hidden.shape[0], device=hidden.device)
        pooled = hidden[row_indices, flat_positions].reshape(batch_size, head_count, -1)

        harm = self.HarmHead(pooled[:, 0]).squeeze(-1)
        categories = self.CategoryHead(pooled[:, 1])
        severity_score = self.SeverityScore(pooled[:, 2])
        thresholds = torch.cat(
            (
                self.SeverityBaseThreshold.reshape(1),
                self.SeverityBaseThreshold
                + torch.cumsum(F.softplus(self.SeverityThresholdDeltas) + 1e-4, dim=0),
            )
        )
        severity = severity_score - thresholds.unsqueeze(0)
        targeted = self.TargetHead(pooled[:, 3]).squeeze(-1)
        escalation = self.EscalationHead(pooled[:, 4]).squeeze(-1)
        return {
            "Harm": harm,
            "Categories": categories,
            "Severity": severity,
            "Targeted": targeted,
            "Escalation": escalation,
        }

    def compute_loss(
        self,
        logits: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
        focal_gamma: float = 2.0,
    ) -> dict[str, torch.Tensor]:
        required = set(self.HeadNames)
        missing = required - set(logits)
        if missing:
            raise ValueError(f"missing logits for heads: {sorted(missing)}")
        missing = required - set(labels)
        if missing:
            raise ValueError(f"missing labels for heads: {sorted(missing)}")

        harmonic = self._masked_focal_loss(logits["Harm"], labels["Harm"], focal_gamma)
        categories = self._masked_focal_loss(
            logits["Categories"], labels["Categories"], focal_gamma
        )
        severity_targets = torch.stack(
            [
                labels["Severity"] > threshold
                for threshold in range(logits["Severity"].shape[-1])
            ],
            dim=-1,
        ).to(dtype=logits["Severity"].dtype)
        severity = self._masked_bce_loss(
            logits["Severity"],
            severity_targets,
            torch.isfinite(labels["Severity"]).unsqueeze(-1).expand_as(severity_targets),
        )
        targeted = self._masked_bce_loss(
            logits["Targeted"], labels["Targeted"], torch.isfinite(labels["Targeted"])
        )
        escalation_mask = labels.get("EscalationMask")
        if escalation_mask is None:
            escalation_mask = torch.isfinite(labels["Escalation"])
        escalation = self._masked_bce_loss(
            logits["Escalation"], labels["Escalation"], escalation_mask.bool()
        )

        total = (
            harmonic
            + 0.5 * categories
            + 0.3 * severity
            + 0.3 * targeted
            + 0.2 * escalation
        )
        return {
            "Loss": total,
            "HarmLoss": harmonic,
            "CategoryLoss": categories,
            "SeverityLoss": severity,
            "TargetLoss": targeted,
            "EscalationLoss": escalation,
        }

    @staticmethod
    def _masked_bce_loss(
        logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        mask = mask.bool() & torch.isfinite(targets)
        if not torch.any(mask):
            return logits.sum() * 0.0
        losses = F.binary_cross_entropy_with_logits(
            logits[mask], targets[mask].to(dtype=logits.dtype), reduction="mean"
        )
        return losses

    @classmethod
    def _masked_focal_loss(
        cls, logits: torch.Tensor, targets: torch.Tensor, gamma: float
    ) -> torch.Tensor:
        mask = torch.isfinite(targets)
        if not torch.any(mask):
            return logits.sum() * 0.0
        selected_logits = logits[mask]
        selected_targets = targets[mask].to(dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(
            selected_logits, selected_targets, reduction="none"
        )
        probabilities = torch.sigmoid(selected_logits)
        probability_of_truth = (
            probabilities * selected_targets
            + (1.0 - probabilities) * (1.0 - selected_targets)
        )
        alpha = 0.25 * selected_targets + 0.75 * (1.0 - selected_targets)
        return (alpha * (1.0 - probability_of_truth).pow(gamma) * bce).mean()
