from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .Tokenizer import (
    CharacterNgramLimit,
    CharacterVocabularySize,
    WordVocabularySize,
)


class CharacterAwareEncoder(nn.Module):
    def __init__(
        self,
        embedding_size: int = 48,
        character_embedding_size: int = 24,
        hidden_size: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.WordEmbedding = nn.Embedding(
            WordVocabularySize, embedding_size, padding_idx=0
        )
        self.CharacterEmbedding = nn.Embedding(
            CharacterVocabularySize, character_embedding_size, padding_idx=0
        )
        self.InputProjection = nn.Linear(
            embedding_size + character_embedding_size, embedding_size
        )
        self.InputNorm = nn.LayerNorm(embedding_size)
        self.InputDropout = nn.Dropout(dropout)
        self.Recurrent = nn.GRU(
            embedding_size,
            hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.Attention = nn.Linear(hidden_size * 2, 1)
        self.OutputProjection = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size * 2),
            nn.GELU(),
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
        )

    def forward(
        self, word_ids: torch.Tensor, character_ids: torch.Tensor
    ) -> torch.Tensor:
        mask = word_ids.ne(0)
        word_embeddings = self.WordEmbedding(word_ids)
        character_embeddings = self.CharacterEmbedding(character_ids)
        character_mask = character_ids.ne(0).unsqueeze(-1)
        character_sum = (character_embeddings * character_mask).sum(dim=-2)
        character_count = character_mask.sum(dim=-2).clamp_min(1)
        character_mean = character_sum / character_count
        combined = torch.cat((word_embeddings, character_mean), dim=-1)
        embedded = self.InputDropout(
            self.InputNorm(F.gelu(self.InputProjection(combined)))
        )
        recurrent, _ = self.Recurrent(embedded)

        attention_scores = self.Attention(recurrent).squeeze(-1)
        attention_scores = attention_scores.masked_fill(~mask, -1e4)
        attention_weights = torch.softmax(attention_scores, dim=-1)
        attended = torch.sum(recurrent * attention_weights.unsqueeze(-1), dim=1)

        max_pooled = recurrent.masked_fill(~mask.unsqueeze(-1), -1e4).amax(dim=1)
        return self.OutputProjection(torch.cat((attended, max_pooled), dim=-1))


class CAREModel(nn.Module):
    """Compact shared BiGRU with character n-grams and context-aware risk heads."""

    HeadNames = ("Harm", "Categories", "Severity", "Targeted", "Escalation")

    def __init__(self, category_count: int = 7) -> None:
        super().__init__()
        if category_count <= 0:
            raise ValueError("category_count must be positive")

        self.Encoder = CharacterAwareEncoder()
        representation_size = 128
        self.HarmHead = nn.Linear(representation_size, 1)
        self.CategoryHead = nn.Linear(representation_size, category_count)
        self.SeverityScore = nn.Linear(representation_size, 1)
        self.SeverityBaseThreshold = nn.Parameter(torch.tensor(-1.0))
        self.SeverityThresholdDeltas = nn.Parameter(torch.zeros(2))
        self.TargetHead = nn.Linear(representation_size, 1)
        self.EscalationHead = nn.Sequential(
            nn.Linear(representation_size * 3, representation_size),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(representation_size, 1),
        )

    def forward(
        self,
        message_word_ids: torch.Tensor,
        message_character_ids: torch.Tensor,
        context_word_ids: torch.Tensor,
        context_character_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if not torch.jit.is_tracing():
            if (
                message_word_ids.ndim != 2
                or context_word_ids.ndim != 2
                or message_character_ids.ndim != 3
                or context_character_ids.ndim != 3
            ):
                raise ValueError("CARE inputs must have [batch, sequence, features] shapes")
            batch_size = message_word_ids.shape[0]
            if context_word_ids.shape[0] != batch_size:
                raise ValueError("message and context batches must have equal sizes")
            if (
                message_character_ids.shape[:2] != message_word_ids.shape
                or context_character_ids.shape[:2] != context_word_ids.shape
            ):
                raise ValueError("character n-grams must align with their token sequences")
            if (
                message_character_ids.shape[-1] != CharacterNgramLimit
                or context_character_ids.shape[-1] != CharacterNgramLimit
            ):
                raise ValueError("character n-gram inputs have an invalid feature count")

        batch_size = message_word_ids.shape[0]
        sequence_length = max(message_word_ids.shape[1], context_word_ids.shape[1])
        message_word_ids = F.pad(
            message_word_ids, (0, sequence_length - message_word_ids.shape[1])
        )
        context_word_ids = F.pad(
            context_word_ids, (0, sequence_length - context_word_ids.shape[1])
        )
        message_character_ids = F.pad(
            message_character_ids,
            (0, 0, 0, sequence_length - message_character_ids.shape[1]),
        )
        context_character_ids = F.pad(
            context_character_ids,
            (0, 0, 0, sequence_length - context_character_ids.shape[1]),
        )
        all_word_ids = torch.cat((message_word_ids, context_word_ids), dim=0)
        all_character_ids = torch.cat(
            (message_character_ids, context_character_ids), dim=0
        )
        all_representations = self.Encoder(all_word_ids, all_character_ids)
        message = all_representations[:batch_size]
        context = all_representations[batch_size:]

        thresholds = torch.cat(
            (
                self.SeverityBaseThreshold.reshape(1),
                self.SeverityBaseThreshold
                + torch.cumsum(F.softplus(self.SeverityThresholdDeltas) + 1e-4, dim=0),
            )
        )
        severity = self.SeverityScore(message) - thresholds.unsqueeze(0)
        escalation_features = torch.cat(
            (message, context, context - message), dim=-1
        )
        return {
            "Harm": self.HarmHead(message).squeeze(-1),
            "Categories": self.CategoryHead(message),
            "Severity": severity,
            "Targeted": self.TargetHead(message).squeeze(-1),
            "Escalation": self.EscalationHead(escalation_features).squeeze(-1),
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
        return F.binary_cross_entropy_with_logits(
            logits[mask], targets[mask].to(dtype=logits.dtype), reduction="mean"
        )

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
