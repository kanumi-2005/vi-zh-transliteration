"""Loss functions for candidate-constrained sequence modeling."""

import torch
import torch.nn as nn


class CandidateCrossEntropyLoss(nn.Module):
    """Cross-entropy loss with candidate-aware label smoothing."""

    def __init__(
        self,
        label_smoothing: float = 0.0,
        ignore_index: int = -100,
    ) -> None:
        """Initialize the loss function."""
        super().__init__()

        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError(
                "label_smoothing must be in [0.0, 1.0)."
            )

        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute summed loss and number of valid tokens."""
        vocab_size = logits.size(-1)

        logits = logits.reshape(-1, vocab_size).float()
        targets = targets.reshape(-1)

        # Ignore padding positions.
        valid_positions = targets != self.ignore_index

        logits = logits[valid_positions]
        targets = targets[valid_positions]

        num_tokens = targets.numel()

        if num_tokens == 0:
            raise ValueError("Batch contains no valid target tokens.")

        # Identify valid candidates.
        candidate_valid = torch.isfinite(logits)
        candidate_counts = candidate_valid.sum(dim=-1)

        if (candidate_counts == 0).any():
            raise ValueError("No valid candidates found.")

        # Compute log probabilities over valid candidates.
        log_probs = torch.log_softmax(logits, dim=-1)

        target_log_probs = log_probs.gather(
            dim=-1,
            index=targets.unsqueeze(-1),
        ).squeeze(-1)

        if not torch.isfinite(target_log_probs).all():
            raise ValueError("Invalid target log probabilities.")

        nll_loss = -target_log_probs

        # Candidate-aware label smoothing.
        if self.label_smoothing > 0:
            smooth_log_probs = log_probs.masked_fill(
                ~candidate_valid,
                0.0,
            )

            smooth_loss = (
                -smooth_log_probs.sum(dim=-1)
                / candidate_counts
            )

            loss = (
                (1.0 - self.label_smoothing) * nll_loss
                + self.label_smoothing * smooth_loss
            )
        else:
            loss = nll_loss

        return loss.sum(), torch.tensor(
            num_tokens,
            device=targets.device,
        )
