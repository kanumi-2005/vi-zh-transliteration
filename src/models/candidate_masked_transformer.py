"""Transformer with candidate-constrained output vocabulary."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from data.candidate_set import CandidateSet
from data.vocabulary import Vocabulary
from models.transformer import Transformer


class CandidateMaskedTransformer(nn.Module):
    """Apply lexicon-based candidate constraints to Transformer logits."""

    def __init__(
        self,
        model: Transformer,
        candidate_set: CandidateSet,
        vocab: Vocabulary,
    ) -> None:
        """Initialize the candidate-masked Transformer."""
        super().__init__()

        self.model = model
        self.vocab = vocab

        self.register_buffer(
            "candidate_lookup",
            candidate_set.lookup.clone(),
            persistent=False,
        )

        self.register_buffer(
            "candidate_valid",
            candidate_set.valid.clone(),
            persistent=False,
        )

        if self.candidate_lookup.size(0) != candidate_set.vocab_size:
            raise ValueError("Invalid candidate lookup size.")

        if self.candidate_lookup.shape != self.candidate_valid.shape:
            raise ValueError(
                "candidate_lookup and candidate_valid must have "
                "the same shape."
            )

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
    ) -> torch.Tensor:
        """Generate logits with candidate vocabulary constraints.

        Args:
            src: Source token IDs of shape (batch_size, src_len).
            tgt: Target token IDs of shape (batch_size, tgt_len).

        Returns:
            Masked logits of shape (batch_size, tgt_len, vocab_size).
        """
        logits = self.model(src, tgt)

        batch_size, target_length, vocab_size = logits.shape
        device = logits.device

        # Remove the direction token from the source sequence.
        src_tokens = src[:, 1:]

        # Count source content tokens, excluding EOS and PAD.
        src_lengths = (
            (src_tokens != self.vocab.pad_id)
            & (src_tokens != self.vocab.eos_id)
        ).sum(dim=1)

        # Align source tokens with target prediction positions.
        src_aligned = src_tokens[:, :target_length]

        if src_aligned.size(1) < target_length:
            src_aligned = F.pad(
                src_aligned,
                (0, target_length - src_aligned.size(1)),
                value=self.vocab.pad_id,
            )

        # Retrieve candidates for aligned source tokens.
        candidate_ids = self.candidate_lookup[src_aligned]
        candidate_valid = self.candidate_valid[src_aligned]

        positions = torch.arange(
            target_length,
            device=device,
        ).unsqueeze(0)

        # Identify content and EOS prediction positions.
        content_positions = positions < src_lengths.unsqueeze(1)
        eos_positions = positions >= src_lengths.unsqueeze(1)

        # Check whether source tokens have valid candidates.
        has_candidates = candidate_valid.any(dim=-1)
        restrict_positions = content_positions & has_candidates

        # Build the candidate vocabulary mask.
        candidate_mask = torch.zeros(
            batch_size,
            target_length,
            vocab_size,
            dtype=torch.bool,
            device=device,
        )

        if candidate_ids.size(-1) > 0:
            candidate_mask.scatter_(
                dim=2,
                index=candidate_ids,
                src=candidate_valid,
            )

        # Keep unrestricted vocabulary where no candidates exist.
        mask = torch.where(
            restrict_positions.unsqueeze(-1),
            candidate_mask,
            torch.ones_like(candidate_mask),
        )

        # Allow only EOS at and after the final content position.
        eos_mask = torch.zeros_like(mask)
        eos_mask[:, :, self.vocab.eos_id] = eos_positions

        mask = torch.where(
            eos_positions.unsqueeze(-1),
            eos_mask,
            mask,
        )

        return logits.masked_fill(~mask, float("-inf"))
