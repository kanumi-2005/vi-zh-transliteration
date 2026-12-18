"""Beam search decoding."""

import torch
import torch.nn.functional as F
from torch import nn


def _length_normalize(
    log_prob: float,
    length: int,
    length_penalty: float,
) -> float:
    """Apply GNMT-style length normalization."""
    if length_penalty == 0:
        return log_prob

    penalty = ((5.0 + length) / 6.0) ** length_penalty
    return log_prob / penalty


@torch.inference_mode()
def beam_search(
    model: nn.Module,
    src: torch.Tensor,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    beam_size: int = 3,
    max_length: int = 256,
    length_penalty: float = 0.6,
    forbidden_ids: list[int] | None = None,
) -> torch.Tensor:
    """Generate a target sequence using beam search.

    Args:
        model: Encoder-decoder model.
        src: Source sequence with shape (1, src_len).
        bos_id: Beginning-of-sequence token ID.
        eos_id: End-of-sequence token ID.
        pad_id: Padding token ID.
        beam_size: Number of hypotheses retained at each step.
        max_length: Maximum generated sequence length, including BOS.
        length_penalty: GNMT length penalty coefficient.
        forbidden_ids: Token IDs excluded from generation.

    Returns:
        Generated sequence with shape (1, seq_len), including BOS.
    """
    if src.ndim != 2 or src.size(0) != 1:
        raise ValueError(
            "Beam search expects src with shape (1, src_len)."
        )

    if beam_size < 1:
        raise ValueError("beam_size must be positive.")

    if max_length < 1:
        raise ValueError("max_length must be positive.")

    if length_penalty < 0:
        raise ValueError("length_penalty must be non-negative.")

    if src.size(1) == 0:
        raise ValueError("Source sequence must not be empty.")

    forbidden_ids = set(forbidden_ids or [])
    forbidden_ids.update({bos_id, pad_id})
    forbidden_ids.discard(eos_id)

    # Hypothesis: (sequence, cumulative log-probability).
    active_beams: list[tuple[torch.Tensor, float]] = [
        (
            torch.tensor(
                [[bos_id]],
                dtype=torch.long,
                device=src.device,
            ),
            0.0,
        )
    ]

    completed_beams: list[tuple[torch.Tensor, float]] = []

    for _ in range(max_length - 1):
        candidates: list[tuple[torch.Tensor, float]] = []

        for sequence, log_prob in active_beams:
            logits = model(src, sequence)
            next_token_logits = logits[:, -1, :].clone()

            vocab_size = next_token_logits.size(-1)

            for token_id in forbidden_ids:
                if 0 <= token_id < vocab_size:
                    next_token_logits[:, token_id] = float("-inf")

            log_probs = F.log_softmax(next_token_logits, dim=-1)

            top_log_probs, top_ids = torch.topk(
                log_probs[0],
                k=min(beam_size, vocab_size),
            )

            for token_log_prob, token_id in zip(
                top_log_probs,
                top_ids,
            ):
                if not torch.isfinite(token_log_prob):
                    continue

                token_id = token_id.item()

                next_sequence = torch.cat(
                    [sequence, torch.tensor(
                        [[token_id]],
                        dtype=torch.long,
                        device=src.device,
                    )],
                    dim=1,
                )

                next_log_prob = log_prob + token_log_prob.item()

                hypothesis = (next_sequence, next_log_prob)

                if token_id == eos_id:
                    completed_beams.append(hypothesis)
                else:
                    candidates.append(hypothesis)

        candidates.sort(
            key=lambda hypothesis: _length_normalize(
                log_prob=hypothesis[1],
                length=hypothesis[0].size(1) - 1,
                length_penalty=length_penalty,
            ),
            reverse=True,
        )

        active_beams = candidates[:beam_size]

        if not active_beams:
            break

    beams = completed_beams + active_beams

    if not beams:
        raise RuntimeError(
            "Beam search failed to generate a valid hypothesis."
        )

    best_sequence, _ = max(
        beams,
        key=lambda hypothesis: _length_normalize(
            log_prob=hypothesis[1],
            length=hypothesis[0].size(1) - 1,
            length_penalty=length_penalty,
        ),
    )

    return best_sequence
