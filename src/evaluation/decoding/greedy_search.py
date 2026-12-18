"""Greedy search decoding."""

import torch
from torch import nn


@torch.inference_mode()
def greedy_search(
    model: nn.Module,
    src: torch.Tensor,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_length: int = 256,
    forbidden_ids: list[int] | None = None,
) -> torch.Tensor:
    """Generate target sequences using greedy decoding.

    Args:
        model: Encoder-decoder model.
        src: Source sequences with shape (batch_size, src_len).
        bos_id: Beginning-of-sequence token ID.
        eos_id: End-of-sequence token ID.
        pad_id: Padding token ID.
        max_length: Maximum generated sequence length, including BOS.
        forbidden_ids: Token IDs excluded from generation.

    Returns:
        Generated sequences with shape (batch_size, seq_len),
        excluding BOS and including EOS when generated.
    """
    if src.ndim != 2:
        raise ValueError(
            "Greedy search expects src with shape (batch_size, src_len)."
        )

    if src.size(0) == 0 or src.size(1) == 0:
        raise ValueError("Source batch must not be empty.")

    if max_length <= 1:
        raise ValueError("max_length must be greater than 1.")

    forbidden_ids = set(forbidden_ids or [])
    forbidden_ids.update({bos_id, pad_id})
    forbidden_ids.discard(eos_id)

    batch_size = src.size(0)

    generated = torch.full(
        (batch_size, 1),
        bos_id,
        dtype=torch.long,
        device=src.device,
    )

    finished = torch.zeros(
        batch_size,
        dtype=torch.bool,
        device=src.device,
    )

    for _ in range(max_length - 1):
        logits = model(src, generated)
        next_token_logits = logits[:, -1, :].clone()

        for token_id in forbidden_ids:
            if 0 <= token_id < next_token_logits.size(-1):
                next_token_logits[:, token_id] = float("-inf")

        next_tokens = next_token_logits.argmax(dim=-1)

        next_tokens = torch.where(
            finished,
            torch.full_like(next_tokens, pad_id),
            next_tokens,
        )

        generated = torch.cat(
            [generated, next_tokens.unsqueeze(1)],
            dim=1,
        )

        finished |= next_tokens.eq(eos_id)

        if finished.all():
            break

    return generated[:, 1:]
