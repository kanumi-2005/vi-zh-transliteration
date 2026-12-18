"""Sinusoidal positional encoding."""

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Add sinusoidal positional information to token embeddings."""

    def __init__(
        self,
        d_model: int,
        max_seq_len: int,
        dropout: float = 0.1,
    ) -> None:
        """Initialize positional encodings."""
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_seq_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2)
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_seq_len, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encodings to input embeddings.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model).

        Returns:
            Tensor with positional encodings and dropout applied.
        """
        seq_len = x.size(1)

        if seq_len > self.pe.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"maximum length {self.pe.size(1)}."
            )

        x = x + self.pe[:, :seq_len, :]

        return self.dropout(x)
