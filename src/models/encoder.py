"""Transformer encoder."""

import torch
import torch.nn as nn

from configs.model_config import ModelConfig
from models.positional_encoding import PositionalEncoding


class Encoder(nn.Module):
    """Transformer encoder for source sequences."""

    def __init__(self, config: ModelConfig) -> None:
        """Initialize the encoder."""
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model,
            padding_idx=config.pad_id,
        )

        self.positional_encoding = PositionalEncoding(
            d_model=config.d_model,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.encoder_heads,
            dim_feedforward=config.encoder_ffn_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.encoder_layers,
            enable_nested_tensor=False,
        )

        self.embedding_scale = config.d_model ** 0.5

    def forward(
        self,
        src: torch.Tensor,
        src_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode source sequences.

        Args:
            src: Source token IDs of shape (batch_size, src_len).
            src_padding_mask: Padding mask of shape (batch_size, src_len).

        Returns:
            Encoder output of shape (batch_size, src_len, d_model).
        """
        x = self.embedding(src) * self.embedding_scale
        x = self.positional_encoding(x)

        return self.encoder(
            x,
            src_key_padding_mask=src_padding_mask,
        )
