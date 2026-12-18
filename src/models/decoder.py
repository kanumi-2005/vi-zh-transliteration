"""Transformer decoder."""

import torch
import torch.nn as nn

from configs.model_config import ModelConfig
from models.positional_encoding import PositionalEncoding


class Decoder(nn.Module):
    """Transformer decoder for target sequences."""

    def __init__(self, config: ModelConfig) -> None:
        """Initialize the decoder."""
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

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.d_model,
            nhead=config.decoder_heads,
            dim_feedforward=config.decoder_ffn_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=config.decoder_layers,
        )

        self.embedding_scale = config.d_model ** 0.5

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor,
        tgt_padding_mask: torch.Tensor,
        memory_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Decode target sequences using encoder outputs.

        Args:
            tgt: Target token IDs of shape (batch_size, tgt_len).
            memory: Encoder outputs of shape (batch_size, src_len, d_model).
            tgt_mask: Causal mask of shape (tgt_len, tgt_len).
            tgt_padding_mask: Target padding mask of shape (batch_size, tgt_len).
            memory_padding_mask: Source padding mask of shape (batch_size, src_len).

        Returns:
            Decoder output of shape (batch_size, tgt_len, d_model).
        """
        x = self.embedding(tgt) * self.embedding_scale
        x = self.positional_encoding(x)

        return self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=memory_padding_mask,
        )
