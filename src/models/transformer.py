"""Transformer model for sequence-to-sequence transliteration."""

import torch
import torch.nn as nn

from configs.model_config import ModelConfig
from models.encoder import Encoder
from models.decoder import Decoder


class Transformer(nn.Module):
    """Encoder-decoder Transformer for transliteration."""

    def __init__(self, config: ModelConfig) -> None:
        """Initialize the Transformer model."""
        super().__init__()

        self.config = config

        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

        self.output_projection = nn.Linear(
            in_features=config.d_model,
            out_features=config.vocab_size,
        )

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
    ) -> torch.Tensor:
        """Generate target token logits from source and target sequences.

        Args:
            src: Source token IDs of shape (batch_size, src_len).
            tgt: Target token IDs of shape (batch_size, tgt_len).

        Returns:
            Logits of shape (batch_size, tgt_len, tgt_vocab_size).
        """
        src_padding_mask = (
            src == self.config.pad_id
        )

        tgt_padding_mask = (
            tgt == self.config.pad_id
        )

        tgt_len = tgt.size(1)

        # Mask future positions during autoregressive decoding.
        causal_mask = torch.triu(
            torch.ones(
                tgt_len,
                tgt_len,
                dtype=torch.bool,
                device=tgt.device,
            ),
            diagonal=1,
        )

        memory = self.encoder(
            src=src,
            src_padding_mask=src_padding_mask,
        )

        output = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_padding_mask=tgt_padding_mask,
            memory_padding_mask=src_padding_mask,
        )

        return self.output_projection(output)
