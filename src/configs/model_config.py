"""Transformer model configuration."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Configuration for the Transformer model."""

    # Vocabulary
    vocab_size: int

    # Padding
    pad_id: int

    # Transformer dimensions
    d_model: int = 256

    # Encoder
    encoder_layers: int = 6
    encoder_heads: int = 8
    encoder_ffn_dim: int = 1024

    # Decoder
    decoder_layers: int = 6
    decoder_heads: int = 8
    decoder_ffn_dim: int = 1024

    # Sequence and regularization
    max_seq_len: int = 256
    dropout: float = 0.3

    def __post_init__(self) -> None:
        """Validate model configuration."""
        if self.vocab_size <= 0 or self.vocab_size <= 0:
            raise ValueError("Vocabulary sizes must be positive.")

        if self.d_model <= 0 or self.d_model % 2 != 0:
            raise ValueError("d_model must be a positive even number.")

        if self.encoder_heads <= 0 or self.d_model % self.encoder_heads != 0:
            raise ValueError(
                "d_model must be divisible by encoder_heads."
            )

        if self.decoder_heads <= 0 or self.d_model % self.decoder_heads != 0:
            raise ValueError(
                "d_model must be divisible by decoder_heads."
            )

        if self.encoder_layers <= 0 or self.decoder_layers <= 0:
            raise ValueError("Transformer layers must be positive.")

        if self.encoder_ffn_dim <= 0 or self.decoder_ffn_dim <= 0:
            raise ValueError("Feed-forward dimensions must be positive.")

        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")

        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")

        if not 0 <= self.pad_id < self.vocab_size:
            raise ValueError("Invalid pad_id.")
