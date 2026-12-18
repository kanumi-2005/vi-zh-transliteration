"""Evaluation configuration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass
class EvaluationConfig:
    """Configuration for model evaluation and text generation."""

    # Checkpoint
    checkpoint_path: Path = Path("checkpoints/best_model.pt")

    # Evaluation direction
    direction: Literal["vi_to_zh", "zh_to_vi"] = "vi_to_zh"

    # Decoding
    decoding_strategy: Literal["greedy", "beam_search"] = "beam_search"
    beam_size: int = 3
    max_seq_len: int = 256
    length_penalty: float = 0.6

    # BLEU
    bleu_tokenize: str = "char"

    def __post_init__(self) -> None:
        """Validate evaluation configuration."""
        self.checkpoint_path = Path(self.checkpoint_path)

        if self.direction not in {"vi_to_zh", "zh_to_vi"}:
            raise ValueError(
                f"Unsupported evaluation direction: {self.direction}"
            )

        if self.decoding_strategy not in {"greedy", "beam_search"}:
            raise ValueError(
                f"Unsupported decoding strategy: {self.decoding_strategy}"
            )

        if self.beam_size <= 0:
            raise ValueError("beam_size must be positive.")

        if self.max_seq_len <= 1:
            raise ValueError("max_seq_len must be greater than 1.")

        if self.length_penalty < 0:
            raise ValueError("length_penalty must be non-negative.")

        if not self.bleu_tokenize:
            raise ValueError("bleu_tokenize must not be empty.")
