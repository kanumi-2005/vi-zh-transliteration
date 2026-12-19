"""Training configuration."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch


def get_default_device() -> torch.device:
    """Get the current accelerator or fall back to CPU."""
    if torch.accelerator.is_available():
        return torch.device(torch.accelerator.current_accelerator().type)
    return torch.device("cpu")


@dataclass
class TrainingConfig:
    """Configuration for model training."""

    # Training
    epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.1
    seed: int = 42

    # Scheduler
    warmup_steps: int = 1000

    # Early stopping
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 1e-4

    # Device and precision
    device: torch.device = field(default_factory=get_default_device)
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"

    # Checkpoints
    checkpoint_dir: Path = Path("checkpoints")
    best_checkpoint_name: str = "best_model.pt"
    last_checkpoint_name: str = "last_checkpoint.pt"

    # Logging
    log_interval: int = 100

    # TensorBoard
    use_tensorboard: bool = True
    tensorboard_log_dir: Path = Path("runs/transliteration")
    experiment_name: str = "transformer"

    def __post_init__(self) -> None:
        """Validate training configuration."""
        if self.epochs <= 0:
            raise ValueError("epochs must be positive.")

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")

        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive.")

        if not 0 <= self.label_smoothing < 1:
            raise ValueError("label_smoothing must be in [0, 1).")

        if self.warmup_steps <= 0:
            raise ValueError("warmup_steps must be positive.")

        if self.early_stopping_patience <= 0:
            raise ValueError(
                "early_stopping_patience must be positive."
            )

        if self.early_stopping_min_delta < 0:
            raise ValueError(
                "early_stopping_min_delta must be non-negative."
            )

        if self.log_interval <= 0:
            raise ValueError("log_interval must be positive.")

        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError("Unsupported mixed_precision value.")

        if not isinstance(self.device, torch.device):
            self.device = torch.device(self.device)
