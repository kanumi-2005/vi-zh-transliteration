"""Hyperparameter tuning configuration."""

from dataclasses import dataclass, field
from typing import Literal
from pathlib import Path


@dataclass
class TuningConfig:
    """Configuration for Optuna hyperparameter tuning."""

    # Output
    output_dir: Path = Path("experiments/tuning/transformer_vi_to_zh")

    # Optuna
    n_trials: int = 50
    sampler: Literal["tpe", "random", "grid"] = "tpe"
    seed: int = 42
    n_startup_trials: int = 10

    # Parallel execution
    n_jobs: int = 1

    # Learning rate
    learning_rates: list[float] = field(
        default_factory=lambda: [
            2e-5,
            3e-5,
            5e-5,
            7e-5,
            1e-4,
            1.5e-4,
            2e-4,
            3e-4,
            5e-4,
        ]
    )

    # Weight decay
    weight_decays: list[float] = field(
        default_factory=lambda: [
            1e-5,
            1e-4,
            1e-3,
            1e-2,
        ]
    )

    # Label smoothing
    label_smoothings: list[float] = field(
        default_factory=lambda: [
            0.0,
            0.05,
            0.1,
            0.15,
        ]
    )

    # Learning rate scheduler
    warmup_steps: list[int] = field(
        default_factory=lambda: [
            500,
            1000,
            2000,
            3000,
        ]
    )
