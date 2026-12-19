"""Hyperparameter tuning with Optuna."""

from dataclasses import replace
from pathlib import Path
from typing import Callable

import optuna
import torch.nn as nn

from configs.training_config import TrainingConfig
from configs.tuning_config import TuningConfig
from training.trainer import Trainer


def tune_hyperparameters(
    train_loader,
    val_loader,
    model_factory: Callable[[], nn.Module],
    base_config: TrainingConfig,
    tuning_config: TuningConfig,
    pad_id: int,
) -> optuna.Study:
    """Tune training hyperparameters using Optuna."""

    def objective(trial: optuna.Trial) -> float:
        # Sample hyperparameters.
        learning_rate = trial.suggest_categorical(
            "learning_rate",
            tuning_config.learning_rates,
        )

        weight_decay = trial.suggest_categorical(
            "weight_decay",
            tuning_config.weight_decays,
        )

        warmup_steps = trial.suggest_categorical(
            "warmup_steps",
            tuning_config.warmup_steps,
        )

        label_smoothing = trial.suggest_categorical(
            "label_smoothing",
            tuning_config.label_smoothings,
        )

        # Create trial-specific training configuration.
        config = replace(
            base_config,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_steps=warmup_steps,
            label_smoothing=label_smoothing,
            checkpoint_dir=(
                Path(base_config.checkpoint_dir)
                / "tuning"
                / f"trial_{trial.number}"
            ),
            use_tensorboard=False,
        )

        # Create a fresh model for each trial.
        model = model_factory()

        trainer = Trainer(
            model=model,
            config=config,
            pad_id=pad_id,
        )

        trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            resume=False,
        )

        return trainer.best_val_loss

    # Select Optuna sampler.
    if tuning_config.sampler == "tpe":
        sampler = optuna.samplers.TPESampler(
            seed=tuning_config.seed,
            n_startup_trials=tuning_config.n_startup_trials,
        )

    elif tuning_config.sampler == "random":
        sampler = optuna.samplers.RandomSampler(
            seed=tuning_config.seed,
        )

    elif tuning_config.sampler == "grid":
        search_space = {
            "learning_rate": tuning_config.learning_rates,
            "weight_decay": tuning_config.weight_decays,
            "warmup_steps": tuning_config.warmup_steps,
            "label_smoothing": tuning_config.label_smoothings,
        }

        sampler = optuna.samplers.GridSampler(
            search_space,
            seed=tuning_config.seed,
        )

    else:
        raise ValueError(
            f"Unsupported sampler: {tuning_config.sampler}"
        )

    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        study_name="transformer_hyperparameter_tuning",
    )

    study.optimize(
        objective,
        n_trials=tuning_config.n_trials,
        n_jobs=tuning_config.n_jobs,
    )

    return study
