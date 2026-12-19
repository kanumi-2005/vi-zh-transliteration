"""Training utilities for the Hán-Việt transliteration model."""

import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from configs.training_config import TrainingConfig
from training.loss import CandidateCrossEntropyLoss


class Trainer:
    """Manage model training, evaluation, and checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        pad_id: int,
    ) -> None:
        """Initialize the trainer."""
        self.config = config
        self.device = config.device
        self.pad_id = pad_id

        # Reproducibility
        random.seed(config.seed)
        torch.manual_seed(config.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

        # Mixed precision
        self.mixed_precision = config.mixed_precision

        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed precision: {self.mixed_precision}"
            )

        self.use_amp = (
            self.device.type == "cuda"
            and self.mixed_precision != "no"
        )

        self.amp_dtype = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }.get(self.mixed_precision)

        if (
            self.use_amp
            and self.mixed_precision == "bf16"
            and not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError(
                "BF16 is not supported by the current CUDA device. "
                "Use fp16 or no instead."
            )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(
                self.use_amp
                and self.mixed_precision == "fp16"
            ),
        )

        # Model and optimization
        self.model = model.to(self.device)

        self.criterion = CandidateCrossEntropyLoss(
            label_smoothing=config.label_smoothing,
            ignore_index=self.pad_id,
        )

        self.eval_criterion = CandidateCrossEntropyLoss(
            label_smoothing=0.0,
            ignore_index=self.pad_id,
        )

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Scheduler: linear warmup + inverse square root decay
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: min(
                (step + 1) / config.warmup_steps,
                math.sqrt(config.warmup_steps / (step + 1)),
            ),
        )

        # Training state
        self.global_step = 0
        self.best_val_loss = float("inf")

        # Checkpoints
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard
        self.writer: SummaryWriter | None = None

        if config.use_tensorboard:
            log_dir = (
                Path(config.tensorboard_log_dir)
                / config.experiment_name
            )
            log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir=str(log_dir))

    def _autocast(self):
        """Return the automatic mixed-precision context."""
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        )

    def _move_batch(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Move a batch to the training device."""
        src = batch["src"].to(self.device)
        tgt = batch["tgt"].to(self.device)

        return src, tgt

    def _forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the model and validate candidate constraints."""
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        logits = self.model(src, tgt_input)

        if torch.isnan(logits).any() or torch.isposinf(logits).any():
            raise ValueError(
                "Model produced NaN or positive infinity logits."
            )

        gold_logits = logits.gather(
            dim=-1,
            index=tgt_output.unsqueeze(-1),
        ).squeeze(-1)

        invalid = (
            ~torch.isfinite(gold_logits)
            & (tgt_output != self.pad_id)
        )

        if invalid.any():
            indices = invalid.nonzero(as_tuple=False)

            print("\nGold targets excluded by candidate mask:")

            for batch_idx, position in indices[:10].tolist():
                src_token_id = src[batch_idx, position + 1].item()
                tgt_token_id = tgt_output[batch_idx, position].item()

                candidate_ids = self.model.candidate_lookup[src_token_id]
                candidate_valid = self.model.candidate_valid[src_token_id]
                candidate_ids = candidate_ids[candidate_valid].tolist()

                print(f"\nSample: {batch_idx}, Position: {position}")
                print(
                    f"Source: {self.model.vocab.itos[src_token_id]} "
                    f"(ID={src_token_id})"
                )
                print(
                    f"Target: {self.model.vocab.itos[tgt_token_id]} "
                    f"(ID={tgt_token_id})"
                )
                print(
                    "Candidates:",
                    [
                        self.model.vocab.itos[token_id]
                        for token_id in candidate_ids[:20]
                    ],
                )

            raise ValueError("Invalid candidate mask.")

        return logits, tgt_output

    def _log_metrics(
        self,
        prefix: str,
        loss: float,
        step: int,
    ) -> None:
        """Log loss and perplexity to TensorBoard."""
        if self.writer is None:
            return

        self.writer.add_scalar(
            f"Loss/{prefix}",
            loss,
            step,
        )
        self.writer.add_scalar(
            f"Perplexity/{prefix}",
            math.exp(min(loss, 100)),
            step,
        )

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
    ) -> float:
        """Run one training epoch."""
        self.model.train()

        total_loss = 0.0
        total_tokens = 0

        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch [{epoch}/{self.config.epochs}]",
            leave=True,
        )

        for batch_idx, batch in enumerate(progress_bar):
            src, tgt = self._move_batch(batch)

            self.optimizer.zero_grad(set_to_none=True)

            with self._autocast():
                logits, targets = self._forward(src, tgt)

                loss_sum, num_tokens = self.criterion(
                    logits,
                    targets,
                )

                loss = loss_sum / num_tokens.clamp_min(1)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm,
            )

            # Record the learning rate used for this batch.
            learning_rate = self.optimizer.param_groups[0]["lr"]

            # Detect whether GradScaler skips the optimizer update.
            scale_before = self.scaler.get_scale()

            self.scaler.step(self.optimizer)
            self.scaler.update()

            scale_after = self.scaler.get_scale()

            # Advance the scheduler only after a successful update.
            if scale_after >= scale_before:
                self.scheduler.step()

            total_loss += loss_sum.item()
            total_tokens += num_tokens.item()
            self.global_step += 1

            avg_loss = total_loss / max(total_tokens, 1)

            progress_bar.set_postfix(
                loss=f"{avg_loss:.4f}",
                lr=f"{learning_rate:.2e}",
            )

            if self.writer is not None:
                self.writer.add_scalar(
                    "LearningRate",
                    learning_rate,
                    self.global_step,
                )
                self.writer.add_scalar(
                    "GradientNorm",
                    grad_norm.item(),
                    self.global_step,
                )

                if self.global_step % self.config.log_interval == 0:
                    self._log_metrics(
                        "train",
                        avg_loss,
                        self.global_step,
                    )

        epoch_loss = total_loss / max(total_tokens, 1)

        self._log_metrics(
            "train_epoch",
            epoch_loss,
            epoch,
        )

        return epoch_loss

    @torch.inference_mode()
    def evaluate(
        self,
        val_loader: DataLoader,
        epoch: int | None = None,
    ) -> float:
        """Evaluate the model on the validation or test dataset."""
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        progress_bar = tqdm(
            val_loader,
            desc="Validation" if epoch is not None else "Evaluation",
            leave=False,
        )

        for batch in progress_bar:
            src, tgt = self._move_batch(batch)

            with self._autocast():
                logits, targets = self._forward(src, tgt)

                loss_sum, num_tokens = self.eval_criterion(
                    logits,
                    targets,
                )

            total_loss += loss_sum.item()
            total_tokens += num_tokens.item()

            avg_loss = total_loss / max(total_tokens, 1)

            progress_bar.set_postfix(
                loss=f"{avg_loss:.4f}",
            )

        val_loss = total_loss / max(total_tokens, 1)

        if epoch is not None:
            self._log_metrics(
                "validation",
                val_loss,
                epoch,
            )

        return val_loss

    def save_checkpoint(
        self,
        epoch: int,
        val_loss: float,
        filename: str,
    ) -> None:
        """Save the current training state."""
        checkpoint_path = self.checkpoint_dir / filename

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "val_loss": val_loss,
                "best_val_loss": self.best_val_loss,
                "global_step": self.global_step,
            },
            checkpoint_path,
        )

    def load_checkpoint(self, filename: str) -> int:
        """Restore the training state from a checkpoint."""
        checkpoint_path = self.checkpoint_dir / filename

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
        )
        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"],
        )

        if "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"],
            )
        else:
            print(
                "Warning: Checkpoint has no scheduler state. "
                "Scheduler will restart from its initial state."
            )

        self.scaler.load_state_dict(
            checkpoint["scaler_state_dict"],
        )

        self.best_val_loss = checkpoint["best_val_loss"]
        self.global_step = checkpoint["global_step"]

        return checkpoint["epoch"]

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume: bool = False,
    ) -> None:
        """Run the complete training process."""
        start_epoch = 1

        try:
            if resume:
                last_epoch = self.load_checkpoint(
                    self.config.last_checkpoint_name,
                )
                start_epoch = last_epoch + 1

                print(f"Resuming training from epoch {start_epoch}.")

            for epoch in range(start_epoch, self.config.epochs + 1):
                train_loss = self.train_epoch(
                    train_loader,
                    epoch,
                )

                val_loss = self.evaluate(
                    val_loader,
                    epoch,
                )

                print(
                    f"Epoch [{epoch}/{self.config.epochs}] "
                    f"Train Loss: {train_loss:.4f} "
                    f"Validation Loss: {val_loss:.4f}"
                )

                is_best = val_loss < self.best_val_loss

                if is_best:
                    self.best_val_loss = val_loss

                self.save_checkpoint(
                    epoch,
                    val_loss,
                    self.config.last_checkpoint_name,
                )

                if is_best:
                    self.save_checkpoint(
                        epoch,
                        val_loss,
                        self.config.best_checkpoint_name,
                    )
                    print("Saved best checkpoint.")

        finally:
            if self.writer is not None:
                self.writer.close()
                self.writer = None
