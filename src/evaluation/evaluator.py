"""Model evaluation and text generation."""

import sacrebleu
import torch
import torch.nn.functional as F

from torch import nn
from torch.utils.data import DataLoader

from data.vocabulary import Vocabulary
from evaluation.decoding.greedy_search import greedy_search
from evaluation.decoding.beam_search import beam_search


class Evaluator:
    """Evaluate a transliteration model using loss and BLEU."""

    def __init__(
        self,
        model: nn.Module,
        vocab: Vocabulary,
        device: torch.device | str,
        max_length: int = 256,
        decoding_strategy: str = "beam_search",
        beam_size: int = 3,
        length_penalty: float = 0.6,
        bleu_tokenize: str = "char",
    ) -> None:
        self.model = model
        self.vocab = vocab
        self.device = torch.device(device)

        self.max_length = max_length
        self.decoding_strategy = decoding_strategy
        self.beam_size = beam_size
        self.length_penalty = length_penalty
        self.bleu_tokenize = bleu_tokenize

        if decoding_strategy not in {"greedy", "beam_search"}:
            raise ValueError(
                f"Unsupported decoding strategy: {decoding_strategy}"
            )

        if max_length <= 1:
            raise ValueError("max_length must be greater than 1.")

        if beam_size <= 0:
            raise ValueError("beam_size must be positive.")

        if length_penalty < 0:
            raise ValueError("length_penalty must be non-negative.")

    def _get_forbidden_ids(self) -> list[int]:
        """Get direction token IDs excluded from generation."""
        return [
            self.vocab.vi_to_zh_id,
            self.vocab.zh_to_vi_id,
        ]

    def _decode(self, token_ids: torch.Tensor) -> str:
        """Convert token IDs into a text sequence."""
        tokens = self.vocab.decode(
            token_ids.tolist(),
            skip_special_tokens=True,
        )
        return " ".join(tokens)

    @torch.inference_mode()
    def generate(self, src: torch.Tensor) -> torch.Tensor:
        """Generate target sequences from source sequences."""
        self.model.eval()
        src = src.to(self.device)

        if self.decoding_strategy == "greedy":
            return greedy_search(
                model=self.model,
                src=src,
                bos_id=self.vocab.bos_id,
                eos_id=self.vocab.eos_id,
                pad_id=self.vocab.pad_id,
                max_length=self.max_length,
                forbidden_ids=self._get_forbidden_ids(),
            )

        return self._beam_search(src)

    @torch.inference_mode()
    def _beam_search(self, src: torch.Tensor) -> torch.Tensor:
        """Generate predictions using beam search."""
        predictions = []

        for i in range(src.size(0)):
            prediction = beam_search(
                model=self.model,
                src=src[i:i + 1],
                bos_id=self.vocab.bos_id,
                eos_id=self.vocab.eos_id,
                pad_id=self.vocab.pad_id,
                beam_size=self.beam_size,
                max_length=self.max_length,
                length_penalty=self.length_penalty,
                forbidden_ids=self._get_forbidden_ids(),
            )

            predictions.append(prediction.squeeze(0))

        max_pred_length = max(
            prediction.size(0)
            for prediction in predictions
        )

        output = torch.full(
            (len(predictions), max_pred_length),
            fill_value=self.vocab.pad_id,
            dtype=torch.long,
            device=src.device,
        )

        for i, prediction in enumerate(predictions):
            output[i, :prediction.size(0)] = prediction

        return output

    @torch.inference_mode()
    def evaluate(self, dataloader: DataLoader) -> dict[str, object]:
        """Evaluate the model using token-level loss and corpus BLEU."""
        was_training = self.model.training
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        hypotheses: list[str] = []
        references: list[str] = []

        try:
            for batch in dataloader:
                src = batch["src"].to(self.device)
                tgt = batch["tgt"].to(self.device)

                # Teacher-forcing evaluation.
                tgt_input = tgt[:, :-1]
                targets = tgt[:, 1:]

                logits = self.model(src, tgt_input)

                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=self.vocab.pad_id,
                    reduction="sum",
                )

                num_tokens = targets.ne(self.vocab.pad_id).sum()

                total_loss += loss_sum.item()
                total_tokens += num_tokens.item()

                # Autoregressive generation for BLEU.
                predictions = self.generate(src)

                hypotheses.extend(
                    self._decode(prediction)
                    for prediction in predictions
                )

                references.extend(
                    self._decode(reference)
                    for reference in tgt
                )

            if total_tokens == 0:
                raise ValueError(
                    "Cannot evaluate a dataset without target tokens."
                )

            test_loss = total_loss / total_tokens

            bleu = sacrebleu.corpus_bleu(
                hypotheses,
                [references],
                tokenize=self.bleu_tokenize,
            )

            return {
                "loss": test_loss,
                "bleu": bleu.score,
                "hypotheses": hypotheses,
                "references": references,
            }

        finally:
            if was_training:
                self.model.train()
