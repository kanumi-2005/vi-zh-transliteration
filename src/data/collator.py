"""Batch collation for transliteration."""

import torch
from torch.nn.utils.rnn import pad_sequence


class TransliterationCollator:
    """Pad source and target sequences in a batch."""

    def __init__(
        self,
        pad_id: int,
    ) -> None:
        self.pad_id = pad_id

    def __call__(
        self,
        batch: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """Collate samples into a padded batch."""
        src = pad_sequence(
            [item["src"] for item in batch],
            batch_first=True,
            padding_value=self.pad_id,
        )

        tgt = pad_sequence(
            [item["tgt"] for item in batch],
            batch_first=True,
            padding_value=self.pad_id,
        )

        return {
            "src": src,
            "tgt": tgt,
        }
