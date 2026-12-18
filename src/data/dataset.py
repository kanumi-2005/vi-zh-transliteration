"""Dataset for Hán-Việt transliteration."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from data.tokenizer import (
    VietnameseTokenizer,
    ChineseTokenizer,
)
from data.vocabulary import Vocabulary


class TransliterationDataset(Dataset):
    """Dataset for bidirectional Hán-Việt transliteration."""

    def __init__(
        self,
        samples: list[dict],
        vocab: Vocabulary,
        direction: str = "both",
        zh_tokenizer_mode: str = "jieba",
        zh_use_hmm: bool = True,
    ) -> None:
        """Initialize the dataset and encode all samples."""
        if direction not in {"vi_to_zh", "zh_to_vi", "both"}:
            raise ValueError(f"Unsupported direction: {direction}")

        self.vocab = vocab
        self.direction = direction

        self.vi_tokenizer = VietnameseTokenizer()
        self.zh_tokenizer = ChineseTokenizer(
            mode=zh_tokenizer_mode,
            use_hmm=zh_use_hmm,
        )

        self.directions = {
            "vi_to_zh": [
                ("vi", "zh", Vocabulary.VI_TO_ZH_TOKEN)
            ],
            "zh_to_vi": [
                ("zh", "vi", Vocabulary.ZH_TO_VI_TOKEN)
            ],
            "both": [
                ("vi", "zh", Vocabulary.VI_TO_ZH_TOKEN),
                ("zh", "vi", Vocabulary.ZH_TO_VI_TOKEN),
            ],
        }[direction]

        self.samples = []

        # Tokenize and encode samples during initialization.
        for sample in samples:
            for src_lang, tgt_lang, direction_token in self.directions:
                src_tokenizer = (
                    self.vi_tokenizer
                    if src_lang == "vi"
                    else self.zh_tokenizer
                )

                tgt_tokenizer = (
                    self.vi_tokenizer
                    if tgt_lang == "vi"
                    else self.zh_tokenizer
                )

                src_tokens = src_tokenizer.tokenize(sample[src_lang])
                tgt_tokens = tgt_tokenizer.tokenize(sample[tgt_lang])

                src_ids = vocab.encode(
                    [direction_token] + src_tokens,
                    add_eos=True,
                )

                tgt_ids = vocab.encode(
                    tgt_tokens,
                    add_bos=True,
                    add_eos=True,
                )

                self.samples.append({
                    "src": torch.tensor(src_ids, dtype=torch.long),
                    "tgt": torch.tensor(tgt_ids, dtype=torch.long),
                })

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return an encoded sample."""
        return self.samples[index]
