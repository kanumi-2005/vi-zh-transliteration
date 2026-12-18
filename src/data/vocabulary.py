"""Vocabulary management for the transliteration model."""

import json
from collections import Counter
from pathlib import Path

from data.lexicon import Lexicon
from data.tokenizer import ChineseTokenizer, VietnameseTokenizer


class Vocabulary:
    """Manage tokens and their corresponding indices."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"

    VI_TO_ZH_TOKEN = "<vi2zh>"
    ZH_TO_VI_TOKEN = "<zh2vi>"

    SPECIAL_TOKENS = [
        PAD_TOKEN,
        UNK_TOKEN,
        BOS_TOKEN,
        EOS_TOKEN,
        VI_TO_ZH_TOKEN,
        ZH_TO_VI_TOKEN,
    ]

    def __init__(self) -> None:
        self.itos: list[str] = []
        self.stoi: dict[str, int] = {}
        self.token_counts: dict[str, int] = {}

        self._set_tokens(self.SPECIAL_TOKENS)

    def _set_tokens(
        self,
        tokens: list[str],
        token_counts: dict[str, int] | None = None,
    ) -> None:
        """Set vocabulary tokens and their indices."""
        if len(tokens) != len(set(tokens)):
            raise ValueError("Vocabulary contains duplicate tokens.")

        if tokens[:len(self.SPECIAL_TOKENS)] != self.SPECIAL_TOKENS:
            raise ValueError("Special tokens are missing or out of order.")

        self.itos = tokens
        self.stoi = {
            token: index
            for index, token in enumerate(tokens)
        }
        self.token_counts = token_counts or {}

    def build_from_lexicon(
        self,
        lexicon: Lexicon,
        vi_tokenizer: VietnameseTokenizer,
        zh_tokenizer: ChineseTokenizer,
        min_freq: int = 1,
        max_size: int | None = None,
    ) -> None:
        """Build vocabulary from a Hán-Việt lexicon."""
        if min_freq < 1:
            raise ValueError("min_freq must be at least 1.")

        if max_size is not None and max_size < 0:
            raise ValueError("max_size must be non-negative.")

        counter = Counter()

        for entry in lexicon.entries.values():
            counter.update(zh_tokenizer.tokenize(entry.hanzi))

            for reading in entry.readings:
                counter.update(vi_tokenizer.tokenize(reading))

        for token in self.SPECIAL_TOKENS:
            counter.pop(token, None)

        vocabulary_tokens = [
            token
            for token, count in counter.items()
            if count >= min_freq
        ]

        vocabulary_tokens.sort(
            key=lambda token: (-counter[token], token)
        )

        if max_size is not None:
            vocabulary_tokens = vocabulary_tokens[:max_size]

        self._set_tokens(
            tokens=self.SPECIAL_TOKENS + vocabulary_tokens,
            token_counts={
                token: count
                for token, count in counter.items()
                if count > 0
            },
        )

    def encode(
        self,
        tokens: list[str],
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Convert tokens into indices."""
        token_ids = [
            self.stoi.get(token, self.unk_id)
            for token in tokens
        ]

        if add_bos:
            token_ids.insert(0, self.bos_id)

        if add_eos:
            token_ids.append(self.eos_id)

        return token_ids

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
    ) -> list[str]:
        """Convert indices into tokens."""
        special_tokens = set(self.SPECIAL_TOKENS)
        tokens = []

        for token_id in token_ids:
            if not 0 <= token_id < len(self.itos):
                token = self.UNK_TOKEN
            else:
                token = self.itos[token_id]

            if skip_special_tokens and token in special_tokens:
                continue

            tokens.append(token)

        return tokens

    def save(self, path: str | Path) -> None:
        """Save vocabulary to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "itos": self.itos,
            "token_counts": self.token_counts,
        }

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
            )

    def load(self, path: str | Path) -> None:
        """Load vocabulary from a JSON file."""
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        tokens = data["itos"]
        token_counts = data.get("token_counts", {})

        if not isinstance(tokens, list) or not all(
            isinstance(token, str) for token in tokens
        ):
            raise ValueError("Invalid vocabulary tokens.")

        if not isinstance(token_counts, dict):
            raise ValueError("Invalid token counts.")

        self._set_tokens(tokens, token_counts)

    def __len__(self) -> int:
        """Return vocabulary size."""
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[self.PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.stoi[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.stoi[self.EOS_TOKEN]

    @property
    def vi_to_zh_id(self) -> int:
        return self.stoi[self.VI_TO_ZH_TOKEN]

    @property
    def zh_to_vi_id(self) -> int:
        return self.stoi[self.ZH_TO_VI_TOKEN]
