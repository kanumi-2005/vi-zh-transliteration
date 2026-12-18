from __future__ import annotations


class VietnameseTokenizer:
    """Whitespace tokenizer for Vietnamese."""

    def tokenize(self, text: str) -> list[str]:
        return text.split()


class ChineseTokenizer:
    """Character-level tokenizer for Chinese text."""

    def __init__(self, mode="character", use_hmm=False):
        if mode != "character":
            raise ValueError(
                f"Unsupported Chinese tokenizer: {mode}"
            )

        self.mode = mode

    def tokenize(self, text: str) -> list[str]:
        text = text.strip()

        if not text:
            return []

        # Remove whitespace separators, then tokenize by character.
        return [
            char
            for word in text.split()
            for char in word
        ]
