"""Preprocess and split multiple raw corpora."""

import random
from pathlib import Path

from configs.data_config import DataConfig
from data.corpus import Corpus, CorpusEntry


class CorporaPreprocessor:
    """Preprocess and split multiple raw corpora."""

    def __init__(self, config: DataConfig) -> None:
        self.config = config

        ratios = (
            config.train_ratio,
            config.val_ratio,
            config.test_ratio,
        )

        if any(ratio < 0 for ratio in ratios):
            raise ValueError("Dataset ratios must be non-negative.")

        if not abs(sum(ratios) - 1.0) < 1e-8:
            raise ValueError(
                "Train, validation and test ratios must sum to 1."
            )

    def load_book(self, book_dir: Path) -> Corpus:
        book_name = book_dir.name

        no_path = book_dir / f"{book_name}.no.txt"
        vi_path = book_dir / f"{book_name}.vi.txt"

        if not no_path.is_file() or not vi_path.is_file():
            raise FileNotFoundError(
                f"Missing corpus files in {book_dir}"
            )

        with (
            no_path.open("r", encoding="utf-8-sig") as no_file,
            vi_path.open("r", encoding="utf-8-sig") as vi_file,
        ):
            no_lines = [line.strip() for line in no_file]
            vi_lines = [line.strip() for line in vi_file]

        if len(no_lines) != len(vi_lines):
            raise ValueError(
                f"Line count mismatch in {book_name}: "
                f"{len(no_lines)} Hán Nôm lines vs "
                f"{len(vi_lines)} Quốc ngữ lines."
            )

        corpus = Corpus()

        for line_number, (no, vi) in enumerate(
            zip(no_lines, vi_lines),
            start=1,
        ):
            if not no and not vi:
                continue

            if not no or not vi:
                raise ValueError(
                    f"Empty aligned sentence in {book_name}, "
                    f"line {line_number}."
                )

            corpus.add_entry(
                zh=no,
                vi=vi,
                book=book_name,
                line=line_number,
            )

        return corpus

    def load_corpora(self) -> Corpus:
        corpora_dir = self.config.raw_corpora_dir

        if not corpora_dir.is_dir():
            raise FileNotFoundError(
                f"Raw corpora directory not found: {corpora_dir}"
            )

        book_dirs = sorted(
            path for path in corpora_dir.iterdir()
            if path.is_dir()
        )

        if not book_dirs:
            raise ValueError(
                f"No book directories found in {corpora_dir}"
            )

        corpus = Corpus()

        for book_dir in book_dirs:
            book_corpus = self.load_book(book_dir)
            corpus.extend(book_corpus.entries)

            print(
                f"[INFO] {book_dir.name}: "
                f"{len(book_corpus):,} aligned pairs"
            )

        if not corpus:
            raise ValueError("No valid sentence pairs found.")

        return corpus

    def split_corpus(
        self,
        corpus: Corpus,
    ) -> tuple[Corpus, Corpus, Corpus]:
        rng = random.Random(self.config.seed)

        entries = corpus.entries.copy()
        rng.shuffle(entries)

        total = len(entries)

        train_size = round(total * self.config.train_ratio)
        val_size = round(total * self.config.val_ratio)

        train = Corpus()
        val = Corpus()
        test = Corpus()

        train.extend(entries[:train_size])
        val.extend(entries[train_size:train_size + val_size])
        test.extend(entries[train_size + val_size:])

        return train, val, test

    def preprocess(self) -> None:
        corpus = self.load_corpora()

        train, val, test = self.split_corpus(corpus)

        train.save_jsonl(self.config.train_path)
        val.save_jsonl(self.config.val_path)
        test.save_jsonl(self.config.test_path)

        print("\n========== Corpus Summary ==========")
        print(f"Total:      {len(corpus):,}")
        print(f"Train:      {len(train):,}")
        print(f"Validation: {len(val):,}")
        print(f"Test:       {len(test):,}")
        print("====================================")


def main() -> None:
    config = DataConfig()
    preprocessor = CorporaPreprocessor(config)
    preprocessor.preprocess()


if __name__ == "__main__":
    main()
