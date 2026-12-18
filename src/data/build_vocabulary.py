"""Build the vocabulary for the transliteration model."""

from collections import Counter

from configs.data_config import DataConfig
from data.lexicon import Lexicon
from data.tokenizer import ChineseTokenizer, VietnameseTokenizer
from data.vocabulary import Vocabulary


def build_vocabulary(config: DataConfig) -> None:
    """Build and save the vocabulary."""
    if not config.lexicon_path.is_file():
        raise FileNotFoundError(config.lexicon_path)

    if not config.train_path.is_file():
        raise FileNotFoundError(config.train_path)

    lexicon = Lexicon()
    lexicon.load_jsonl(config.lexicon_path)

    vi_tokenizer = VietnameseTokenizer()
    zh_tokenizer = ChineseTokenizer()

    vocabulary = Vocabulary()

    vocabulary.build_from_lexicon(
        lexicon=lexicon,
        vi_tokenizer=vi_tokenizer,
        zh_tokenizer=zh_tokenizer,
        min_freq=config.min_freq,
        max_size=config.max_vocab_size,
    )

    # Count token frequencies from the training corpus.
    token_counts = Counter()

    with config.train_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            import json
            record = json.loads(line)

            token_counts.update(
                vi_tokenizer.tokenize(record["vi"])
            )
            token_counts.update(
                zh_tokenizer.tokenize(record["zh"])
            )

    vocabulary.token_counts = dict(token_counts)

    vocabulary.save(config.vocab_path)

    print("\n========== Vocabulary Summary ==========")
    print(f"Vocabulary size: {len(vocabulary):,}")
    print(f"Minimum frequency: {config.min_freq}")
    print(f"Maximum size: {config.max_vocab_size}")
    print("----------------------------------------")
    print(f"Input lexicon: {config.lexicon_path}")
    print(f"Input corpus:  {config.train_path}")
    print(f"Output:        {config.vocab_path}")
    print("========================================")


def main() -> None:
    """Run vocabulary construction."""
    build_vocabulary(DataConfig())


if __name__ == "__main__":
    main()
