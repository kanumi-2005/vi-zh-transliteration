import json

from pathlib import Path

from configs.data_config import DataConfig
from data.vocabulary import Vocabulary
from data.tokenizer import VietnameseTokenizer, ChineseTokenizer


def load_jsonl(path: str) -> list[dict]:
    samples = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                samples.append(json.loads(line))

    return samples


def load_dictionary(path: str) -> list[dict]:
    return load_jsonl(path)


def build_vocabulary(config: DataConfig) -> Vocabulary:
    # Load corpus splits.
    train_samples = load_jsonl(config.train_path)
    val_samples = load_jsonl(config.val_path)
    test_samples = load_jsonl(config.test_path)

    # Load processed dictionary.
    dictionary_entries = load_dictionary(config.dictionary_path)

    # Initialize tokenizers.
    vi_tokenizer = VietnameseTokenizer()
    zh_tokenizer = ChineseTokenizer(
        mode=config.zh_tokenizer,
        use_hmm=config.zh_use_hmm,
    )

    sentences = []

    split_samples = {
        "train": train_samples,
        "valid": val_samples,
        "test": test_samples,
    }

    split_token_counts = {}

    # Tokens from all corpus splits.
    for split_name, samples in split_samples.items():
        token_count = 0

        for sample in samples:
            vi_tokens = vi_tokenizer.tokenize(sample["vi"])
            zh_tokens = zh_tokenizer.tokenize(sample["zh"])

            sentences.append(vi_tokens)
            sentences.append(zh_tokens)

            token_count += len(vi_tokens) + len(zh_tokens)

        split_token_counts[split_name] = token_count

    # Tokens from dictionary.
    dictionary_token_count = 0

    for entry in dictionary_entries:
        hanzi_tokens = zh_tokenizer.tokenize(entry["hanzi"])
        sentences.append(hanzi_tokens)

        dictionary_token_count += len(hanzi_tokens)

        for reading in entry["readings"]:
            reading_tokens = vi_tokenizer.tokenize(reading)
            sentences.append(reading_tokens)

            dictionary_token_count += len(reading_tokens)

    # Build shared vocabulary.
    vocab = Vocabulary()

    vocab.build_from_corpus(
        sentences=sentences,
        min_freq=config.min_freq,
        max_size=config.max_vocab_size,
    )

    # Save vocabulary.
    output_path = Path(config.vocab_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    vocab.save(str(output_path))

    # Statistics.
    total_samples = sum(
        len(samples)
        for samples in split_samples.values()
    )

    print("=" * 60)
    print("VOCABULARY BUILD")
    print("=" * 60)

    for split_name, samples in split_samples.items():
        print(
            f"{split_name.capitalize()} samples: "
            f"{len(samples):,}"
        )
        print(
            f"{split_name.capitalize()} tokens: "
            f"{split_token_counts[split_name]:,}"
        )

    print(f"Dictionary entries: {len(dictionary_entries):,}")
    print(f"Dictionary tokens: {dictionary_token_count:,}")
    print(f"Total corpus samples: {total_samples:,}")
    print(f"Vocabulary sentences: {len(sentences):,}")
    print(f"Vocabulary size: {len(vocab):,}")
    print(f"Minimum frequency: {config.min_freq}")
    print(f"Maximum vocabulary size: {config.max_vocab_size}")
    print(f"Saved vocabulary: {output_path}")
    print("=" * 60)

    return vocab


def main():
    config = DataConfig()
    build_vocabulary(config)


if __name__ == "__main__":
    main()
