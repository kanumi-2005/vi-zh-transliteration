"""Build the Hán-Việt lexicon."""

from configs.data_config import DataConfig
from data.lexicon import Lexicon


def build_lexicon(config: DataConfig) -> None:
    """Build and save the lexicon."""
    if not config.processed_dictionary_path.is_file():
        raise FileNotFoundError(
            config.processed_dictionary_path
        )

    if not config.train_path.is_file():
        raise FileNotFoundError(config.train_path)

    lexicon = Lexicon()

    # Load processed dictionary.
    lexicon.load_dictionary(
        config.processed_dictionary_path
    )

    dictionary_size = len(lexicon)

    # Add readings from training corpus.
    lexicon.load_corpus(config.train_path)

    lexicon.save_jsonl(config.lexicon_path)

    print("\n========== Lexicon Summary ==========")
    print(f"Dictionary entries: {dictionary_size:,}")
    print(f"Total entries:      {len(lexicon):,}")
    print(f"Aligned pairs:      {lexicon.aligned_pairs:,}")
    print(f"Unaligned pairs:    {lexicon.unaligned_pairs:,}")
    print("-------------------------------------")
    print(f"Input dictionary: {config.processed_dictionary_path}")
    print(f"Input corpus:     {config.train_path}")
    print(f"Output:           {config.lexicon_path}")
    print("=====================================")


def main() -> None:
    """Run lexicon construction."""
    build_lexicon(DataConfig())


if __name__ == "__main__":
    main()
