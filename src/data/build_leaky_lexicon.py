"""Build the Hán-Việt lexicon."""

from configs.data_config import DataConfig
from data.lexicon import Lexicon


def build_lexicon(config: DataConfig) -> None:
    """Build and save the lexicon."""
    input_paths = {
        "dictionary": config.processed_dictionary_path,
        "train": config.train_path,
        "val": config.val_path,
        "test": config.test_path,
    }

    for name, path in input_paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"{name.capitalize()} file not found: {path}"
            )

    lexicon = Lexicon()

    # Load processed dictionary.
    lexicon.load_dictionary(
        config.processed_dictionary_path
    )
    dictionary_size = len(lexicon)

    # Add readings from training corpus.
    lexicon.load_corpus(config.train_path)
    train_size = len(lexicon)

    # Add readings from validation corpus.
    lexicon.load_corpus(config.val_path)
    val_size = len(lexicon)

    # Add readings from test corpus.
    lexicon.load_corpus(config.test_path)

    lexicon.save_jsonl(config.lexicon_path)

    print("\n========== Lexicon Summary ==========")
    print(f"Dictionary entries: {dictionary_size:,}")
    print(f"After train:        {train_size:,}")
    print(f"After val:          {val_size:,}")
    print(f"After test:         {len(lexicon):,}")
    print(f"Aligned pairs:      {lexicon.aligned_pairs:,}")
    print(f"Unaligned pairs:    {lexicon.unaligned_pairs:,}")
    print("-------------------------------------")
    print(f"Input dictionary: {config.processed_dictionary_path}")
    print(f"Input train:      {config.train_path}")
    print(f"Input val:        {config.val_path}")
    print(f"Input test:       {config.test_path}")
    print(f"Output:           {config.lexicon_path}")
    print("=====================================")


def main() -> None:
    """Run lexicon construction."""
    build_lexicon(DataConfig())


if __name__ == "__main__":
    main()
