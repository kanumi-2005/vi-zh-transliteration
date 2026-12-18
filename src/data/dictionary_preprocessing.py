"""Preprocess the Hán-Việt dictionary."""

from configs.data_config import DataConfig
from data.dictionary import Dictionary


def preprocess_dictionary(config: DataConfig) -> None:
    """Preprocess and save the dictionary."""
    if not config.raw_dictionary_path.is_file():
        raise FileNotFoundError(config.raw_dictionary_path)

    dictionary = Dictionary()
    dictionary.load_tab(config.raw_dictionary_path)

    dictionary.save_jsonl(config.processed_dictionary_path)

    print("\n========== Dictionary Preprocessing ==========")
    print(f"Entries: {len(dictionary):,}")
    print("-----------------------------------------------")
    print(f"Input:  {config.raw_dictionary_path}")
    print(f"Output: {config.processed_dictionary_path}")
    print("===============================================")


def main() -> None:
    """Run dictionary preprocessing."""
    preprocess_dictionary(DataConfig())


if __name__ == "__main__":
    main()
