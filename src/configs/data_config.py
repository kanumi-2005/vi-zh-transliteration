"""Data configuration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    """Configuration for data preprocessing and loading."""

    data_dir: Path = PROJECT_ROOT / "data"

    # Raw data
    raw_dir: Path = data_dir / "raw"
    raw_corpora_dir: Path = raw_dir / "corpora"
    raw_dictionaries_dir: Path = raw_dir / "dictionaries"
    raw_dictionary_path: Path = (
        raw_dictionaries_dir / "Tu-dien-ThienChuu-TranVanChanh.tab"
    )

    # Processed data
    processed_dir: Path = data_dir / "processed"
    processed_corpora_dir: Path = processed_dir / "corpora"

    train_path: Path = processed_corpora_dir / "train.jsonl"
    val_path: Path = processed_corpora_dir / "val.jsonl"
    test_path: Path = processed_corpora_dir / "test.jsonl"

    processed_dictionaries_dir: Path = (
        processed_dir / "dictionaries"
    )
    processed_dictionary_path: Path = (
        processed_dictionaries_dir / "dictionary.jsonl"
    )

    processed_lexicon_dir: Path = processed_dir / "lexicon"
    lexicon_path: Path = processed_lexicon_dir / "lexicon.jsonl"
    lexicon_readings_path: Path = (
        processed_lexicon_dir / "lexicon_readings.json"
    )

    # Dataset splitting
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 42

    # Tokenizers
    vi_tokenizer: Literal["whitespace"] = "whitespace"
    zh_tokenizer: Literal["character"] = "character"
    zh_use_hmm: bool = True

    # Vocabulary
    vocab_dir: Path = processed_dir / "vocab"
    vocab_path: Path = vocab_dir / "vocab.json"
    min_freq: int = 1
    max_vocab_size: int | None = None

    # Candidate set
    candidate_set_path: Path = (
        processed_dir / "candidate_set.json"
    )
    candidate_coverage_report_path: Path = (
        data_dir / "reports" / "candidate_coverage.txt"
    )

    # Direction
    direction: Literal[
        "vi_to_zh",
        "zh_to_vi",
        "both",
    ] = "both"

    # DataLoader
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = True
    drop_last: bool = False
