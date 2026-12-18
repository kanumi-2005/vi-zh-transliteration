"""Evaluate candidate-set coverage on validation and test corpora."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from configs.data_config import DataConfig

from data.corpus import Corpus


DIRECTIONS = ("vi_to_zh", "zh_to_vi")
SPLITS = ("val", "test")


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON file."""
    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}.")

    return data


def load_vocab(path: str | Path) -> dict[str, int]:
    """Load a vocabulary and create a token-to-ID mapping."""
    data = load_json(path)

    if "itos" not in data:
        raise ValueError(
            "Vocabulary file does not contain 'itos'."
        )

    itos = data["itos"]

    if not isinstance(itos, list):
        raise ValueError("'itos' must be a list.")

    if len(itos) != len(set(itos)):
        raise ValueError("Vocabulary contains duplicate tokens.")

    return {
        token: token_id
        for token_id, token in enumerate(itos)
    }


def load_candidate_set(
    path: str | Path,
) -> dict[int, set[int]]:
    """Load candidate IDs for each source token ID."""
    data = load_json(path)

    if "candidates" not in data:
        raise ValueError(
            "Candidate-set file does not contain 'candidates'."
        )

    raw_candidates = data["candidates"]

    if not isinstance(raw_candidates, dict):
        raise ValueError("'candidates' must be a JSON object.")

    return {
        int(token_id): {int(candidate_id) for candidate_id in candidate_ids}
        for token_id, candidate_ids in raw_candidates.items()
    }


def tokenize_zh(text: str) -> list[str]:
    """Tokenize Chinese text into individual characters."""
    return [
        char
        for word in text.strip().split()
        for char in word
    ]


def tokenize_vi(text: str) -> list[str]:
    """Tokenize Vietnamese text by whitespace."""
    return text.strip().split()


def check_pair(
    src_tokens: list[str],
    tgt_tokens: list[str],
    token_to_id: dict[str, int],
    candidates: dict[int, set[int]],
    direction: str,
    split: str,
    stats: dict,
    uncovered: dict,
) -> None:
    """Evaluate candidate coverage for an aligned token pair."""
    if len(src_tokens) != len(tgt_tokens):
        stats[split][direction]["unaligned"] += 1
        return

    result = stats[split][direction]
    missing_pairs = uncovered[split][direction]

    for src_token, tgt_token in zip(src_tokens, tgt_tokens):
        result["total"] += 1

        src_id = token_to_id.get(src_token)
        tgt_id = token_to_id.get(tgt_token)

        if src_id is None or tgt_id is None:
            result["unknown_vocab"] += 1
            missing_pairs[(src_token, tgt_token)] += 1
            continue

        if tgt_id in candidates.get(src_id, set()):
            result["covered"] += 1
        else:
            result["uncovered"] += 1
            missing_pairs[(src_token, tgt_token)] += 1


def process_corpus(
    path: str | Path,
    split: str,
    token_to_id: dict[str, int],
    candidates: dict[int, set[int]],
    stats: dict,
    uncovered: dict,
) -> None:
    """Evaluate candidate coverage for all entries in a corpus."""
    corpus = Corpus()
    corpus.load_jsonl(path)

    for entry in corpus.entries:
        zh_tokens = tokenize_zh(entry.zh)
        vi_tokens = tokenize_vi(entry.vi)

        if len(zh_tokens) != len(vi_tokens):
            stats[split]["unaligned_records"] += 1
            continue

        check_pair(
            src_tokens=vi_tokens,
            tgt_tokens=zh_tokens,
            token_to_id=token_to_id,
            candidates=candidates,
            direction="vi_to_zh",
            split=split,
            stats=stats,
            uncovered=uncovered,
        )

        check_pair(
            src_tokens=zh_tokens,
            tgt_tokens=vi_tokens,
            token_to_id=token_to_id,
            candidates=candidates,
            direction="zh_to_vi",
            split=split,
            stats=stats,
            uncovered=uncovered,
        )


def create_stats() -> dict:
    """Initialize coverage statistics."""
    return defaultdict(
        lambda: {
            "unaligned_records": 0,
            **{
                direction: Counter()
                for direction in DIRECTIONS
            },
        }
    )


def create_uncovered() -> dict:
    """Initialize counters for uncovered token pairs."""
    return defaultdict(
        lambda: {
            direction: Counter()
            for direction in DIRECTIONS
        }
    )


def print_report(
    stats: dict,
    uncovered: dict,
    top_k: int = 30,
) -> None:
    """Print candidate coverage statistics."""
    for split in SPLITS:
        print("\n" + "=" * 60)
        print(f"{split.upper()} CANDIDATE COVERAGE")
        print("=" * 60)

        print(
            f"Unaligned records: "
            f"{stats[split]['unaligned_records']}"
        )

        for direction in DIRECTIONS:
            result = stats[split][direction]

            total = result["total"]
            covered = result["covered"]
            missing = result["uncovered"]
            unknown = result["unknown_vocab"]

            coverage = (
                covered / total * 100
                if total > 0
                else 0.0
            )

            print(f"\nDirection: {direction}")
            print(f"Total: {total}")
            print(f"Covered: {covered}")
            print(f"Uncovered: {missing}")
            print(f"Unknown vocabulary: {unknown}")
            print(f"Coverage: {coverage:.2f}%")

            print(f"\nTop {top_k} uncovered pairs:")

            for (src, tgt), count in uncovered[
                split
            ][direction].most_common(top_k):
                print(f"  {src} -> {tgt}: {count}")


def save_uncovered(
    uncovered: dict,
    path: str | Path,
) -> None:
    """Save uncovered token pairs as a JSON report."""
    result = {}

    for split in SPLITS:
        result[split] = {}

        for direction in DIRECTIONS:
            result[split][direction] = [
                {
                    "source": src,
                    "target": tgt,
                    "count": count,
                }
                for (src, tgt), count in uncovered[
                    split
                ][direction].most_common()
            ]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nSaved: {path}")


def main() -> None:
    """Run candidate coverage evaluation."""
    config = DataConfig()

    # Load vocabulary and candidate set.
    token_to_id = load_vocab(config.vocab_path)
    candidates = load_candidate_set(config.candidate_set_path)

    # Initialize statistics.
    stats = create_stats()
    uncovered = create_uncovered()

    # Evaluate validation and test corpora.
    process_corpus(
        path=config.val_path,
        split="val",
        token_to_id=token_to_id,
        candidates=candidates,
        stats=stats,
        uncovered=uncovered,
    )

    process_corpus(
        path=config.test_path,
        split="test",
        token_to_id=token_to_id,
        candidates=candidates,
        stats=stats,
        uncovered=uncovered,
    )

    # Print and save reports.
    print_report(stats, uncovered)

    save_uncovered(
        uncovered=uncovered,
        path=config.candidate_coverage_report_path,
    )


if __name__ == "__main__":
    main()
