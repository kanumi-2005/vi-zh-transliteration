"""Build candidate mappings for constrained decoding."""

import json
from collections import defaultdict

from configs.data_config import DataConfig
from data.lexicon import Lexicon
from data.tokenizer import ChineseTokenizer, VietnameseTokenizer
from data.vocabulary import Vocabulary


def build_candidate_set(config: DataConfig) -> None:
    """Build and save bidirectional candidate mappings."""
    if not config.lexicon_path.is_file():
        raise FileNotFoundError(config.lexicon_path)

    if not config.vocab_path.is_file():
        raise FileNotFoundError(config.vocab_path)

    lexicon = Lexicon()
    lexicon.load_jsonl(config.lexicon_path)

    vocabulary = Vocabulary()
    vocabulary.load(config.vocab_path)

    vi_tokenizer = VietnameseTokenizer()
    zh_tokenizer = ChineseTokenizer()

    candidates = defaultdict(set)

    for entry in lexicon.entries.values():
        hanzi_tokens = zh_tokenizer.tokenize(entry.hanzi)

        for reading in entry.readings:
            reading_tokens = vi_tokenizer.tokenize(reading)

            if len(hanzi_tokens) != 1 or len(reading_tokens) != 1:
                continue

            hanzi = hanzi_tokens[0]
            vi = reading_tokens[0]

            hanzi_id = vocabulary.stoi.get(hanzi)
            vi_id = vocabulary.stoi.get(vi)

            if hanzi_id is None or vi_id is None:
                continue

            # Hán tự -> Hán-Việt reading.
            candidates[hanzi_id].add(vi_id)

            # Hán-Việt reading -> Hán tự.
            candidates[vi_id].add(hanzi_id)

    candidate_data = {
        "vocab_size": len(vocabulary),
        "candidates": {
            str(token_id): sorted(candidate_ids)
            for token_id, candidate_ids in sorted(candidates.items())
        },
    }

    output_path = config.candidate_set_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            candidate_data,
            file,
            ensure_ascii=False,
            indent=2,
        )

    total_mappings = sum(
        len(candidate_ids)
        for candidate_ids in candidates.values()
    )

    print("\n========== Candidate Set Summary ==========")
    print(f"Vocabulary size: {len(vocabulary):,}")
    print(f"Mapped tokens:   {len(candidates):,}")
    print(f"Total mappings:  {total_mappings:,}")
    print("-------------------------------------------")
    print(f"Input lexicon: {config.lexicon_path}")
    print(f"Input vocabulary: {config.vocab_path}")
    print(f"Output: {output_path}")
    print("===========================================")


def main() -> None:
    """Run candidate set construction."""
    build_candidate_set(DataConfig())


if __name__ == "__main__":
    main()
