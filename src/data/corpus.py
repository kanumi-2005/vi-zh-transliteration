"""Corpus data structure and I/O."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class CorpusEntry:
    """An aligned Hán Nôm–Quốc ngữ sentence pair."""

    zh: str
    vi: str
    book: str
    line: int


class Corpus:
    """Manage a collection of corpus entries."""

    def __init__(self) -> None:
        self.entries: list[CorpusEntry] = []

    def add_entry(
        self,
        zh: str,
        vi: str,
        book: str,
        line: int,
    ) -> None:
        """Add a sentence pair."""
        self.entries.append(
            CorpusEntry(
                zh=zh,
                vi=vi,
                book=book,
                line=line,
            )
        )

    def extend(self, entries: list[CorpusEntry]) -> None:
        """Append multiple sentence pairs."""
        self.entries.extend(entries)

    def save_jsonl(self, path: str | Path) -> None:
        """Save corpus entries to JSONL."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            for entry in self.entries:
                file.write(
                    json.dumps(asdict(entry), ensure_ascii=False)
                    + "\n"
                )

    def load_jsonl(self, path: str | Path) -> None:
        """Load corpus entries from JSONL."""
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    data = json.loads(line)
                    entry = CorpusEntry(**data)
                except (json.JSONDecodeError, TypeError, KeyError) as error:
                    raise ValueError(
                        f"Invalid corpus entry at {path}:{line_number}"
                    ) from error

                self.entries.append(entry)

    def __len__(self) -> int:
        return len(self.entries)
