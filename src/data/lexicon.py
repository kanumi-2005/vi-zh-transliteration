"""Hán-Việt lexicon."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class LexiconEntry:
    """A lexicon entry."""

    hanzi: str
    readings: list[str]
    definition: str = ""


class Lexicon:
    """Manage Hán-Việt lexicon entries."""

    def __init__(self) -> None:
        self.entries: dict[str, LexiconEntry] = {}

        self.aligned_pairs = 0
        self.unaligned_pairs = 0

    def add_entry(
        self,
        hanzi: str,
        readings: list[str],
        definition: str = "",
    ) -> None:
        """Add or update a lexicon entry."""
        hanzi = hanzi.strip()
        definition = definition.strip()

        if not hanzi:
            return

        readings = list(dict.fromkeys(
            reading.strip()
            for reading in readings
            if reading.strip()
        ))

        if hanzi not in self.entries:
            self.entries[hanzi] = LexiconEntry(
                hanzi=hanzi,
                readings=[],
                definition=definition,
            )

        entry = self.entries[hanzi]

        for reading in readings:
            if reading not in entry.readings:
                entry.readings.append(reading)

        if definition and not entry.definition:
            entry.definition = definition

    def load_dictionary(self, path: str | Path) -> None:
        """Load entries from a processed dictionary."""
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                data = json.loads(line)

                self.add_entry(
                    hanzi=data["hanzi"],
                    readings=data["readings"],
                    definition=data.get("definition", ""),
                )

    def load_corpus(self, path: str | Path) -> None:
        """Extract character-reading pairs from a corpus."""
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                record = json.loads(line)

                hanzi = [
                    char
                    for char in record["zh"]
                    if not char.isspace()
                ]
                readings = record["vi"].split()

                if len(hanzi) != len(readings):
                    self.unaligned_pairs += 1
                    continue

                for char, reading in zip(hanzi, readings):
                    self.add_entry(
                        hanzi=char,
                        readings=[reading],
                    )

                self.aligned_pairs += 1

    def load_corpora(self, paths: list[str | Path]) -> None:
        """Load readings from multiple corpora."""
        for path in paths:
            self.load_corpus(path)

    def save_jsonl(self, path: str | Path) -> None:
        """Save lexicon entries to JSONL."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            for entry in self.entries.values():
                file.write(
                    json.dumps(asdict(entry), ensure_ascii=False)
                    + "\n"
                )

    def load_jsonl(self, path: str | Path) -> None:
        """Load entries from a JSONL file."""
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                data = json.loads(line)

                self.add_entry(
                    hanzi=data["hanzi"],
                    readings=data["readings"],
                    definition=data.get("definition", ""),
                )

    def __len__(self) -> int:
        """Return the number of lexicon entries."""
        return len(self.entries)

    def __contains__(self, hanzi: str) -> bool:
        """Check whether a Hanzi exists in the lexicon."""
        return hanzi in self.entries

    def __getitem__(self, hanzi: str) -> LexiconEntry:
        """Get a lexicon entry by Hanzi."""
        return self.entries[hanzi]
