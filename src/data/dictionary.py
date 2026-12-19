"""Hán-Việt dictionary."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class DictionaryEntry:
    """A dictionary entry."""

    hanzi: str
    readings: list[str]
    definition: str


class Dictionary:
    """Manage Hán-Việt dictionary entries."""

    def __init__(self) -> None:
        self.entries: dict[str, DictionaryEntry] = {}

    def add_entry(
        self,
        hanzi: str,
        readings: list[str],
        definition: str = "",
    ) -> None:
        """Add or update a dictionary entry."""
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
            self.entries[hanzi] = DictionaryEntry(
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

    def load_tab(self, path: str | Path) -> None:
        """Load dictionary from a TAB file."""
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.rstrip("\r\n")

                if not line.strip():
                    continue

                fields = line.split("\t", maxsplit=1)

                if len(fields) < 2:
                    continue

                hanzi = fields[0].strip()
                content = fields[1].strip()

                if not content.startswith("[") or "]" not in content:
                    continue

                reading, _, definition = content[1:].partition("]")

                readings = [
                    item.strip()
                    for item in reading.split(",")
                    if item.strip()
                ]

                self.add_entry(
                    hanzi=hanzi,
                    readings=readings,
                    definition=definition.strip(),
                )

    def save_jsonl(self, path: str | Path) -> None:
        """Save dictionary to a JSONL file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            for entry in self.entries.values():
                file.write(
                    json.dumps(asdict(entry), ensure_ascii=False)
                    + "\n"
                )

    def load_jsonl(self, path: str | Path) -> None:
        """Load dictionary from a JSONL file."""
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
        return len(self.entries)
