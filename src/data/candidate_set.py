"""Candidate set for constrained decoding."""

import json
from pathlib import Path

import torch


class CandidateSet:
    """Manage valid output candidates for each token."""

    def __init__(self, path: str | Path) -> None:
        """Load candidate mappings and build lookup tables."""
        path = Path(path)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        self.vocab_size = data["vocab_size"]
        candidates = data["candidates"]

        max_candidates = max(
            (len(ids) for ids in candidates.values()),
            default=0,
        )

        # Build padded candidate lookup tables.
        self.lookup = torch.zeros(
            self.vocab_size,
            max_candidates,
            dtype=torch.long,
        )

        self.valid = torch.zeros(
            self.vocab_size,
            max_candidates,
            dtype=torch.bool,
        )

        for token_id, candidate_ids in candidates.items():
            token_id = int(token_id)

            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"Invalid token ID: {token_id}")

            if not candidate_ids:
                continue

            count = len(candidate_ids)

            if any(
                not 0 <= candidate_id < self.vocab_size
                for candidate_id in candidate_ids
            ):
                raise ValueError(
                    f"Invalid candidate IDs for token {token_id}."
                )

            self.lookup[token_id, :count] = torch.tensor(
                candidate_ids,
                dtype=torch.long,
            )

            self.valid[token_id, :count] = True

    def to(self, device: torch.device | str) -> "CandidateSet":
        """Move lookup tables to the specified device."""
        self.lookup = self.lookup.to(device)
        self.valid = self.valid.to(device)
        return self

    def get_candidates(
        self,
        token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get candidate IDs and validity masks for token IDs."""
        return (
            self.lookup[token_ids],
            self.valid[token_ids],
        )
