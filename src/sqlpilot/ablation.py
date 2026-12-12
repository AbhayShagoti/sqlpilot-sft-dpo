"""Compare paired execution outcomes across training stages."""

import argparse
from pathlib import Path
from typing import Any

from .data import read_json, write_json


def paired_outcomes(
    reference: list[dict[str, Any]], candidate: list[dict[str, Any]]
) -> dict[str, int | float | None]:
    base = {row["id"]: bool(row["correct"]) for row in reference}
    next_scores = {row["id"]: bool(row["correct"]) for row in candidate}
    if (
        len(base) != len(reference)
        or len(next_scores) != len(candidate)
        or base.keys() != next_scores.keys()
    ):
        raise ValueError(
            "Ablation predictions have different or duplicate question IDs"
        )
    wins = sum(not base[key] and next_scores[key] for key in base)
    losses = sum(base[key] and not next_scores[key] for key in base)
    return {
        "wins": wins,
        "losses": losses,
        "ties": len(base) - wins - losses,
        "win_rate": wins / (wins + losses) if wins + losses else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = read_json(args.reference)
    write_json(
        args.output,
        {
            path.name: paired_outcomes(reference, read_json(path))
            for path in args.candidate
        },
    )


if __name__ == "__main__":
    main()
