import pytest

from sqlpilot.ablation import paired_outcomes


def test_paired_wins_losses_and_ties():
    before = [
        {"id": "x", "correct": False},
        {"id": "y", "correct": True},
        {"id": "z", "correct": True},
    ]
    after = [
        {"id": "z", "correct": True},
        {"id": "x", "correct": True},
        {"id": "y", "correct": False},
    ]
    assert paired_outcomes(before, after) == {
        "wins": 1,
        "losses": 1,
        "ties": 1,
        "win_rate": 0.5,
    }
    with pytest.raises(ValueError, match="question IDs"):
        paired_outcomes(before, after[:2])
