import pytest

from sqlpilot.tracking import check_candidate


def report(accuracy, digest="slice"):
    return {
        "split": "slice",
        "limit": None,
        "overall": {"n": 100, "execution_accuracy": accuracy},
        "evaluation_sha256": digest,
        "dataset_sha256": "spider",
    }


def test_gate_accepts_ties_and_rejects_regressions_or_incompatible_data():
    check_candidate(report(0.2), report(0.2))
    with pytest.raises(ValueError, match="below"):
        check_candidate(report(0.1), report(0.2))
    with pytest.raises(ValueError, match="differ"):
        check_candidate(report(0.9, "other"), report(0.2))
