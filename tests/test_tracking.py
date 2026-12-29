import hashlib
import sys
from pathlib import Path

import pytest

from sqlpilot.data import read_json, write_json
from sqlpilot.tracking import check_candidate, main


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


def test_gate_treats_lf_and_crlf_slice_hashes_as_the_same_dataset():
    raw = Path("eval/dev_slice_100.json").read_bytes()
    lf = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    canonical = hashlib.sha256(lf).hexdigest()
    historical = hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()
    published = read_json(Path("reports/sft_smollm2_slice.json"))
    assert published["evaluation_sha256"] == historical
    check_candidate(report(0.2, canonical), report(0.2, historical))
    check_candidate(
        {
            **report(0.07, canonical),
            "dataset_sha256": published["dataset_sha256"],
        },
        published,
    )
    with pytest.raises(ValueError, match="evaluation_sha256"):
        check_candidate(report(0.9, "0" * 64), report(0.2, historical))


def test_registry_stages_promotes_and_rejects_a_weaker_adapter(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///registry.db")
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    weights = b"fixture weights"
    (adapter / "adapter_model.safetensors").write_bytes(weights)
    candidate = tmp_path / "candidate.json"
    weaker = tmp_path / "weaker.json"
    digest = hashlib.sha256(weights).hexdigest()
    write_json(candidate, {**report(0.2), "adapter_sha256": digest})
    write_json(weaker, {**report(0.1), "adapter_sha256": digest})

    def command(*argv):
        monkeypatch.setattr(sys, "argv", ["tracking", *argv])
        main()

    command(
        "register",
        "--report",
        str(candidate),
        "--stage",
        "test",
        "--adapter",
        str(adapter),
        "--base",
        "fixture",
    )
    registered = read_json(candidate)
    assert registered["mlflow_run_id"]
    command("promote", "--version", str(registered["registered_version"]))
    with pytest.raises(ValueError, match="below"):
        command(
            "register",
            "--report",
            str(weaker),
            "--stage",
            "test",
            "--adapter",
            str(adapter),
            "--base",
            "fixture",
        )
    command("gate", "--report", str(candidate), "--champion", str(weaker))
    command("log", "--report", str(weaker), "--stage", "test-log")
    assert read_json(weaker)["mlflow_run_id"]
    with pytest.raises(ValueError, match="Only the staged"):
        command("promote", "--version", "999")
