import sys
from pathlib import Path

import pytest
import yaml

from sqlpilot import pipeline
from sqlpilot.data import read_json, write_json


@pytest.mark.parametrize(
    ("dpo_score", "selected", "base"),
    [(0.4, "dpo-0.3-eval", "merged-sft"), (0.2, "sft-eval", "cached")],
)
def test_full_pipeline_wires_beta_runs_exports_and_reports(
    tmp_path, monkeypatch, dpo_score, selected, base
):
    work = tmp_path / "full"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pipeline",
            "--model",
            "cached",
            "--work",
            str(work),
            "--full",
            "--llama-dir",
            "llama",
            "--quantizer",
            "llama-quantize",
        ],
    )
    commands = []

    def run(command, *, env, check):
        assert check and env["HF_HUB_OFFLINE"] == "1"
        commands.append(command)
        if "--predictions" in command:
            report = Path(command[command.index("--output") + 1])
            accuracy = dpo_score if report.stem == "dpo-0.3-eval" else 0.2
            write_json(report, {"overall": {"execution_accuracy": accuracy}})

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    monkeypatch.setattr(pipeline.platform, "platform", lambda: "test")
    pipeline.main()
    assert read_json(work / "reports/timing.json")["selected_evaluation"] == selected
    assert [cmd[cmd.index("--beta") + 1] for cmd in commands if "--beta" in cmd] == [
        "0.1",
        "0.3",
    ]
    register = next(cmd for cmd in commands if "register" in cmd)
    assert register[register.index("--base") + 1].endswith(base)
    assert any("gguf" in cmd and "--reference" in cmd for cmd in commands)


def test_quick_profile_preserves_frozen_slice_and_bounds_compute(tmp_path, monkeypatch):
    work = tmp_path / "quick"
    monkeypatch.setattr(
        sys, "argv", ["pipeline", "--model", "cached", "--work", str(work), "--quick"]
    )
    commands = []

    def run(command, *, env, check):
        assert check and env["HF_HUB_OFFLINE"] == "1"
        commands.append(command)
        if "--predictions" in command:
            output = Path(command[command.index("--output") + 1])
            write_json(output, {"overall": {"execution_accuracy": 0.0}})

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    monkeypatch.setattr(pipeline.platform, "platform", lambda: "test")
    pipeline.main()
    baseline = yaml.safe_load((work / "baseline.yaml").read_text())
    training = yaml.safe_load((work / "training.yaml").read_text())
    assert baseline["slice_size"] == 100
    assert training["steps"] == 8
    assert all("--limit" not in cmd for cmd in commands if "--predictions" in cmd)
    report = read_json(work / "reports/timing.json")
    assert report["profile"] == "quick" and report["device"] == "cpu"
    assert report["selected_evaluation"] == "sft-eval"
