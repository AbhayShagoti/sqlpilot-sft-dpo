import sys
from pathlib import Path

from sqlpilot import pipeline
from sqlpilot.data import read_json, write_json


def test_full_pipeline_wires_beta_runs_exports_and_reports(tmp_path, monkeypatch):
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
            accuracy = 0.4 if report.stem == "dpo-0.3-eval" else 0.2
            write_json(report, {"overall": {"execution_accuracy": accuracy}})

    monkeypatch.setattr(pipeline.subprocess, "run", run)
    monkeypatch.setattr(pipeline.platform, "platform", lambda: "test")
    pipeline.main()
    assert (
        read_json(work / "reports/timing.json")["selected_evaluation"] == "dpo-0.3-eval"
    )
    assert [cmd[cmd.index("--beta") + 1] for cmd in commands if "--beta" in cmd] == [
        "0.1",
        "0.3",
    ]
    register = next(cmd for cmd in commands if "register" in cmd)
    assert register[register.index("--base") + 1].endswith("merged-sft")
    assert any("gguf" in cmd and "--reference" in cmd for cmd in commands)
