import sys
from types import SimpleNamespace

from test_data import create_spider

from sqlpilot import preferences
from sqlpilot.data import read_json, write_json
from sqlpilot.preferences import choose_pair


def test_prefers_an_executable_negative_and_uses_gold_if_needed():
    good = {"sql": "SELECT 1", "correct": True, "valid": True}
    wrong = {"sql": "SELECT 2", "correct": False, "valid": True}
    invalid = {"sql": "invalid", "correct": False, "valid": False}
    assert choose_pair([], "SELECT 1", [good]) is None
    assert choose_pair([], "SELECT 1", [invalid, wrong]) == choose_pair(
        [], "SELECT 1", [invalid, good, wrong]
    )
    pair = choose_pair([], "SELECT 1", [invalid, wrong])
    assert pair["rejected"][0]["content"] == "SELECT 2"


def test_mining_checks_candidates_on_the_training_database(tmp_path, monkeypatch):
    create_spider(tmp_path)
    rows = read_json(tmp_path / "train_spider.json")
    rows = [
        {**row, "id": f"train-{index}", "prompt": []} for index, row in enumerate(rows)
    ]
    write_json(tmp_path / "train.json", rows)
    config = tmp_path / "config.yaml"
    config.write_text(
        f"processed: '{tmp_path.as_posix()}'\nspider_root: '{tmp_path.as_posix()}'\n"
        "threads: 1\nmax_new_tokens: 16\ntimeout: 1\nrow_cap: 10\n"
    )
    pairs = tmp_path / "pairs.json"
    report = tmp_path / "report.json"
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"fixture")

    class FakeModel:
        torch = SimpleNamespace(manual_seed=lambda seed: None)

        def __init__(self, *args, **kwargs):
            pass

        def generate(self, prompts, **kwargs):
            return [("SELECT count(*) FROM items", 6, 1.0), ("SELECT 3", 2, 1.0)]

    monkeypatch.setattr(preferences, "Baseline", FakeModel)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "preferences",
            "--config",
            str(config),
            "--model",
            "fixture",
            "--adapter",
            str(adapter),
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
            "--candidates",
            "2",
            "--output",
            str(pairs),
            "--report",
            str(report),
        ],
    )
    preferences.main()
    assert read_json(report)["pass_at_k"] == 1
    assert read_json(pairs)[0]["rejected"][0]["content"] == "SELECT 3"
    expected_report = read_json(report)
    expected_pairs = read_json(pairs)

    def unexpected_generation(*args, **kwargs):
        raise AssertionError("Completed questions must be loaded from checkpoints")

    monkeypatch.setattr(FakeModel, "generate", unexpected_generation)
    preferences.main()
    assert read_json(report) == expected_report
    assert read_json(pairs) == expected_pairs
