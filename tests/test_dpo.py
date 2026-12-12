import sys
from types import SimpleNamespace

from sqlpilot import dpo
from sqlpilot.data import read_json, write_json


def test_dpo_trains_adapter_from_merged_reference(tmp_path, monkeypatch):
    pairs = tmp_path / "pairs.json"
    write_json(pairs, [{"prompt": "x", "chosen": "SELECT 1", "rejected": "SELECT 2"}])
    model = SimpleNamespace(config=SimpleNamespace(use_cache=True))

    class Trainer:
        def __init__(self, model, args, peft_config, train_dataset, **kwargs):
            assert args["beta"] == 0.3
            assert args["max_steps"] == 3
            assert len(train_dataset) == 1
            assert peft_config["task_type"] == "CAUSAL_LM"
            assert not model.config.use_cache
            self.state = SimpleNamespace(global_step=3, log_history=[])

        def train(self):
            return SimpleNamespace(training_loss=0.69)

        def save_model(self, path):
            pass

        def save_state(self):
            pass

    monkeypatch.setitem(
        sys.modules, "trl", SimpleNamespace(DPOConfig=dict, DPOTrainer=Trainer)
    )
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=dict))
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(Dataset=SimpleNamespace(from_list=list)),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(float32="float32", set_num_threads=lambda value: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            set_seed=lambda seed: None,
            AutoModelForCausalLM=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: model
            ),
        ),
    )
    monkeypatch.setattr(dpo, "load_tokenizer", lambda model: SimpleNamespace())
    report = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dpo",
            "train",
            "--model",
            "merged-sft",
            "--pairs",
            str(pairs),
            "--output",
            str(tmp_path / "adapter"),
            "--report",
            str(report),
            "--beta",
            "0.3",
            "--steps",
            "3",
        ],
    )
    dpo.main()
    assert read_json(report)["steps"] == 3
