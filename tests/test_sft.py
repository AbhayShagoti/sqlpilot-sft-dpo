import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sqlpilot import sft
from sqlpilot.data import read_json, write_json


class Tokenizer:
    def apply_chat_template(self, messages, tokenize):
        assert tokenize
        return messages[-1]["content"].split()


def test_qwen_completion_logits_preserve_loss_with_padding():
    if os.environ.get("SQLPILOT_REQUIRE_LOGITS_TEST") == "1":
        import torch
        import transformers
    else:
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")
    torch.manual_seed(42)
    model = transformers.Qwen2ForCausalLM(
        transformers.Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    ).eval()
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]]),
        "labels": torch.tensor(
            [[-100, -100, -100, -100, 5, 6], [-100, -100, -100, 10, 11, -100]]
        ),
    }
    optimized = sft.completion_logits_inputs(inputs)
    assert optimized["logits_to_keep"] == 4
    with torch.inference_mode():
        expected = model(**inputs)
        actual = model(**optimized)
    torch.testing.assert_close(expected.loss, actual.loss)
    torch.testing.assert_close(expected.logits[:, -4:], actual.logits)


def test_training_reads_only_train_and_validation(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""model: test/model
revision: reference
processed: '{tmp_path.as_posix()}'
seed: 42
device: cpu
threads: 1
train_examples: 1
validation_examples: 1
max_length: 4
steps: 1
batch_size: 1
gradient_accumulation: 1
learning_rate: 0.0003
logging_steps: 1
lora_rank: 2
lora_alpha: 4
lora_dropout: 0
target_modules: [q_proj]
"""
    )
    for split in ("train", "validation"):
        write_json(
            tmp_path / f"{split}.json",
            [
                {"prompt": [{"role": "user", "content": split}], "query": "SELECT 1"},
            ],
        )
    write_json(tmp_path / "dev.json", [{"unexpected": "Do not read dev"}])
    model = SimpleNamespace(config=SimpleNamespace(use_cache=True))

    class Trainer:
        def __init__(self, train_dataset, eval_dataset, args, **kwargs):
            assert args["completion_only_loss"]
            assert train_dataset[0]["prompt"][0]["content"] == "train"
            assert eval_dataset[0]["prompt"][0]["content"] == "validation"
            assert train_dataset[0]["completion"] == [
                {"role": "assistant", "content": "SELECT 1"}
            ]
            self.model = SimpleNamespace(print_trainable_parameters=lambda: None)
            self.state = SimpleNamespace(global_step=0, log_history=[])

        def evaluate(self):
            return {"eval_loss": 2.0 - self.state.global_step}

        def train(self):
            self.state.global_step = 1
            return SimpleNamespace(training_loss=1.0)

        def save_model(self, output):
            folder = tmp_path / output
            folder.mkdir()
            (folder / "adapter_model.safetensors").write_bytes(b"adapter")

        def save_state(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(Dataset=SimpleNamespace(from_list=list)),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(float32="float32", set_num_threads=lambda count: None),
    )
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=dict))
    monkeypatch.setitem(
        sys.modules, "trl", SimpleNamespace(SFTConfig=dict, SFTTrainer=Trainer)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModelForCausalLM=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: model
            ),
            set_seed=lambda seed: None,
        ),
    )
    monkeypatch.setattr(sft, "load_tokenizer", lambda *args, **kwargs: Tokenizer())

    report = tmp_path / "report.json"
    sft.train(config_path, tmp_path / "adapter", report, None, None)
    assert not model.config.use_cache
    result = read_json(report)
    assert result["train_steps"] == 1
    assert result["validation_loss_before"] > result["validation_loss_after"]
    assert result["adapter_sha256"]


def test_ci_requires_the_qwen_logits_check():
    text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "SQLPILOT_REQUIRE_LOGITS_TEST" in text
    assert "https://download.pytorch.org/whl/cpu" in text
    assert "torch==2.15.0+cpu" in text
