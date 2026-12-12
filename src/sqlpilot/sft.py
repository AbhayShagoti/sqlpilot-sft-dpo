"""Fine-tune a LoRA adapter on the SQL completions in Spider."""

import hashlib
import random
from pathlib import Path
from typing import Any

import yaml

from .baseline import load_tokenizer
from .data import read_json, write_json


def training_examples(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    limit: int | None,
    seed: int,
) -> tuple[list[dict[str, Any]], int]:
    shuffled = random.Random(seed).sample(rows, len(rows))
    examples = []
    too_long = 0
    for row in shuffled:
        prompt = row["prompt"]
        completion = [{"role": "assistant", "content": row["query"]}]
        tokens = tokenizer.apply_chat_template(prompt + completion, tokenize=True)
        if len(tokens) > max_length:
            too_long += 1
            continue
        examples.append({"prompt": prompt, "completion": completion})
        if limit is not None and len(examples) == limit:
            break
    if not examples:
        raise ValueError("No examples fit the configured sequence length")
    return examples, too_long


def completion_logits_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    labels = inputs["labels"]
    supervised = labels.ne(-100).any(dim=0).nonzero(as_tuple=True)[0]
    if supervised.numel() == 0:
        return inputs
    # The token before the first SQL token predicts that first token.
    start = max(0, int(supervised[0].item()) - 1)
    return {
        **inputs,
        "labels": labels[:, start:],
        "logits_to_keep": labels.shape[1] - start,
    }


def train(
    config_path: Path,
    output: Path,
    report: Path,
    model_path: str | None,
    device: str | None,
    *,
    resume: bool = False,
) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, set_seed
    from trl import SFTConfig, SFTTrainer

    checkpoint = None
    if resume:
        from transformers.trainer_utils import get_last_checkpoint

        checkpoint = get_last_checkpoint(str(output)) if output.is_dir() else None
        if checkpoint is None:
            raise ValueError(f"No training checkpoint found in {output}")
    elif output.exists():
        raise ValueError(f"Choose a fresh adapter directory: {output}")
    raw = config_path.read_bytes()
    config = yaml.safe_load(raw)
    base = model_path or config["model"]
    revision = config["revision"] if model_path is None else None
    device = device or config["device"]
    use_gpu = device == "cuda"
    if use_gpu and not torch.cuda.is_available():
        raise ValueError("CUDA requires a CUDA-enabled PyTorch install and GPU")

    torch.set_num_threads(config["threads"])
    set_seed(config["seed"])
    tokenizer = load_tokenizer(base, revision=revision)
    tokenizer.padding_side = "right"
    processed = Path(config["processed"])
    splits = {}
    skipped = {}
    for split in ("train", "validation"):
        splits[split], skipped[split] = training_examples(
            read_json(processed / f"{split}.json"),
            tokenizer,
            config["max_length"],
            config[f"{split}_examples"],
            config["seed"],
        )

    model = AutoModelForCausalLM.from_pretrained(
        base, revision=revision, dtype=torch.float16 if use_gpu else torch.float32
    )
    model.config.use_cache = False
    trainer_class = SFTTrainer
    if config.get("completion_logits_only"):
        from transformers import Trainer

        if model.config.model_type != "qwen2":
            raise ValueError("Completion-only logits are enabled for Qwen2 models")

        class QwenSFTTrainer(SFTTrainer):  # type: ignore[misc]
            def compute_loss(
                self,
                model: Any,
                inputs: dict[str, Any],
                return_outputs: bool = False,
                num_items_in_batch: Any = None,
            ) -> Any:
                # TRL's auxiliary token metrics expect logits for the entire prompt.
                return Trainer.compute_loss(
                    self,
                    model,
                    completion_logits_inputs(inputs),
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

        trainer_class = QwenSFTTrainer
    trainer = trainer_class(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(splits["train"]),
        eval_dataset=Dataset.from_list(splits["validation"]),
        args=SFTConfig(
            output_dir=str(output),
            max_length=config["max_length"],
            completion_only_loss=True,
            max_steps=config["steps"] or -1,
            num_train_epochs=1,
            per_device_train_batch_size=config["batch_size"],
            per_device_eval_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation"],
            learning_rate=config["learning_rate"],
            logging_steps=config["logging_steps"],
            disable_tqdm=True,
            seed=config["seed"],
            use_cpu=not use_gpu,
            fp16=use_gpu,
            bf16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="no",
            save_strategy="steps" if config.get("save_steps") else "no",
            save_steps=config.get("save_steps", 500),
            save_total_limit=2,
            prediction_loss_only=True,
            report_to="none",
        ),
        peft_config=LoraConfig(
            task_type="CAUSAL_LM",
            r=config["lora_rank"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=config["target_modules"],
        ),
    )
    trainer.model.print_trainable_parameters()
    before = trainer.evaluate()["eval_loss"]
    result = (
        trainer.train(resume_from_checkpoint=checkpoint)
        if checkpoint
        else trainer.train()
    )
    after = trainer.evaluate()["eval_loss"]
    trainer.save_model(str(output))
    trainer.save_state()
    local_revision = Path(base) / "revision.txt"
    write_json(
        report,
        {
            "model": config["model"] if model_path is None else Path(base).name,
            "model_revision": local_revision.read_text().strip()
            if local_revision.is_file()
            else revision,
            "adapter": output.as_posix(),
            "adapter_sha256": hashlib.sha256(
                (output / "adapter_model.safetensors").read_bytes()
            ).hexdigest(),
            "config_sha256": hashlib.sha256(raw).hexdigest(),
            "device": device,
            "examples": {split: len(rows) for split, rows in splits.items()},
            "skipped_over_length": skipped,
            "train_steps": trainer.state.global_step,
            "train_loss": result.training_loss,
            "validation_loss_before": before,
            "validation_loss_after": after,
            "history": trainer.state.log_history,
        },
    )
