"""Train a LoRA preference adapter on top of merged SFT weights."""

import argparse
from pathlib import Path
from typing import Any

import yaml

from .baseline import load_tokenizer
from .data import read_json, write_json


def merge(base: str, adapter: Path, output: Path, device: str = "cpu") -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    PeftModel.from_pretrained(model, adapter).merge_and_unload(
        safe_merge=True
    ).save_pretrained(output)
    load_tokenizer(base).save_pretrained(output)


def train(args: argparse.Namespace, config: dict[str, Any]) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, set_seed
    from trl import DPOConfig, DPOTrainer

    use_gpu = args.device == "cuda"
    if use_gpu and not torch.cuda.is_available():
        raise ValueError("CUDA requires CUDA-enabled PyTorch")
    checkpoint = None
    if args.resume and args.output.exists():
        from transformers.trainer_utils import get_last_checkpoint

        checkpoint = get_last_checkpoint(str(args.output))
        if checkpoint is None:
            raise ValueError(f"No training checkpoint in {args.output}")
    elif args.output.exists():
        raise ValueError(f"Choose a fresh adapter directory: {args.output}")
    torch.set_num_threads(config["threads"])
    set_seed(config["seed"])
    rows = read_json(args.pairs)
    if not rows:
        raise ValueError("DPO requires preference pairs")
    tokenizer = load_tokenizer(args.model)
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16 if use_gpu else torch.float32
    )
    model.config.use_cache = False
    trainer = DPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(rows),
        args=DPOConfig(
            output_dir=str(args.output),
            beta=args.beta,
            max_steps=args.steps,
            max_length=config["max_length"],
            per_device_train_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation"],
            learning_rate=args.learning_rate,
            logging_steps=config["logging_steps"],
            disable_tqdm=True,
            save_strategy="steps" if args.resume else "no",
            save_steps=config.get("save_steps", 25),
            save_total_limit=2,
            report_to="none",
            seed=config["seed"],
            use_cpu=not use_gpu,
            fp16=use_gpu,
            bf16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            use_logits_to_keep=config.get("completion_logits_only", False),
        ),
        peft_config=LoraConfig(
            task_type="CAUSAL_LM",
            r=config["lora_rank"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=config["lora_dropout"],
            target_modules=config["target_modules"],
        ),
    )
    result = (
        trainer.train(resume_from_checkpoint=checkpoint)
        if checkpoint
        else trainer.train()
    )
    trainer.save_model(str(args.output))
    trainer.save_state()
    write_json(
        args.report,
        {
            "base": args.model,
            "beta": args.beta,
            "pairs": len(rows),
            "steps": trainer.state.global_step,
            "train_loss": result.training_loss,
            "history": trainer.state.log_history,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    merge_cmd = commands.add_parser("merge")
    merge_cmd.add_argument("--model", required=True)
    merge_cmd.add_argument("--adapter", type=Path, required=True)
    train_cmd = commands.add_parser("train")
    train_cmd.add_argument("--model", required=True)
    train_cmd.add_argument("--pairs", type=Path, required=True)
    train_cmd.add_argument(
        "--config", type=Path, default=Path("configs/sft_small.yaml")
    )
    train_cmd.add_argument("--beta", type=float, default=0.1)
    train_cmd.add_argument("--steps", type=int, default=20)
    train_cmd.add_argument("--learning-rate", type=float, default=1e-5)
    train_cmd.add_argument("--report", type=Path, required=True)
    train_cmd.add_argument(
        "--resume", action="store_true", help="Save and resume checkpoints"
    )
    for command in (merge_cmd, train_cmd):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.command == "merge":
        merge(args.model, args.adapter, args.output, args.device)
    else:
        if args.beta <= 0 or args.steps < 1 or args.learning_rate <= 0:
            parser.error("Beta, steps, and learning rate must be positive")
        train(args, yaml.safe_load(args.config.read_text()))


if __name__ == "__main__":
    main()
