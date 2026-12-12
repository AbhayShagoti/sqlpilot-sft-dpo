"""Prepare Spider data and evaluate a zero-shot model."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import yaml

from .baseline import Baseline, load_tokenizer
from .data import database_path, prepare, read_json, unpack, write_json
from .evaluation import compare, metrics
from .sft import train
from .sql import execute


class Generator(Protocol):
    def generate(
        self, prompts: list[list[dict[str, str]]]
    ) -> list[tuple[str, int, float]]: ...


def evaluate(
    rows: list[dict[str, Any]], model: Generator, root: Path, config: dict[str, Any]
) -> list[dict[str, Any]]:
    predictions = []
    batch_size = config["batch_size"]
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        generated = model.generate([row["prompt"] for row in batch])
        for row, (output, tokens, latency) in zip(batch, generated, strict=True):
            result = compare(
                database_path(root, row["db_id"]),
                row["query"],
                output,
                config["timeout"],
                config["row_cap"],
            )
            predictions.append(
                {
                    "id": row["id"],
                    "db_id": row["db_id"],
                    "difficulty": row["difficulty"],
                    "raw_output": output,
                    "gold_sql": row["query"],
                    "tokens": tokens,
                    "latency_ms": latency,
                    **result,
                }
            )
        print(f"Evaluated {len(predictions)}/{len(rows)} questions", flush=True)
    return predictions


def write_report(path: Path, report: dict[str, Any]) -> None:
    write_json(path, report)
    summary = [
        "| Scope | Questions | Execution accuracy | Exact string match | Valid SQL |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, scores in {
        "overall": report["overall"],
        **report["by_difficulty"],
    }.items():
        summary.append(
            f"| {name} | {scores['n']} | {scores['execution_accuracy']:.1%} | {scores['exact_match']:.1%} | {scores['valid_sql_rate']:.1%} |"
        )
    path.with_suffix(".md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def prompt_lengths(rows: list[dict[str, Any]], model: str) -> dict[str, int | float]:
    tokenizer = load_tokenizer(model)
    lengths: list[int] = []
    for start in range(0, len(rows), 128):
        prompts = [row["prompt"] for row in rows[start : start + 128]]
        encoded = tokenizer.apply_chat_template(
            prompts, tokenize=True, add_generation_prompt=True
        )
        lengths.extend(len(tokens) for tokens in encoded)
    lengths.sort()
    return {
        "n": len(lengths),
        "median": statistics.median(lengths),
        "p95": lengths[math.ceil(0.95 * len(lengths)) - 1],
        "max": lengths[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data", help="download and prepare Spider")
    commands.add_parser("check-gold", help="check the development reference queries")
    lengths = commands.add_parser(
        "prompt-lengths", help="measure token lengths of training prompts"
    )
    lengths.add_argument("--model", action="append", required=True)
    lengths.add_argument("--output", type=Path, required=True)
    sft = commands.add_parser("sft", help="train a LoRA adapter")
    sft.add_argument(
        "--training-config", type=Path, default=Path("configs/sft_small.yaml")
    )
    sft.add_argument("--model", help="local base model directory")
    sft.add_argument("--device", choices=["cpu", "cuda"])
    sft.add_argument("--output", type=Path, required=True)
    sft.add_argument("--report", type=Path, required=True)
    sft.add_argument(
        "--resume", action="store_true", help="Resume the last saved checkpoint"
    )
    baseline = commands.add_parser(
        "baseline", help="evaluate the base model or an adapter"
    )
    baseline.add_argument(
        "--model", help="Hugging Face model ID or local snapshot directory"
    )
    baseline.add_argument("--split", choices=["slice", "dev"], default="slice")
    baseline.add_argument("--output", type=Path, required=True)
    baseline.add_argument("--predictions", type=Path)
    baseline.add_argument(
        "--limit", type=int, help="evaluate just the first N examples"
    )
    baseline.add_argument("--device", choices=["cpu", "cuda"])
    baseline.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.command == "sft":
        train(
            args.training_config,
            args.output,
            args.report,
            args.model,
            args.device,
            resume=args.resume,
        )
        return
    raw_config = args.config.read_bytes()
    config = yaml.safe_load(raw_config)
    root, processed, frozen = (
        Path(config[key]) for key in ("spider_root", "processed", "frozen_slice")
    )

    if args.command == "data":
        unpack(
            config["archive_url"],
            config["archive_sha256"],
            Path(config["archive"]),
            root,
        )
        manifest = prepare(
            root,
            processed,
            frozen,
            config["seed"],
            config["slice_size"],
            config["validation_databases"],
        )
        manifest.update(source=config["archive_url"], sha256=config["archive_sha256"])
        write_json(Path("reports/data_manifest.json"), manifest)
        print(manifest["counts"])
        return

    if args.command == "check-gold":
        rows = read_json(processed / "dev.json")
        failures = {}
        for row in rows:
            result = execute(
                database_path(root, row["db_id"]),
                row["query"],
                config["timeout"],
                config["row_cap"],
            )
            if result.error:
                failures[row["id"]] = result.error
        print(json.dumps({"checked": len(rows), "failures": failures}, indent=2))
        if failures:
            raise SystemExit(1)
        return

    if args.command == "prompt-lengths":
        rows = read_json(processed / "train.json")
        write_json(
            args.output,
            {Path(model).name: prompt_lengths(rows, model) for model in args.model},
        )
        print(f"Report: {args.output}")
        return

    source = frozen if args.split == "slice" else processed / "dev.json"
    rows = read_json(source)
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        rows = rows[: args.limit]
    model_id = args.model or config["model"]
    device = args.device or config["device"]
    model = Baseline(
        model_id,
        device,
        config["threads"],
        config["max_new_tokens"],
        adapter=args.adapter,
    )
    predictions = evaluate(rows, model, root, config)
    model_path = Path(model_id)
    revision = model_path / "revision.txt"
    recorded_model = model_path.name if model_path.is_dir() else model_id
    adapter_info = {}
    if args.adapter:
        adapter_info = {
            "adapter": args.adapter.as_posix(),
            "adapter_sha256": hashlib.sha256(
                (args.adapter / "adapter_model.safetensors").read_bytes()
            ).hexdigest(),
        }
    write_report(
        args.output,
        {
            **adapter_info,
            "model": recorded_model,
            "split": args.split,
            "device": device,
            "limit": args.limit,
            "model_revision": revision.read_text().strip()
            if revision.exists()
            else None,
            "config_sha256": hashlib.sha256(raw_config).hexdigest(),
            "dataset_sha256": config["archive_sha256"],
            "evaluation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "git_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                check=False,
                capture_output=True,
                text=True,
            ).stdout.strip()
            or None,
            "timestamp": datetime.now(UTC).isoformat(),
            "overall": metrics(predictions),
            "by_difficulty": {
                bucket: metrics(
                    [row for row in predictions if row["difficulty"] == bucket]
                )
                for bucket in sorted({row["difficulty"] for row in predictions})
            },
        },
    )
    write_json(
        args.predictions
        or Path("outputs") / args.output.with_suffix(".predictions.json").name,
        predictions,
    )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
