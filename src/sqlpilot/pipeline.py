"""Run the offline SQLPilot stages in order and record wall-clock times."""

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from .data import read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Cached Hugging Face snapshot directory"
    )
    parser.add_argument("--work", type=Path, default=Path("outputs/pipeline-small"))
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--quick", action="store_true", help="Use the bounded CPU acceptance profile"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--llama-dir", type=Path)
    parser.add_argument("--quantizer", type=Path)
    args = parser.parse_args()
    if args.quick and args.full:
        parser.error("--quick and --full are mutually exclusive")
    pipeline_started = time.monotonic()
    args.work.mkdir(parents=True)
    reports = args.work / "reports"
    timings: dict[str, float] = {}
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    train_config = "configs/sft_full.yaml" if args.full else "configs/sft_small.yaml"
    baseline_config = "configs/baseline.yaml"
    mining_examples = 2000 if args.full else 50
    dpo_steps = 100 if args.full else 20
    benchmark_limit = 20
    if args.quick:
        profile = yaml.safe_load(Path("configs/pipeline_quick.yaml").read_text())
        for source, overrides, destination in (
            (baseline_config, profile["generation"], args.work / "baseline.yaml"),
            (train_config, profile["training"], args.work / "training.yaml"),
        ):
            settings = yaml.safe_load(Path(source).read_text())
            settings.update(overrides)
            destination.write_text(yaml.safe_dump(settings), encoding="utf-8")
        baseline_config = str(args.work / "baseline.yaml")
        train_config = str(args.work / "training.yaml")
        mining_examples = profile["mining_examples"]
        dpo_steps = profile["dpo_steps"]
        benchmark_limit = profile["benchmark_examples"]

    def stage(name: str, module: str, *options: str) -> None:
        print(f"Running {name}", flush=True)
        started = time.monotonic()
        subprocess.run([sys.executable, "-m", module, *options], env=env, check=True)
        timings[name] = time.monotonic() - started

    def report(name: str) -> str:
        return str(reports / f"{name}.json")

    def predictions(name: str) -> str:
        return str(args.work / "predictions" / f"{name}.json")

    def log(name: str) -> None:
        stage(
            f"log-{name}",
            "sqlpilot.tracking",
            "log",
            "--stage",
            name,
            "--report",
            report(name),
        )

    def evaluate(name: str, model: str, adapter: str | None = None) -> None:
        extra = ("--adapter", adapter) if adapter else ()
        stage(
            name,
            "sqlpilot",
            "--config",
            baseline_config,
            "baseline",
            "--model",
            model,
            *extra,
            "--device",
            args.device,
            "--output",
            report(name),
            "--predictions",
            predictions(name),
        )
        log(name)

    sft = str(args.work / "sft")
    merged_sft = str(args.work / "merged-sft")
    pairs = str(args.work / "pairs.json")
    stage("data", "sqlpilot", "data")
    stage("check-gold", "sqlpilot", "check-gold")
    evaluate("baseline", args.model)
    stage(
        "sft",
        "sqlpilot",
        "sft",
        "--model",
        args.model,
        "--device",
        args.device,
        "--training-config",
        train_config,
        "--output",
        sft,
        "--report",
        report("sft"),
    )
    log("sft")
    evaluate("sft-eval", args.model, sft)
    stage(
        "preferences",
        "sqlpilot.preferences",
        "--config",
        baseline_config,
        "--model",
        args.model,
        "--adapter",
        sft,
        "--device",
        args.device,
        "--examples",
        str(mining_examples),
        "--output",
        pairs,
        "--report",
        report("preferences"),
    )
    log("preferences")
    stage(
        "merge-sft",
        "sqlpilot.dpo",
        "merge",
        "--model",
        args.model,
        "--adapter",
        sft,
        "--output",
        merged_sft,
    )
    candidates: list[tuple[float, str, str]] = []
    for beta in ("0.1", "0.3") if args.full else ("0.1",):
        name = f"dpo-{beta}"
        adapter = str(args.work / name)
        stage(
            name,
            "sqlpilot.dpo",
            "train",
            "--model",
            merged_sft,
            "--pairs",
            pairs,
            "--device",
            args.device,
            "--config",
            train_config,
            "--steps",
            str(dpo_steps),
            "--beta",
            beta,
            "--output",
            adapter,
            "--report",
            report(name),
        )
        log(name)
        evaluate(name + "-eval", merged_sft, adapter)
        score = read_json(Path(report(name + "-eval")))["overall"]["execution_accuracy"]
        candidates.append((score, adapter, name + "-eval"))
    stage(
        "ablation",
        "sqlpilot.ablation",
        "--reference",
        predictions("sft-eval"),
        *(
            argument
            for _, _, name in candidates
            for argument in ("--candidate", predictions(name))
        ),
        "--output",
        report("ablation"),
    )
    log("ablation")
    # Stage the best measured adapter. A registered champion still gates promotion.
    sft_score = read_json(Path(report("sft-eval")))["overall"]["execution_accuracy"]
    candidates.append((sft_score, sft, "sft-eval"))
    _, adapter, evaluation = max(
        candidates, key=lambda candidate: (candidate[0], candidate[1] == sft)
    )
    base = args.model if adapter == sft else merged_sft
    stage(
        "gate",
        "sqlpilot.tracking",
        "gate",
        "--report",
        report(evaluation),
        "--champion",
        report("sft-eval"),
    )
    stage(
        "register",
        "sqlpilot.tracking",
        "register",
        "--stage",
        evaluation,
        "--report",
        report(evaluation),
        "--adapter",
        adapter,
        "--base",
        base,
    )

    merged = str(args.work / "merged")
    onnx = str(args.work / "onnx")
    stage(
        "merge",
        "sqlpilot.dpo",
        "merge",
        "--model",
        base,
        "--adapter",
        adapter,
        "--output",
        merged,
    )
    stage(
        "onnx",
        "sqlpilot.export",
        "onnx",
        "--model",
        merged,
        "--output",
        onnx,
        "--report",
        report("onnx"),
    )
    log("onnx")
    gguf = str(args.work / "gguf")
    gguf_options = (
        ("--llama-dir", str(args.llama_dir), "--quantizer", str(args.quantizer))
        if args.llama_dir and args.quantizer
        else ()
    )
    stage(
        "gguf",
        "sqlpilot.export",
        "gguf",
        "--model",
        merged,
        "--output",
        gguf,
        "--report",
        report("gguf"),
        *gguf_options,
    )
    log("gguf")
    for backend, model in (("torch", merged), ("onnx", str(Path(onnx) / "int8"))):
        reference = ("--reference", report("bench-torch")) if backend == "onnx" else ()
        stage(
            f"bench-{backend}",
            "sqlpilot.benchmark",
            "--config",
            baseline_config,
            "--limit",
            str(benchmark_limit),
            "--backend",
            backend,
            "--model",
            model,
            "--output",
            report(f"bench-{backend}"),
            *reference,
        )
        log(f"bench-{backend}")
    if gguf_options:
        stage(
            "bench-gguf",
            "sqlpilot.benchmark",
            "--config",
            baseline_config,
            "--limit",
            str(benchmark_limit),
            "--backend",
            "gguf",
            "--model",
            str(Path(gguf) / "model-Q4_K_M.gguf"),
            "--tokenizer",
            merged,
            "--output",
            report("bench-gguf"),
            "--reference",
            report("bench-torch"),
        )
        log("bench-gguf")
    summary: dict[str, Any] = {
        "machine": platform.platform(),
        "stages_seconds": timings,
        "total_seconds": time.monotonic() - pipeline_started,
        "profile": "quick" if args.quick else "full" if args.full else "small",
        "device": args.device,
        "mining_examples": mining_examples,
        "dpo_steps": dpo_steps,
        "benchmark_examples": benchmark_limit,
        "selected_evaluation": evaluation,
    }
    write_json(Path(report("timing")), summary)
    log("timing")


if __name__ == "__main__":
    main()
