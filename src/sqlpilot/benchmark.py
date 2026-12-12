"""Measure latency and accuracy with a fresh process for each backend."""

import argparse
import math
import platform
from pathlib import Path
from typing import Any

import yaml

from .__main__ import Generator, evaluate
from .baseline import Baseline
from .data import read_json, write_json
from .evaluation import metrics
from .export import GGUF


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    durations = sorted(row["latency_ms"] for row in rows)
    summary = metrics(rows)
    summary.update(
        p50_ms=durations[math.ceil(len(durations) * 0.50) - 1],
        p95_ms=durations[math.ceil(len(durations) * 0.95) - 1],
        tokens_per_second=sum(row["tokens"] for row in rows) * 1000 / sum(durations),
    )
    return summary


def main() -> None:
    import psutil

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--backend", choices=["torch", "onnx", "gguf"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--gguf-server", help="Optional llama-server HTTP URL")
    parser.add_argument(
        "--server-pid",
        type=int,
        help="Process ID of the local llama-server for memory measurement",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    config = yaml.safe_load(args.config.read_text())
    config["batch_size"] = 1
    rows = read_json(Path(config["frozen_slice"]))[: args.limit]
    model: Generator
    if args.backend == "gguf":
        if not args.tokenizer:
            parser.error("GGUF requires --tokenizer")
        model = GGUF(
            args.model,
            args.tokenizer,
            config["threads"],
            config["max_new_tokens"],
            server=args.gguf_server,
        )
    else:
        model = Baseline(
            args.model,
            "cpu",
            config["threads"],
            config["max_new_tokens"],
            backend=args.backend,
        )
    model.generate([rows[0]["prompt"]])
    scored = evaluate(rows, model, Path(config["spider_root"]), config)
    summary = summarize(scored)
    process = (
        psutil.Process(args.server_pid)
        if args.gguf_server and args.server_pid
        else psutil.Process()
    )
    path = Path(args.model)
    files = [path] if path.is_file() else list(path.rglob("*"))
    memory = process.memory_info() if not args.gguf_server or args.server_pid else None
    report: dict[str, Any] = {
        "backend": args.backend,
        "model": args.model,
        "machine": platform.platform(),
        "threads": config["threads"],
        "example_ids": [row["id"] for row in rows],
        "rss_bytes": memory.rss if memory else None,
        "peak_rss_bytes": getattr(memory, "peak_wset", None),
        "model_bytes": sum(file.stat().st_size for file in files if file.is_file()),
        "overall": summary,
    }
    if args.reference:
        reference = read_json(args.reference)
        if (
            reference["example_ids"] != report["example_ids"]
            or reference["threads"] != config["threads"]
        ):
            raise ValueError("Benchmark reference used different questions or threads")
        report["execution_accuracy_delta"] = (
            summary["execution_accuracy"] - reference["overall"]["execution_accuracy"]
        )
        report["p95_speedup"] = reference["overall"]["p95_ms"] / summary["p95_ms"]
    write_json(args.output, report)


if __name__ == "__main__":
    main()
