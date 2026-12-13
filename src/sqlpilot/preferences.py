"""Mine SQL preferences from model outputs on training databases."""

import argparse
import hashlib
import random
from pathlib import Path
from typing import Any

import yaml

from .baseline import Baseline
from .data import database_path, read_json, write_json
from .evaluation import compare


def choose_pair(
    prompt: list[dict[str, str]], gold: str, candidates: list[dict[str, Any]]
) -> dict[str, Any] | None:
    good = [candidate["sql"] for candidate in candidates if candidate["correct"]]
    bad = [
        candidate
        for candidate in candidates
        if not candidate["correct"] and candidate["sql"]
    ]
    if not bad:
        return None
    rejected = max(bad, key=lambda candidate: candidate["valid"])["sql"]
    chosen = good[0] if good else gold.strip()
    if chosen == rejected:
        return None
    return {
        "prompt": prompt,
        "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--examples", type=int, default=50)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    if args.examples < 1 or args.candidates < 2:
        parser.error("Need at least one example and two candidates")
    config = yaml.safe_load(args.config.read_text())
    rows = read_json(Path(config["processed"]) / "train.json")
    rows = random.Random(args.seed).sample(rows, min(args.examples, len(rows)))
    if args.checkpoint_dir:
        manifest = {
            "model": args.model,
            "adapter_sha256": hashlib.sha256(
                (args.adapter / "adapter_model.safetensors").read_bytes()
            ).hexdigest(),
            "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "ids": [row["id"] for row in rows],
            "candidates": args.candidates,
            "seed": args.seed,
            "device": args.device,
        }
        manifest_path = args.checkpoint_dir / "manifest.json"
        if manifest_path.exists() and read_json(manifest_path) != manifest:
            parser.error("Checkpoint settings differ from this run")
        write_json(manifest_path, manifest)
    model = Baseline(
        args.model,
        args.device,
        config["threads"],
        config["max_new_tokens"],
        adapter=args.adapter,
    )
    model.torch.manual_seed(args.seed)
    pairs = []
    samples = []
    gold_errors = {}
    gold_fallbacks = 0
    for index, row in enumerate(rows):
        checkpoint = (
            args.checkpoint_dir / f"{index}.json" if args.checkpoint_dir else None
        )
        if checkpoint and checkpoint.is_file():
            saved = read_json(checkpoint)
            if "error" in saved:
                gold_errors[row["id"]] = saved["error"]
            else:
                samples.append(saved["sample"])
                if saved["pair"]:
                    pairs.append(saved["pair"])
                    gold_fallbacks += saved["fallback"]
            continue
        if checkpoint:
            model.torch.manual_seed(args.seed + index)
        generated = model.generate(
            [row["prompt"]],
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            num_return_sequences=args.candidates,
        )
        db = database_path(Path(config["spider_root"]), row["db_id"])
        labeled = {}
        try:
            for raw, _, _ in generated:
                candidate = compare(
                    db, row["query"], raw, config["timeout"], config["row_cap"]
                )
                labeled[candidate["sql"]] = candidate
        except ValueError as error:
            gold_errors[row["id"]] = str(error)
            if checkpoint:
                write_json(checkpoint, {"error": str(error)})
            continue
        candidates = list(labeled.values())
        pair = choose_pair(row["prompt"], row["query"], candidates)
        fallback = int(bool(pair) and not any(c["correct"] for c in candidates))
        if pair:
            pairs.append(pair)
            gold_fallbacks += fallback
        sample = {"id": row["id"], "candidates": candidates}
        samples.append(sample)
        if checkpoint:
            write_json(
                checkpoint, {"sample": sample, "pair": pair, "fallback": fallback}
            )
        print(f"Mined {len(samples) + len(gold_errors)}/{len(rows)}", flush=True)
    if not pairs:
        raise ValueError("No preference pairs were mined")
    write_json(args.output, pairs)
    write_json(args.output.with_suffix(".samples.json"), samples)
    write_json(
        args.report,
        {
            "questions": len(rows),
            "candidates_per_question": args.candidates,
            "pairs": len(pairs),
            "gold_failures": gold_errors,
            "pass_at_k": sum(
                any(c["correct"] for c in row["candidates"]) for row in samples
            )
            / len(samples),
            "gold_fallback_pairs": gold_fallbacks,
            "seed": args.seed,
        },
    )


if __name__ == "__main__":
    main()
