# SQLPilot

SQLPilot trains and evaluates a local model that turns questions about SQLite databases into read-only SQL. The workflow uses Spider for execution-based evaluation and preference mining.

## Setup

Install Python 3.11 and uv, then run `uv sync --locked`.

## Prepare Spider and run the baseline

```sh
uv run python -m sqlpilot data
uv run python -m sqlpilot check-gold
uv run --extra baseline python -m sqlpilot baseline --split slice --output reports/baseline_smollm2_slice.json
```

On Windows, the commands above work in PowerShell. The equivalent Make targets
are `data`, `check-gold`, and `eval-baseline`. To evaluate Qwen, pass
`--model Qwen/Qwen2.5-0.5B-Instruct`. Use `--split dev` for the full development
set and give each run its own output path.

The dataset comes from the [Spider benchmark](https://yale-lily.github.io/spider)
by Tao Yu and colleagues and is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The checkout includes a derived, frozen development slice under the same license.
Raw datasets, weights and per-question predictions stay local. The data command
downloads a pinned archive and verifies its SHA-256 before extracting it. It
holds out whole databases for validation and keeps Spider dev for evaluation.

After the first download, set `HF_HUB_OFFLINE=1` to use cached weights or pass
a local model folder with `--model`.

Measure the training prompt lengths before choosing a sequence limit for
fine-tuning. Pass a `--model` argument for each tokenizer you want to measure.

```sh
uv run --extra baseline python -m sqlpilot prompt-lengths --model HuggingFaceTB/SmolLM2-135M-Instruct --model Qwen/Qwen2.5-0.5B-Instruct --output reports/prompt_lengths.json
```

## Scoring

- **Execution accuracy** compares predicted and reference results on the same
  read-only SQLite database. It counts duplicates and respects row order when
  the reference has an outer `ORDER BY`. Different queries can still return
  the same rows by chance on one database.
- **Normalized exact string match** compares the rendered SQL strings after
  parsing. Spider's official structural exact match is a different metric.
- **Valid SQL rate** measures how often the prediction passes the SELECT-only
  check and runs within the executor limits.

Reports break down scores by difficulty using rules adapted from the
[Spider evaluator](https://github.com/taoyds/spider/blob/master/evaluation.py)
under [Apache-2.0](SPIDER-EVALUATION-LICENSE). Generation latency is reported
as the elapsed time per batch divided by its question count.

## Baseline reports

- [SmolLM2 on the frozen slice](reports/baseline_smollm2_slice.md)
- [Qwen on the frozen slice](reports/baseline_qwen_slice.md)
- [Qwen on the full Spider development set](reports/baseline_qwen_dev.md)
- [Training prompt lengths for both models](reports/prompt_lengths.json)

## LoRA supervised fine-tuning

```sh
uv sync --locked --extra train
uv run --extra train python -m sqlpilot sft --output models/sft-small --report reports/sft_small_training.json
uv run --extra train python -m sqlpilot baseline --adapter models/sft-small --output reports/sft_smollm2_slice.json
```

The small config uses SmolLM2. For Qwen, pass `--training-config configs/sft_full.yaml`
to training, and pass `--model Qwen/Qwen2.5-0.5B-Instruct` when evaluating the adapter.
Choose a fresh output folder per run. Both commands accept a local snapshot
directory via `--model` and support `--device cuda` with CUDA-enabled PyTorch.

Training uses the same chat prompt as baseline generation. Only the SQL
completion contributes to the loss. The run measures loss before and after
training on the database-held-out validation split. The frozen Spider
development slice is used for execution accuracy after training.

The SmolLM2 run has a [training report](reports/sft_small_training.json),
an [adapter evaluation](reports/sft_smollm2_slice.md), and an
[untrained control](reports/sft_smollm2_control.md) run with the same CUDA setup.

## Checks

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest --cov=sqlpilot --cov-fail-under=80
```
