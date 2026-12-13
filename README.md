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
Choose a fresh output folder per run. The full config saves checkpoints every
25 steps. Pass `--resume` with the same config, model and output path to resume
the last checkpoint. Both commands accept a local snapshot
directory via `--model` and support `--device cuda` with CUDA-enabled PyTorch.

Training uses the same chat prompt as baseline generation. Only the SQL
completion contributes to the loss. The run measures loss before and after
training on the database-held-out validation split. The frozen Spider
development slice is used for execution accuracy after training.

The SmolLM2 run has a [training report](reports/sft_small_training.json),
an [adapter evaluation](reports/sft_smollm2_slice.md), and an
[untrained control](reports/sft_smollm2_control.md) run with the same CUDA setup.

## Preference training and export

```mermaid
flowchart LR
  A[Spider and SQLite] --> B[LoRA SFT]
  B --> C[Sample SQL and compare results]
  C --> D[LoRA DPO]
  D --> E[Frozen-slice evaluation and MLflow gate]
  E --> F[Merged weights and quantized export]
  F --> G[FastAPI and benchmarks]
```

`make pipeline-small` uses the cached SmolLM2 snapshot under
`models/SmolLM2-135M-Instruct` and the settings in
`configs/pipeline_quick.yaml`. The profile keeps all 100 frozen evaluation
questions and uses smaller training, mining and benchmark workloads.
The fresh Windows CPU run finished in 16 minutes 13 seconds with cached
assets. [Measured stage timings](reports/pipeline_cpu_acceptance.json)
`make pipeline-full` uses the Qwen snapshot
and evaluates both DPO beta values. On Windows, run the equivalent CLI in
PowerShell.

```sh
uv run --extra train --extra tracking --extra onnx python -m sqlpilot.pipeline --quick --model models/SmolLM2-135M-Instruct
```

Omit `--quick` to use the larger SmolLM2 settings. Each run writes a fresh
workspace under `outputs/`. Pass `--work` to choose
a different location. The local MLflow store defaults to
`sqlite:///outputs/mlflow.db`. Registry staging requires a matching frozen
slice and an execution score at least as high as the champion. Moving the
champion alias is a manual step through `python -m sqlpilot.tracking promote`.

ONNX export produces an int8 model and benchmark report. Supply
`--llama-dir` and `--quantizer` with the `gguf-export` extra to enable GGUF
Q4_K_M conversion. Add the `gguf` extra for GGUF inference and benchmarks.

The local SmolLM2 run produced [execution-verified preferences](reports/preferences_small.json).
On the frozen Spider slice, [SFT](reports/sft_smollm2_slice.md) and
[both DPO runs](reports/dpo_small_ablation.json) answered the same questions
correctly. The individual DPO reports cover
[beta 0.1](reports/dpo_small_0.1_slice.md) and [beta 0.3](reports/dpo_small_0.3_slice.md).
Backend reports compare the same 20 SQLite questions using
[PyTorch FP32](reports/bench_torch_sft.json), [ONNX int8](reports/bench_onnx_sft.json),
and [GGUF Q4_K_M](reports/bench_gguf_sft.json). Latency depends on the runtime
and hardware. Use the separate frozen-slice reports for model accuracy.

## Serving

```sh
uv run --extra train --extra serve python -m sqlpilot.serve --model outputs/pipeline-small/merged
```

Use `POST /v1/chat/completions` with `model` and `messages`. Optional `db_id`
selects a local Spider schema, and `execute: true` returns result rows from
read-only SQLite. Enable `stream` for SSE. The server checks complete model
output before emitting SQL over the stream. Health and Prometheus metrics
are available at `/healthz` and `/metrics`.

With the server running, open a second PowerShell window in the project folder
and run `uv run python -m sqlpilot.ask`. Pick a database by
name and type your questions. Use `:list` for database names, `:db` to switch
databases, and `:quit` to leave the prompt. Each answer shows the SQL and the
rows returned by SQLite.
The [local GGUF load smoke](reports/loadtest_gguf.json) uses one Locust user.

See the [deployment guide](deploy/README.md) for kind, AWS Terraform and the
Hugging Face Space.

Try the [live SQLPilot demo](https://huggingface.co/spaces/acode26/sqlpilot).
It runs the [fine-tuned SmolLM2 model](https://huggingface.co/acode26/sqlpilot-model)
on the public concert and flight databases.

Compose uses the model under `outputs/pipeline-small/merged` by default.
Set `SQLPILOT_MODEL_DIR` to use a different merged model directory. Set
`MLFLOW_DB_PASSWORD`, `SQLPILOT_S3_ACCESS_KEY`, and
`SQLPILOT_S3_SECRET_KEY` in the local `.env`. Use a hex password for
PostgreSQL so it can be passed directly in the MLflow connection URI.
`make up` starts the API, MLflow, PostgreSQL, SeaweedFS, Prometheus, and Grafana.
See the [model card](MODEL_CARD.md) for data attribution and limitations.

## Checks

```sh
uv sync --locked --extra serve --extra tracking
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy src
uv run --no-sync pytest --cov=sqlpilot --cov-fail-under=80
```
