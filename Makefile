CONFIG ?= configs/baseline.yaml
MODEL ?= HuggingFaceTB/SmolLM2-135M-Instruct
SPLIT ?= slice
REPORT ?= reports/baseline_$(SPLIT).json

.PHONY: setup lint typecheck test data check-gold eval-baseline sft

setup:
	uv sync --locked
	uv run pre-commit install
lint:
	uv run ruff check .
	uv run ruff format --check .
typecheck:
	uv run mypy src
test:
	uv run pytest --cov=sqlpilot --cov-fail-under=80
data:
	uv run python -m sqlpilot --config "$(CONFIG)" data
check-gold:
	uv run python -m sqlpilot --config "$(CONFIG)" check-gold
eval-baseline:
	uv run --extra baseline python -m sqlpilot --config "$(CONFIG)" baseline --model "$(MODEL)" --split "$(SPLIT)" --output "$(REPORT)"

SFT_CONFIG ?= configs/sft_small.yaml
ADAPTER ?= models/sft-small
SFT_REPORT ?= reports/sft_small_training.json
sft:
	uv run --extra train python -m sqlpilot sft --training-config "$(SFT_CONFIG)" --output "$(ADAPTER)" --report "$(SFT_REPORT)"
