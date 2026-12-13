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
	uv run --extra serve mypy src
test:
	uv run --extra serve --extra tracking pytest --cov=sqlpilot --cov-fail-under=80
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

PIPELINE_MODEL ?= models/SmolLM2-135M-Instruct
FULL_MODEL ?= models/Qwen2.5-0.5B-Instruct
DEVICE ?= cpu
PIPELINE_EXTRAS = --extra train --extra tracking --extra onnx

.PHONY: pipeline-small pipeline-full up down logs docker-build loadtest
pipeline-small:
	uv run $(PIPELINE_EXTRAS) python -m sqlpilot.pipeline --quick --model "$(PIPELINE_MODEL)" --device "$(DEVICE)"
pipeline-full:
	uv run $(PIPELINE_EXTRAS) python -m sqlpilot.pipeline --full --work outputs/pipeline-full --model "$(FULL_MODEL)" --device "$(DEVICE)"
up:
	docker compose up --build -d
down:
	docker compose down
logs:
	docker compose logs -f
docker-build:
	docker build -t sqlpilot:local .
loadtest:
	uv run --extra load locust -f deploy/locustfile.py --headless --host http://localhost:8000 --users 4 --spawn-rate 2 --run-time 30s --csv reports/loadtest

.PHONY: kind-up kind-smoke kind-down tf-validate
kind-up:
	uv run python scripts/kind_cluster.py up
kind-smoke:
	uv run python scripts/kind_cluster.py smoke
kind-down:
	uv run python scripts/kind_cluster.py down
tf-validate:
	terraform -chdir=deploy/terraform/aws fmt -check -recursive
	terraform -chdir=deploy/terraform/aws init -backend=false
	terraform -chdir=deploy/terraform/aws validate
	tflint --chdir=deploy/terraform/aws --init
	tflint --chdir=deploy/terraform/aws
