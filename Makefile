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
