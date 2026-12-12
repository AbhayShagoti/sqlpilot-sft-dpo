FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra train --extra serve --no-install-project
COPY src ./src
ENV PATH="/app/.venv/bin:${PATH}" PYTHONPATH=/app/src HF_HUB_OFFLINE=1
RUN useradd --system app
USER app
ENTRYPOINT ["python", "-m", "sqlpilot.serve", "--host", "0.0.0.0"]
