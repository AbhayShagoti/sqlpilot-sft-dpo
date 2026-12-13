FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra serve --no-install-project \
    && uv pip install --python .venv/bin/python transformers==4.57.6
COPY src ./src
COPY space/data ./demo
COPY deploy/demo.yaml ./demo.yaml
RUN uv pip install --python .venv/bin/python jinja2==3.1.6
ENV PATH="/app/.venv/bin:${PATH}" PYTHONPATH=/app/src HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf PYTHONDONTWRITEBYTECODE=1
USER 10001
ENTRYPOINT ["python", "-m", "sqlpilot.serve", "--host", "0.0.0.0"]
