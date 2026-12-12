"""Serve guarded SQLite completions with an OpenAI-compatible endpoint."""

import argparse
import json
import time
from pathlib import Path
from threading import BoundedSemaphore, Lock
from typing import Any
from uuid import uuid4

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
from sqlglot.errors import SqlglotError

from .__main__ import Generator
from .baseline import Baseline
from .data import database_path, prompt, read_json, schema
from .export import GGUF
from .sql import execute, extract, query


class Message(BaseModel):
    role: str
    content: str


class Completion(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1)
    stream: bool = False
    db_id: str | None = None
    execute: bool = False


def create_app(
    generator: Any, root: Path, timeout: float, row_cap: int, queue_size: int
) -> FastAPI:
    app = FastAPI(title="SQLPilot")
    schemas = {row["db_id"]: schema(row) for row in read_json(root / "tables.json")}
    capacity = BoundedSemaphore(queue_size)
    generation_lock = Lock()
    registry = CollectorRegistry()
    requests = Counter(
        "sqlpilot_requests", "Completion requests", ["status"], registry=registry
    )
    latency = Histogram(
        "sqlpilot_request_duration_seconds", "Completion duration", registry=registry
    )

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(
            generate_latest(registry), media_type="text/plain; version=0.0.4"
        )

    @app.post("/v1/chat/completions")
    def complete(body: Completion) -> Any:
        messages = [message.model_dump() for message in body.messages]
        if body.db_id is not None:
            if body.db_id not in schemas:
                raise HTTPException(404, "Unknown database")
            if body.messages[-1].role != "user":
                raise HTTPException(422, "Expected a user question")
            messages = prompt(body.messages[-1].content, schemas[body.db_id])
        if body.execute and (body.db_id is None or body.stream):
            raise HTTPException(
                422, "Execution requires db_id and a non-streaming request"
            )
        if not capacity.acquire(blocking=False):
            requests.labels("busy").inc()
            raise HTTPException(429, "Generation queue is full")
        try:
            with latency.time(), generation_lock:
                raw, tokens, _ = generator.generate([messages])[0]
        finally:
            capacity.release()
        sql = extract(raw)
        reason = "stop"
        try:
            query(sql)
        except (ValueError, SqlglotError):
            requests.labels("unsafe_sql").inc()
            if not body.stream:
                raise HTTPException(422, "unsafe_sql") from None
            sql, reason = "", "content_filter"
        else:
            requests.labels("ok").inc()
        metadata = {
            "id": f"chatcmpl-{uuid4().hex}",
            "created": int(time.time()),
            "model": body.model,
        }
        if body.stream:

            def events() -> Any:
                for delta, finish in (
                    ({"role": "assistant", "content": sql}, None),
                    ({}, reason),
                ):
                    event = {
                        **metadata,
                        "object": "chat.completion.chunk",
                        "choices": [
                            {"index": 0, "delta": delta, "finish_reason": finish}
                        ],
                    }
                    yield f"data: {json.dumps(event)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")
        response = {
            **metadata,
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": sql},
                    "finish_reason": reason,
                }
            ],
            "usage": {"completion_tokens": tokens},
        }
        if body.execute and body.db_id is not None:
            result = execute(database_path(root, body.db_id), sql, timeout, row_cap)
            if result.error:
                raise HTTPException(422, result.error)
            response["rows"] = result.rows
        return response

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", choices=["torch", "onnx", "gguf"], default="torch")
    parser.add_argument("--tokenizer", help="Hugging Face tokenizer directory for GGUF")
    parser.add_argument("--gguf-server", help="Optional llama-server HTTP URL")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--queue-size", type=int, default=4)
    args = parser.parse_args()
    if args.queue_size < 1:
        parser.error("--queue-size must be positive")
    config = yaml.safe_load(args.config.read_text())
    backend: Generator
    if args.backend == "gguf":
        if not args.tokenizer or args.adapter:
            parser.error("GGUF requires --tokenizer and merged weights")
        backend = GGUF(
            args.model,
            args.tokenizer,
            config["threads"],
            config["max_new_tokens"],
            server=args.gguf_server,
        )
    else:
        backend = Baseline(
            args.model,
            "cpu",
            config["threads"],
            config["max_new_tokens"],
            adapter=args.adapter,
            backend=args.backend,
        )
    app = create_app(
        backend,
        Path(config["spider_root"]),
        config["timeout"],
        config["row_cap"],
        args.queue_size,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
