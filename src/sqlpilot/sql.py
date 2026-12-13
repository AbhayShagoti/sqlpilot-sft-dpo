"""Parse and run bounded, read-only SQLite queries."""

import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp


def query(sql: str) -> exp.Query:
    statements = [
        node for node in sqlglot.parse(sql, read="sqlite") if node is not None
    ]
    if len(statements) != 1 or not isinstance(
        statements[0], (exp.Select, exp.SetOperation)
    ):
        raise ValueError("Expected exactly one SELECT query")
    node = statements[0]
    if any(
        node.find(kind) is not None
        for kind in (exp.DML, exp.DDL, exp.Command, exp.Into)
    ):
        raise ValueError("Query contains a prohibited operation")
    return node


def extract(output: str) -> str:
    fence = re.fullmatch(
        r"\s*```(?:sql|sqlite)?\s*\n(.*?)\n?\s*```\s*",
        output,
        re.IGNORECASE | re.DOTALL,
    )
    return (fence[1] if fence else output).strip()


@dataclass(frozen=True)
class Result:
    rows: list[tuple[Any, ...]]
    columns: int = 0
    error: str | None = None


def execute(db: Path, sql: str, timeout: float, row_cap: int) -> Result:
    try:
        query(sql)
    except (ValueError, sqlglot.errors.SqlglotError):
        return Result([], error="unsafe_sql")
    if not db.is_file():
        return Result([], error="db_missing")
    if timeout <= 0 or row_cap < 0:
        raise ValueError("Timeout must be positive and row cap nonnegative")
    deadline = time.monotonic() + timeout
    timed_out = False

    def cancel_at_deadline() -> int:
        nonlocal timed_out
        timed_out = time.monotonic() >= deadline
        return int(timed_out)

    try:
        with closing(
            sqlite3.connect(
                db.resolve().as_uri() + "?mode=ro", uri=True, timeout=timeout
            )
        ) as con:
            con.text_factory = lambda value: value.decode(
                "utf-8", errors="surrogateescape"
            )
            con.execute("PRAGMA query_only=ON")
            con.execute("PRAGMA trusted_schema=OFF")
            allowed = {
                sqlite3.SQLITE_SELECT,
                sqlite3.SQLITE_READ,
                sqlite3.SQLITE_FUNCTION,
                sqlite3.SQLITE_RECURSIVE,
            }

            def authorize(
                action: int,
                arg1: str | None,
                arg2: str | None,
                catalog: str | None,
                source: str | None,
            ) -> int:
                if action in allowed and (arg2 or "").lower() not in {
                    "load_extension",
                    "writefile",
                    "readfile",
                }:
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY

            con.set_authorizer(authorize)
            con.set_progress_handler(cancel_at_deadline, 1000)
            cursor = con.execute(sql)
            rows = cursor.fetchmany(row_cap + 1)
            if len(rows) > row_cap:
                return Result([], error="row_cap")
            return Result(rows, len(cursor.description or ()))
    except sqlite3.Error:
        return Result([], error="timeout" if timed_out else "sqlite_error")
