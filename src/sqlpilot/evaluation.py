"""Score predictions against gold results on the same database."""

from collections import Counter
from pathlib import Path
from typing import Any

from sqlglot import errors

from .sql import Result, execute, extract, query


def matches(gold: Result, prediction: Result, ordered: bool) -> bool:
    if gold.error or prediction.error or gold.columns != prediction.columns:
        return False
    if ordered:
        return gold.rows == prediction.rows
    return Counter(gold.rows) == Counter(prediction.rows)


def compare(
    db: Path, gold_sql: str, output: str, timeout: float, row_cap: int
) -> dict[str, Any]:
    sql = extract(output)
    gold = execute(db, gold_sql, timeout, row_cap)
    if gold.error:
        raise ValueError(f"Gold query failed on {db.name}: {gold.error}")
    expected = query(gold_sql)
    predicted = execute(db, sql, timeout, row_cap)
    try:
        exact = expected.sql(dialect="sqlite", normalize=True) == query(sql).sql(
            dialect="sqlite", normalize=True
        )
    except (ValueError, errors.SqlglotError):
        exact = False
    return {
        "sql": sql,
        "correct": matches(gold, predicted, expected.args.get("order") is not None),
        "exact": exact,
        "valid": predicted.error is None,
        "error": predicted.error,
        "extracted": sql != output.strip(),
    }


def metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        raise ValueError("Evaluation requires at least one prediction")
    return {
        "n": len(rows),
        "execution_accuracy": sum(bool(row["correct"]) for row in rows) / len(rows),
        "exact_match": sum(bool(row["exact"]) for row in rows) / len(rows),
        "valid_sql_rate": sum(bool(row["valid"]) for row in rows) / len(rows),
        "extraction_rate": sum(bool(row["extracted"]) for row in rows) / len(rows),
        "mean_generation_ms": sum(row.get("latency_ms", 0.0) for row in rows)
        / len(rows),
        "mean_generated_tokens": sum(row.get("tokens", 0) for row in rows) / len(rows),
    }
