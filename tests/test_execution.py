import sqlite3
from contextlib import closing

import pytest

from sqlpilot.evaluation import compare, matches, metrics
from sqlpilot.sql import Result, execute, query


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "test.sqlite"
    with closing(sqlite3.connect(path)) as con, con:
        con.executescript(
            "CREATE TABLE items(id INTEGER); INSERT INTO items VALUES (1),(2),(2);"
        )
    return path


@pytest.mark.parametrize(
    "sql",
    [
        "PRAGMA user_version",
        "DELETE FROM items",
        "SELECT 1; SELECT 2",
        "",
        "UPDATE items SET id=2",
    ],
)
def test_non_select_is_rejected(database, sql):
    assert execute(database, sql, 1, 10).error == "unsafe_sql"


def test_executor_limits(database, tmp_path):
    assert execute(database, "SELECT id FROM items", 1, 2).error == "row_cap"
    missing = tmp_path / "missing.sqlite"
    assert execute(missing, "SELECT 1", 1, 10).error == "db_missing"
    assert not missing.exists()
    recursive = "WITH RECURSIVE c(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM c) SELECT SUM(x) FROM c"
    assert execute(database, recursive, 0.01, 10).error == "timeout"


def test_executor_preserves_legacy_text(database):
    with closing(sqlite3.connect(database)) as con, con:
        con.execute("CREATE TABLE legacy(name TEXT)")
        con.execute("INSERT INTO legacy VALUES (CAST(X'ff' AS TEXT))")

    result = execute(database, "SELECT name FROM legacy", 1, 10)
    assert result.error is None
    assert result.rows[0][0].encode("utf-8", errors="surrogateescape") == b"\xff"


def test_comparison(database):
    row = compare(
        database, "SELECT id FROM items", "```sql\nSELECT id FROM items\n```", 1, 10
    )
    assert row["correct"] and row["exact"] and row["extracted"]
    failed = compare(
        database, "SELECT id FROM items", "SELECT missing FROM items", 1, 10
    )
    assert not failed["correct"] and not failed["valid"]
    assert metrics([row, failed])["execution_accuracy"] == 0.5
    assert query("SELECT 1 UNION SELECT 2")
    assert matches(Result([(1,), (2,)]), Result([(2,), (1.0,)]), False)
    assert not matches(Result([(1,), (2,)]), Result([(2,), (1,)]), True)
    assert not matches(Result([(1,), (1,)]), Result([(1,), (2,)]), False)
