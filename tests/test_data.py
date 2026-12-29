import hashlib
import sqlite3
import zipfile
from contextlib import closing

import pytest
import yaml

from sqlpilot.__main__ import main
from sqlpilot.data import (
    database_path,
    read_json,
    schema,
    text_sha256,
    unpack,
    write_json,
)
from sqlpilot.hardness import difficulty


def parsed_sql():
    return {
        "select": [False, [[0, []]]],
        "from": {"table_units": [["table_unit", 0]], "conds": []},
        "where": [],
        "groupBy": [],
        "orderBy": [],
        "having": [],
        "limit": None,
        "intersect": None,
        "union": None,
        "except": None,
    }


def create_spider(root):
    tables = []
    rows = []
    for db_id in ("alpha", "beta", "gamma"):
        path = database_path(root, db_id)
        path.parent.mkdir(parents=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(
                "CREATE TABLE items(id INTEGER); INSERT INTO items VALUES (1),(2);"
            )
        tables.append(
            {
                "db_id": db_id,
                "table_names_original": ["items"],
                "column_names_original": [[-1, "*"], [0, "id"]],
                "column_types": ["text", "number"],
                "primary_keys": [1],
                "foreign_keys": [],
            }
        )
        rows.append(
            {
                "db_id": db_id,
                "question": "How many?",
                "query": "SELECT count(*) FROM items",
                "sql": parsed_sql(),
            }
        )
    write_json(root / "tables.json", tables)
    write_json(root / "train_spider.json", rows[:2])
    write_json(root / "dev.json", rows[2:])
    return tables[0]


def test_data_and_baseline_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data/raw/spider_data"
    table = create_spider(root)
    assert schema(table) == 'CREATE TABLE "items" ("id" number PRIMARY KEY);'
    assert difficulty(parsed_sql()) == "easy"
    medium = parsed_sql()
    medium["select"][1].append([0, []])
    assert difficulty(medium) == "medium"
    hard = parsed_sql()
    hard["union"] = parsed_sql()
    assert difficulty(hard) == "hard"
    hard["except"] = parsed_sql()
    assert difficulty(hard) == "extra"

    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for path in root.rglob("*"):
            if path.is_file():
                bundle.write(path, path.relative_to(root.parent))
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    frozen = tmp_path / "eval/slice.json"
    config = tmp_path / "test.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "archive_url": "unused",
                "archive_sha256": checksum,
                "archive": str(archive),
                "spider_root": str(root),
                "processed": "data/processed",
                "frozen_slice": str(frozen),
                "seed": 42,
                "slice_size": 1,
                "validation_databases": 1,
                "model": "fixture",
                "device": "cpu",
                "threads": 1,
                "max_new_tokens": 16,
                "batch_size": 1,
                "timeout": 1,
                "row_cap": 10,
            }
        )
    )

    def run(*args):
        monkeypatch.setattr("sys.argv", ["sqlpilot", "--config", str(config), *args])
        main()

    run("data")
    initial = frozen.read_bytes()
    run("data")
    assert frozen.read_bytes() == initial
    manifest = read_json(tmp_path / "reports/data_manifest.json")
    assert manifest["counts"] == {"train": 1, "validation": 1, "dev": 1}
    run("check-gold")
    assert '"failures": {}' in capsys.readouterr().out

    class FakeTokenizer:
        def apply_chat_template(self, prompts, **kwargs):
            return [[1, 2, 3] for _ in prompts]

    monkeypatch.setattr(
        "sqlpilot.__main__.load_tokenizer", lambda model: FakeTokenizer()
    )
    run("prompt-lengths", "--model", "fixture", "--output", "reports/lengths.json")
    assert read_json(tmp_path / "reports/lengths.json")["fixture"]["p95"] == 3

    class FakeModel:
        def __init__(self, model, device, threads, max_tokens, *, adapter=None):
            pass

        def generate(self, prompts):
            assert prompts[0][-1]["content"].endswith("How many?")
            return [("SELECT count(*) FROM items", 6, 1.0)]

    monkeypatch.setattr("sqlpilot.__main__.Baseline", FakeModel)
    run("baseline", "--split", "slice", "--limit", "1", "--output", "reports/test.json")
    report = read_json(tmp_path / "reports/test.json")
    assert report["overall"]["execution_accuracy"] == 1
    assert report["by_difficulty"]["easy"]["n"] == 1
    assert (tmp_path / "reports/test.md").exists()
    assert read_json(tmp_path / "outputs/test.predictions.json")[0]["correct"]

    with pytest.raises(ValueError, match="checksum mismatch"):
        unpack("unused", "wrong", archive, root)


def test_text_hash_and_json_writes_ignore_windows_newlines(tmp_path):
    lf = tmp_path / "slice-lf.json"
    crlf = tmp_path / "slice-crlf.json"
    lf.write_bytes(b'[\n  {"id": "dev-1"}\n]\n')
    crlf.write_bytes(b'[\r\n  {"id": "dev-1"}\r\n]\r\n')
    assert text_sha256(lf) == text_sha256(crlf)
    written = tmp_path / "written.json"
    write_json(written, {"id": "dev-1"})
    assert b"\r\n" not in written.read_bytes()


def test_archive_validation(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../outside.txt", "")
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    download = tmp_path / "download.zip"
    with pytest.raises(ValueError, match="Unsafe archive path"):
        unpack(archive.as_uri(), checksum, download, tmp_path / "spider_data")
