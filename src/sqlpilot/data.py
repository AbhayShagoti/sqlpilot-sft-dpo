"""Prepare deterministic text-to-SQL records from a local Spider release."""

import hashlib
import json
import random
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from .hardness import difficulty


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def lf_bytes(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def text_sha256(path: Path) -> str:
    return hashlib.sha256(lf_bytes(path.read_bytes())).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def unpack(url: str, digest: str, archive: Path, root: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        with (
            urllib.request.urlopen(url, timeout=60) as response,
            temporary.open("wb") as out,
        ):
            while block := response.read(1024 * 1024):
                out.write(block)
        temporary.replace(archive)
    with archive.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual.lower() != digest.lower():
        raise ValueError(f"Spider archive checksum mismatch: {actual}")
    marker = root / ".archive-sha256"
    if marker.exists() and marker.read_text() == actual:
        return
    destination = root.resolve().parent
    with zipfile.ZipFile(archive) as bundle:
        members = []
        for member in bundle.infolist():
            if (
                not (destination / member.filename)
                .resolve()
                .is_relative_to(destination)
            ):
                raise ValueError(f"Unsafe archive path: {member.filename}")
            if member.filename.startswith(
                root.name + "/"
            ) and not member.filename.startswith(
                (root.name + "/test_database/", root.name + "/test")
            ):
                members.append(member)
        bundle.extractall(destination, members)
    for file in ("tables.json", "train_spider.json", "dev.json"):
        if not (root / file).is_file():
            raise ValueError(f"Spider archive is missing {root.name}/{file}")
    marker.write_text(actual)


def identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def schema(table: dict[str, Any]) -> str:
    names = table["table_names_original"]
    columns = table["column_names_original"]
    types = table["column_types"]
    primary = set(table["primary_keys"])
    foreign = dict(table["foreign_keys"])
    lines = []
    for index, name in enumerate(names):
        definitions = []
        for number, (owner, column) in enumerate(columns):
            if owner != index:
                continue
            definition = f"{identifier(column)} {types[number]}"
            if number in primary:
                definition += " PRIMARY KEY"
            if number in foreign:
                ref_owner, ref_column = columns[foreign[number]]
                definition += f" REFERENCES {identifier(names[ref_owner])}({identifier(ref_column)})"
            definitions.append(definition)
        lines.append(f"CREATE TABLE {identifier(name)} ({', '.join(definitions)});")
    return "\n".join(lines)


def database_path(root: Path, db_id: str) -> Path:
    return root / "database" / db_id / f"{db_id}.sqlite"


def prompt(question: str, database_schema: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "Write one read-only SQLite SELECT query. Return only SQL.",
        },
        {
            "role": "user",
            "content": f"Schema:\n{database_schema}\n\nQuestion: {question}",
        },
    ]


def prepare(
    root: Path,
    output: Path,
    frozen: Path,
    seed: int,
    slice_size: int,
    validation_databases: int,
) -> dict[str, Any]:
    schemas = {
        table["db_id"]: schema(table) for table in read_json(root / "tables.json")
    }
    rng = random.Random(seed)
    train = read_json(root / "train_spider.json")
    dev = read_json(root / "dev.json")
    train_dbs = {row["db_id"] for row in train}
    if train_dbs & {row["db_id"] for row in dev}:
        raise ValueError("Spider train and development databases overlap")
    if not 0 < validation_databases < len(train_dbs):
        raise ValueError("Validation must leave at least one training database")
    held_out = set(rng.sample(sorted(train_dbs), validation_databases))
    for db_id in train_dbs | {row["db_id"] for row in dev}:
        database = database_path(root, db_id)
        if not database.is_file() or database.stat().st_size == 0:
            raise ValueError(f"Missing or empty SQLite database: {database}")
    for split, rows in (("train", train), ("dev", dev)):
        for index, row in enumerate(rows):
            db_id = row["db_id"]
            row.update(
                id=f"{split}-{index}",
                prompt=prompt(row["question"], schemas[db_id]),
                difficulty=difficulty(row["sql"]),
            )
    splits = {
        "train": [row for row in train if row["db_id"] not in held_out],
        "validation": [row for row in train if row["db_id"] in held_out],
        "dev": dev,
    }
    for name, rows in splits.items():
        write_json(output / f"{name}.json", rows)
    if frozen.exists():
        picked = read_json(frozen)
        dev_by_id = {row["id"]: row for row in dev}
        if len(picked) != slice_size or any(
            dev_by_id.get(row["id"]) != row for row in picked
        ):
            raise ValueError(
                "The frozen development slice differs from the prepared data"
            )
    else:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in dev:
            groups.setdefault(row["difficulty"], []).append(row)
        if not len(groups) <= slice_size <= len(dev):
            raise ValueError(
                "Slice size must fit the development set and its difficulty buckets"
            )
        picked = [rng.choice(group) for group in groups.values()]
        initial = {row["id"] for row in picked}
        picked.extend(
            rng.sample(
                [row for row in dev if row["id"] not in initial],
                slice_size - len(picked),
            )
        )
        picked.sort(key=lambda row: int(row["id"].split("-")[1]))
        write_json(frozen, picked)
    return {
        "counts": {name: len(rows) for name, rows in splits.items()},
        "slice_ids": [row["id"] for row in picked],
        "seed": seed,
        "validation_databases": sorted(held_out),
    }
