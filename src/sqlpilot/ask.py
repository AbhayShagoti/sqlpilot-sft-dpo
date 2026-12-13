"""Ask SQLPilot questions from the terminal."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .data import database_path, read_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--data", type=Path, default=Path("data/raw/spider_data"))
    args = parser.parse_args()

    tables = args.data / "tables.json"
    if not tables.is_file():
        parser.error(
            f"Spider data is missing at {args.data}. Run python -m sqlpilot data."
        )
    databases = sorted(
        {
            row["db_id"]
            for row in read_json(tables)
            if database_path(args.data, row["db_id"]).is_file()
        }
    )
    if not databases:
        parser.error(f"No SQLite databases found in {args.data}")
    names = {name.lower(): name for name in databases}
    examples = (
        "flight_2",
        "concert_singer",
        "world_1",
        "employee_hire_evaluation",
        "student_transcripts_tracking",
    )
    print("SQLPilot | :list databases | :db switch | :quit exit")
    print("Try:", ", ".join(name for name in examples if name in names))
    endpoint = args.server.rstrip("/") + "/v1/chat/completions"
    database = None
    while True:
        try:
            line = input(f"{database} question> " if database else "Database> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if line == ":quit":
            return
        if line == ":list":
            print("\n".join(databases))
            continue
        if line == ":db":
            database = None
            continue
        if not line:
            continue
        if database is None:
            database = names.get(line.lower())
            if database is None:
                print("Unknown database. Type :list to see the available names.")
            continue

        request = Request(
            endpoint,
            data=json.dumps(
                {
                    "model": "sqlpilot",
                    "db_id": database,
                    "execute": True,
                    "messages": [{"role": "user", "content": line}],
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=180) as response:
                result = json.load(response)
        except HTTPError as error:
            print("SQLPilot could not answer:", error.read().decode(errors="replace"))
            continue
        except (URLError, TimeoutError) as error:
            print(f"Could not reach SQLPilot at {args.server}: {error}")
            continue
        print("SQL:", result["choices"][0]["message"]["content"])
        print("Rows:", json.dumps(result["rows"], ensure_ascii=False))


if __name__ == "__main__":
    main()
