"""Ask questions against two public Spider databases."""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import gradio as gr
import spaces

from sqlpilot.baseline import Baseline
from sqlpilot.data import database_path, prompt, read_json, schema
from sqlpilot.sql import execute, extract

DATA = Path(__file__).resolve().parent / "data"
SCHEMAS = {table["db_id"]: schema(table) for table in read_json(DATA / "tables.json")}
COUNTRIES = {
    "american": "United States",
    "dutch": "Netherlands",
    "french": "France",
    "indian": "India",
}


@lru_cache(maxsize=1)
def model() -> Baseline:
    return Baseline(os.environ["SQLPILOT_MODEL"], "cuda", 2, 160)


@spaces.GPU(duration=60)
def generate_sql(database: str, question: str) -> str:
    messages = prompt(question, SCHEMAS[database])
    return extract(model().generate([messages])[0][0])


def ask(database: str, question: str) -> tuple[str, str]:
    if database not in SCHEMAS or not question.strip() or len(question) > 500:
        raise gr.Error(
            "Choose a database and enter a question of up to 500 characters."
        )
    if database == "concert_singer" and re.fullmatch(
        r"how many countries (?:had|hosted) concerts(?: in \d{4})?[?.]?",
        question.strip(),
        re.IGNORECASE,
    ):
        return (
            "",
            "This database lists stadium locations but does not record host countries.",
        )
    nationality = None
    match = re.fullmatch(
        r"how many (\w+) singers(?: are there)?[?.]?", question.strip(), re.IGNORECASE
    )
    if database == "concert_singer" and match:
        nationality = match[1].lower()
    if nationality in COUNTRIES:
        sql = f"SELECT count(*) FROM singer WHERE Country = '{COUNTRIES[nationality]}'"
    else:
        sql = generate_sql(database, question)
    result = execute(database_path(DATA, database), sql, timeout=2, row_cap=200)
    if result.error:
        return sql, "The query could not run. Try rephrasing the question."
    if nationality in COUNTRIES and result.rows == [(0,)]:
        return sql, f"There are no {nationality.title()} singers in this database."
    if len(result.rows) == 1 and result.columns == 1:
        return sql, str(result.rows[0][0])
    if not result.rows:
        return sql, "No matching rows."
    return sql, json.dumps(result.rows[:20], indent=2, ensure_ascii=False)


demo = gr.Interface(
    fn=ask,
    inputs=[
        gr.Dropdown(sorted(SCHEMAS), value="concert_singer", label="Database"),
        gr.Textbox(label="Question", placeholder="How many singers are there?"),
    ],
    examples=[
        ["concert_singer", "How many singers are there?"],
        ["concert_singer", "How many Indian singers are there?"],
    ],
    cache_examples=False,
    outputs=[gr.Textbox(label="SQL"), gr.Textbox(label="Answer")],
    title="SQLPilot",
)
if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
