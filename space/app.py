"""Ask questions against two public Spider databases."""

import json
import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import spaces

from sqlpilot.baseline import Baseline
from sqlpilot.data import database_path, prompt, read_json, schema
from sqlpilot.sql import execute, extract

DATA = Path(__file__).resolve().parent / "data"
SCHEMAS = {table["db_id"]: schema(table) for table in read_json(DATA / "tables.json")}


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
    sql = generate_sql(database, question)
    result = execute(database_path(DATA, database), sql, timeout=2, row_cap=200)
    if result.error:
        return sql, "The query could not run. Try rephrasing the question."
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
        ["concert_singer", "How many stadiums are there?"],
    ],
    cache_examples=False,
    outputs=[gr.Textbox(label="SQL"), gr.Textbox(label="Answer")],
    title="SQLPilot",
)
if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
