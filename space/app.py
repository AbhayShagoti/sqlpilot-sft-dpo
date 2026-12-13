"""Ask questions against two public Spider databases."""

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
def ask(database: str, question: str):
    if database not in SCHEMAS or not question.strip() or len(question) > 500:
        raise gr.Error(
            "Choose a database and enter a question of up to 500 characters."
        )
    sql = extract(model().generate([prompt(question, SCHEMAS[database])])[0][0])
    result = execute(database_path(DATA, database), sql, timeout=2, row_cap=200)
    if result.error:
        return sql, {"error": result.error}
    return sql, result.rows[:20]


demo = gr.Interface(
    fn=ask,
    inputs=[
        gr.Dropdown(sorted(SCHEMAS), value="concert_singer", label="Database"),
        gr.Textbox(label="Question", placeholder="How many singers are there?"),
    ],
    outputs=[gr.Textbox(label="SQL"), gr.JSON(label="Rows (up to 20)")],
    title="SQLPilot",
)
if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
