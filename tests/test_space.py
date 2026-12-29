import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


def load_space(monkeypatch):
    gradio = ModuleType("gradio")
    gradio.Error = RuntimeError
    gradio.Dropdown = lambda *args, **kwargs: None
    gradio.Textbox = lambda *args, **kwargs: None
    gradio.Interface = lambda **kwargs: SimpleNamespace(
        queue=lambda **queue: SimpleNamespace(launch=lambda: None)
    )
    spaces = ModuleType("spaces")
    spaces.GPU = lambda **kwargs: lambda function: function
    monkeypatch.setitem(sys.modules, "gradio", gradio)
    monkeypatch.setitem(sys.modules, "spaces", spaces)
    monkeypatch.syspath_prepend(str(Path("space").resolve()))
    sys.modules.pop("app", None)
    import app

    return app


@pytest.mark.parametrize(
    "question",
    [
        "How many singers are there?",
        "How many Indian singers are there?",
        "How many countries hosted concerts?",
        "How many stadiums are there?",
    ],
)
def test_space_answers_come_from_the_model(monkeypatch, question):
    app = load_space(monkeypatch)
    asked = []

    def generate_sql(database, text):
        asked.append((database, text))
        return "SELECT count(*) FROM singer"

    monkeypatch.setattr(app, "generate_sql", generate_sql)
    sql, answer = app.ask("concert_singer", question)
    assert asked == [("concert_singer", question)]
    assert sql == "SELECT count(*) FROM singer"
    assert answer == "6"


def test_space_examples_are_questions_the_demo_asks_the_model():
    source = Path("space/app.py").read_text(encoding="utf-8")
    assert "How many Indian singers are there?" not in source
    assert "COUNTRIES" not in source
    assert "generate_sql(database, question)" in source
