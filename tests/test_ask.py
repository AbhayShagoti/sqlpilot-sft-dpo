import io
import json
import sys
from urllib.error import HTTPError

from test_data import create_spider

from sqlpilot import ask


def test_ask_switches_databases_and_recovers_from_rejected_sql(
    tmp_path, monkeypatch, capsys
):
    create_spider(tmp_path)
    answers = iter(
        [
            "unknown",
            ":list",
            "ALPHA",
            "Bad question",
            "How many?",
            ":db",
            "beta",
            "Count items",
            ":quit",
        ]
    )
    sent = []

    def request(req, *, timeout):
        payload = json.loads(req.data)
        assert req.full_url == "http://127.0.0.1:8000/v1/chat/completions"
        assert payload["execute"]
        sent.append((payload["db_id"], payload["messages"][0]["content"]))
        if len(sent) == 1:
            raise HTTPError(
                req.full_url,
                422,
                "Rejected",
                {},
                io.BytesIO(b'{"detail":"unsafe_sql"}'),
            )
        return io.BytesIO(
            b'{"choices":[{"message":{"content":"SELECT count(*) FROM items"}}],"rows":[[2]]}'
        )

    monkeypatch.setattr(sys, "argv", ["ask", "--data", str(tmp_path)])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(ask, "urlopen", request)
    ask.main()
    assert sent == [
        ("alpha", "Bad question"),
        ("alpha", "How many?"),
        ("beta", "Count items"),
    ]
    output = capsys.readouterr().out
    assert "Unknown database" in output
    assert "unsafe_sql" in output
    assert output.count("Rows: [[2]]") == 2
