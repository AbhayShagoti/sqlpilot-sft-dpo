import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient
from test_data import create_spider

from sqlpilot.serve import create_app


def test_api_guards_output_and_finishes_sse(tmp_path):
    create_spider(tmp_path)

    class Generator:
        sql = "SELECT count(*) FROM items"

        def generate(self, prompts):
            return [(self.sql, 6, 1.0)]

    generator = Generator()
    with TestClient(create_app(generator, tmp_path, 1, 10, 2)) as client:
        body = {
            "model": "fixture",
            "db_id": "alpha",
            "messages": [{"role": "user", "content": "How many?"}],
        }
        assert client.get("/healthz").json() == {"status": "ok"}
        result = client.post("/v1/chat/completions", json={**body, "execute": True})
        assert result.json()["rows"] == [[2]]
        generator.sql = "DROP TABLE items"
        assert client.post("/v1/chat/completions", json=body).status_code == 422
        stream = client.post("/v1/chat/completions", json={**body, "stream": True})
        assert "content_filter" in stream.text and "data: [DONE]" in stream.text
        assert "unsafe_sql" in client.get("/metrics").text
