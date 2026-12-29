import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "kind_cluster", Path("scripts/kind_cluster.py")
)
kind_cluster = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(kind_cluster)


def test_smoke_requires_the_singer_count():
    kind_cluster.check_smoke_payload(
        {
            "choices": [{"message": {"content": "SELECT count(*) FROM singer"}}],
            "rows": [[6]],
        }
    )
    with pytest.raises(SystemExit, match="6 concert singers"):
        kind_cluster.check_smoke_payload(
            {
                "choices": [{"message": {"content": "SELECT 1"}}],
                "rows": [[1]],
            }
        )


def test_smoke_script_does_not_accept_rejected_sql():
    source = Path("scripts/kind_cluster.py").read_text(encoding="utf-8")
    assert "unsafe_sql" not in source
    assert "rejected the output" not in source
    workflow = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "acode26/sqlpilot-model" in workflow
    assert "unsloth/SmolLM2-135M-Instruct-GGUF" not in workflow
