from pathlib import Path


def test_demo_image_installs_tokenizer_dependencies_from_the_lockfile():
    dockerfile = Path("deploy/demo.Dockerfile").read_text(encoding="utf-8")
    assert "uv pip install" not in dockerfile
    assert "--extra gguf-serve" in dockerfile
    assert "--locked" in dockerfile
