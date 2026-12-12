import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from sqlpilot import export
from sqlpilot.data import read_json


def test_gguf_uses_local_server_without_loading_a_python_backend(monkeypatch):
    import json
    import urllib.request

    def request(url, *, timeout):
        assert url.full_url == "http://127.0.0.1:8080/completion"
        assert timeout > 0
        assert json.loads(url.data)["n_predict"] == 16
        return BytesIO(b'{"content":"SELECT 1","timings":{"predicted_n":3}}')

    monkeypatch.setattr(urllib.request, "urlopen", request)
    monkeypatch.setattr(
        export,
        "load_tokenizer",
        lambda model: SimpleNamespace(
            apply_chat_template=lambda *args, **kwargs: "prompt"
        ),
    )
    model = export.GGUF("weights", "tokenizer", 2, 16, server="http://127.0.0.1:8080")
    text, tokens, latency = model.generate([[{"role": "user", "content": "question"}]])[
        0
    ]
    assert (text, tokens) == ("SELECT 1", 3)
    assert latency >= 0


def test_gguf_export_calls_converter_and_quantizer(tmp_path, monkeypatch):
    commands = []
    model = tmp_path / "model"
    output = tmp_path / "gguf"
    report = tmp_path / "report.json"

    def run(command, *, check):
        assert check
        commands.append(command)
        target = (
            command[command.index("--outfile") + 1]
            if "--outfile" in command
            else command[-2]
        )
        Path(target).write_bytes(b"artifact")

    monkeypatch.setattr(export, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export",
            "gguf",
            "--model",
            str(model),
            "--output",
            str(output),
            "--report",
            str(report),
            "--llama-dir",
            str(tmp_path),
            "--quantizer",
            str(tmp_path / "quantizer"),
        ],
    )
    export.main()
    assert commands[0][-1] == "f16"
    assert commands[1][-1] == "Q4_K_M"
    assert read_json(report)["bytes"] == len(b"artifact")


def test_missing_gguf_tools_produce_an_explicit_skip(tmp_path, monkeypatch):
    report = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export",
            "gguf",
            "--model",
            "model",
            "--output",
            str(tmp_path),
            "--report",
            str(report),
        ],
    )
    export.main()
    assert read_json(report)["status"] == "skipped"


def test_onnx_export_preserves_the_quantized_graph_name(tmp_path, monkeypatch):
    def save_model(path):
        path.mkdir(parents=True)
        (path / "model.onnx").write_bytes(b"float graph")

    def quantize(*, save_dir, quantization_config, file_suffix):
        assert quantization_config == {"is_static": False, "per_channel": False}
        assert not file_suffix
        save_dir.mkdir()
        (save_dir / "model.onnx").write_bytes(b"int8 graph")

    monkeypatch.setitem(
        sys.modules,
        "optimum.onnxruntime",
        SimpleNamespace(
            ORTModelForCausalLM=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: SimpleNamespace(
                    save_pretrained=save_model
                )
            ),
            ORTQuantizer=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: SimpleNamespace(
                    quantize=quantize
                )
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "optimum.onnxruntime.configuration",
        SimpleNamespace(AutoQuantizationConfig=SimpleNamespace(avx2=dict)),
    )
    monkeypatch.setattr(
        export,
        "load_tokenizer",
        lambda path: SimpleNamespace(save_pretrained=lambda path: None),
    )
    path = export.onnx(tmp_path / "merged", tmp_path / "exported", "avx2")
    assert (path / "model.onnx").read_bytes() == b"int8 graph"
