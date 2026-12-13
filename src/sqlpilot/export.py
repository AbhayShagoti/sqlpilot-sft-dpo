"""Export a merged model to ONNX int8 or llama.cpp Q4_K_M."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .baseline import load_tokenizer
from .data import write_json


def onnx(model: Path, output: Path, preset: str) -> Path:
    from optimum.onnxruntime import ORTModelForCausalLM, ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig

    fp32 = output / "fp32"
    int8 = output / "int8"
    ORTModelForCausalLM.from_pretrained(model, export=True).save_pretrained(fp32)
    tokenizer = load_tokenizer(str(model))
    tokenizer.save_pretrained(fp32)
    if preset == "avx2_reduced_range":
        quantization = AutoQuantizationConfig.avx2(
            is_static=False, per_channel=False, reduce_range=True
        )
    else:
        quantization = getattr(AutoQuantizationConfig, preset)(
            is_static=False, per_channel=False
        )
    for graph in fp32.glob("*.onnx"):
        quantizer = ORTQuantizer.from_pretrained(fp32, file_name=graph.name)
        quantizer.quantize(
            save_dir=int8, quantization_config=quantization, file_suffix=""
        )
    tokenizer.save_pretrained(int8)
    return int8


def gguf(model: Path, output: Path, llama_dir: Path, quantizer: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    f16 = output / "model-f16.gguf"
    q4 = output / "model-Q4_K_M.gguf"
    subprocess.run(
        [
            sys.executable,
            str(llama_dir / "convert_hf_to_gguf.py"),
            str(model),
            "--outfile",
            str(f16),
            "--outtype",
            "f16",
        ],
        check=True,
    )
    subprocess.run([str(quantizer.resolve()), str(f16), str(q4), "Q4_K_M"], check=True)
    return q4


class GGUF:
    def __init__(
        self,
        model: str,
        tokenizer: str,
        threads: int,
        max_tokens: int,
        server: str | None = None,
    ) -> None:
        self.server = server
        self.model = None
        if server is None:
            from llama_cpp import Llama

            self.model = Llama(
                model_path=model, n_threads=threads, n_ctx=4096, verbose=False
            )
        self.tokenizer = load_tokenizer(tokenizer)
        self.max_tokens = max_tokens

    def generate(
        self, prompts: list[list[dict[str, str]]]
    ) -> list[tuple[str, int, float]]:
        import json
        from time import perf_counter
        from urllib.request import Request, urlopen

        results = []
        for prompt in prompts:
            text = self.tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True
            )
            start = perf_counter()
            stop = ["<|im_end|>", "<|endoftext|>"]
            if self.model is not None:
                result = self.model(
                    text, max_tokens=self.max_tokens, temperature=0, stop=stop
                )
                if not isinstance(result, dict):
                    raise TypeError("Expected a complete GGUF response")
                answer, count = (
                    result["choices"][0]["text"],
                    result["usage"]["completion_tokens"],
                )
            else:
                body = {
                    "prompt": text,
                    "n_predict": self.max_tokens,
                    "temperature": 0,
                    "stop": stop,
                    "cache_prompt": False,
                }
                request = Request(
                    f"{self.server}/completion",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(request, timeout=120) as response:
                    response_json = json.load(response)
                answer = response_json["content"]
                count = response_json["timings"]["predicted_n"]
            results.append((answer, count, (perf_counter() - start) * 1000))
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["onnx", "gguf"])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--preset",
        choices=["avx2", "avx2_reduced_range", "avx512_vnni", "arm64"],
        default="avx2",
    )
    parser.add_argument("--llama-dir", type=Path)
    parser.add_argument("--quantizer", type=Path)
    args = parser.parse_args()
    if args.backend == "gguf":
        if not args.llama_dir or not args.quantizer:
            write_json(
                args.report,
                {
                    "backend": "gguf",
                    "status": "skipped",
                    "reason": "llama.cpp converter and quantizer paths were not supplied",
                },
            )
            print("GGUF export skipped. Supply --llama-dir and --quantizer.")
            return
        result = gguf(args.model, args.output, args.llama_dir, args.quantizer)
    else:
        result = onnx(args.model, args.output, args.preset)
    files = (
        [result]
        if result.is_file()
        else [path for path in result.rglob("*") if path.is_file()]
    )
    write_json(
        args.report,
        {
            "backend": args.backend,
            **({"preset": args.preset} if args.backend == "onnx" else {}),
            "status": "exported",
            "path": os.fspath(result),
            "bytes": sum(path.stat().st_size for path in files),
        },
    )


if __name__ == "__main__":
    main()
