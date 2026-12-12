"""Run greedy generation with a local Hugging Face model."""

import time
from pathlib import Path
from typing import Any


def load_tokenizer(model: str, *, revision: str | None = None) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model, revision=revision, padding_side="left"
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class Baseline:
    def __init__(
        self,
        model: str,
        device: str,
        threads: int,
        max_tokens: int,
        *,
        adapter: Path | None = None,
        backend: str = "torch",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        torch.set_num_threads(threads)
        self.torch = torch
        self.device = device
        self.max_tokens = max_tokens
        self.model: Any
        self.tokenizer = load_tokenizer(model)
        dtype = torch.float16 if device == "cuda" else torch.float32
        if backend == "onnx":
            from onnxruntime import SessionOptions
            from optimum.onnxruntime import ORTModelForCausalLM

            if adapter or device != "cpu":
                raise ValueError("ONNX expects merged weights and CPU")
            session = SessionOptions()
            session.intra_op_num_threads = threads
            self.model = ORTModelForCausalLM.from_pretrained(
                model, session_options=session
            )
            return
        loaded = AutoModelForCausalLM.from_pretrained(model, dtype=dtype)
        if adapter is not None:
            from peft import PeftModel

            loaded = PeftModel.from_pretrained(loaded, adapter)
        self.model = loaded.to(device).eval()

    def generate(
        self, prompts: list[list[dict[str, str]]], **generation: Any
    ) -> list[tuple[str, int, float]]:
        encoded = self.tokenizer.apply_chat_template(
            prompts, tokenize=False, add_generation_prompt=True
        )
        batch = self.tokenizer(
            encoded, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(self.device)
        started = time.perf_counter()
        generation.setdefault("do_sample", False)
        with self.torch.inference_mode():
            output = self.model.generate(
                **batch,
                **generation,
                max_new_tokens=self.max_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000 / len(prompts)
        generated = output[:, batch.input_ids.shape[1] :]
        eos: Any = self.model.generation_config.eos_token_id
        stop_ids = set(eos if isinstance(eos, list) else [eos])
        results = []
        for sequence in generated.tolist():
            count = len(sequence)
            for index, token in enumerate(sequence):
                if token in stop_ids or token == self.tokenizer.pad_token_id:
                    count = index + 1
                    break
            results.append(
                (
                    self.tokenizer.decode(sequence[:count], skip_special_tokens=True),
                    count,
                    elapsed,
                )
            )
        return results
