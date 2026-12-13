# Full Qwen DPO and quantization experiment

Start from the [full Qwen SFT adapter](sft_qwen_full_training.json).
Its reference [frozen-slice evaluation](sft_qwen_full_slice.json) scored
45% execution accuracy on 100 questions.

## Results

[Preference mining](qwen_full_preferences.json) evaluated four samples on
each of 2,000 training questions and produced 1,412 pairs. At least one
sample answered correctly on 69.9% of the questions with an executable
reference. Each DPO variant trained for 100 optimizer steps on the GTX 1650.

| Checkpoint | Execution accuracy | Valid SQL |
| --- | ---: | ---: |
| [SFT](sft_qwen_full_slice.json) | 45% | 72% |
| [DPO beta 0.1](qwen_full_dpo_01_slice.md) | 44% | 70% |
| [DPO beta 0.3](qwen_full_dpo_03_slice.md) | 44% | 70% |

SFT remains the accuracy reference. The DPO variants tied, so the CPU
benchmarks use the merged beta 0.1 checkpoint. All CPU results use six
threads on an Intel Core i5-10300H and the same frozen 100 questions.

| CPU runtime | Execution accuracy | Model size | Median latency | p95 latency |
| --- | ---: | ---: | ---: | ---: |
| [PyTorch float32](qwen_full_benchmark_torch.json) | 44% | 1,900 MiB | 2.79 s | 9.02 s |
| [GGUF Q4_K_M](qwen_full_benchmark_gguf.json) | 45% | 379 MiB | 1.42 s | 3.15 s |
| [ONNX float32](qwen_full_benchmark_onnx_fp32.json) | 44% | 1,901 MiB | 2.57 s | 8.43 s |
| [ONNX int8 AVX2](qwen_full_benchmark_onnx.json) | 8% | 488 MiB | 2.08 s | 6.78 s |
| [ONNX int8 AVX2 reduced range](qwen_full_benchmark_onnx_reduced.json) | 7% | 488 MiB | 1.90 s | 7.69 s |

GGUF was the smallest and fastest tested artifact. The float32 ONNX control
matched PyTorch on accuracy. The reduced-range int8 rerun still lost accuracy
on this machine.

## Reproduce the run

From the repository root on a CUDA machine with the training, ONNX and
GGUF export extras installed, mine four candidates for each of 2,000
training questions. The checkpoint directory can be reused with the
same settings to continue a stopped run.

```powershell
python -m sqlpilot.preferences --device cuda --model models/Qwen2.5-0.5B-Instruct --adapter models/sft-qwen-full-final --examples 2000 --candidates 4 --checkpoint-dir outputs/qwen-full-mining --output outputs/qwen-full-pairs.json --report reports/qwen_full_preferences.json
```

Run `scripts/qwen_experiments.ps1` with the local Python executable and the
llama.cpp source and binaries. It trains one adapter per beta value
(0.1 and 0.3) for 100 optimizer steps each, evaluates both on the frozen
slice, and benchmarks the best DPO candidate in PyTorch, GGUF Q4_K_M
and ONNX int8 on CPU. Quantization comparisons use the same questions and
thread count across backends.

For the ONNX follow-up, benchmark the export's `fp32` directory, then export
to a separate directory with `--preset avx2_reduced_range` and benchmark its
`int8` directory with the same PyTorch reference.
