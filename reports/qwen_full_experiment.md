# Full Qwen DPO and quantization experiment

Start from the [full Qwen SFT adapter](sft_qwen_full_training.json).
Its reference [frozen-slice evaluation](sft_qwen_full_slice.json) scored
45% execution accuracy on 100 questions.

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
