param(
    [string]$Python = ".venv/project/Scripts/python.exe",
    [string]$LlamaSource = "outputs/llama-cpp/source/llama.cpp-b13171",
    [string]$LlamaBin = "outputs/llama-cpp/bin",
    [switch]$WaitForMining
)

$ErrorActionPreference = "Stop"

function Run-Python {
    & $Python @args
    if ($LASTEXITCODE) { throw "Python failed with exit code $LASTEXITCODE" }
}

$base = "models/Qwen2.5-0.5B-Instruct"
$sft = "models/sft-qwen-full-final"
$merged = "models/qwen-full-merged-sft"
$pairs = "outputs/qwen-full-pairs.json"
while ($WaitForMining -and !(Test-Path reports/qwen_full_preferences.json)) {
    Start-Sleep -Seconds 30
}
if (!(Test-Path $pairs) -or !(Test-Path reports/qwen_full_preferences.json)) {
    throw "Finish Qwen preference mining before starting this script."
}

if (!(Test-Path "$merged/tokenizer.json")) {
    Run-Python -m sqlpilot.dpo merge --model $base --adapter $sft --output $merged
}
foreach ($beta in @("0.1", "0.3")) {
    $tag = $beta.Replace(".", "")
    $adapter = "models/qwen-full-dpo-$tag"
    $trainReport = "reports/qwen_full_dpo_${tag}_train.json"
    $evalReport = "reports/qwen_full_dpo_${tag}_slice.json"
    if (!(Test-Path $trainReport)) {
        Run-Python -m sqlpilot.dpo train --model $merged --pairs $pairs --config configs/sft_full.yaml --steps 100 --resume --beta $beta --device cuda --output $adapter --report $trainReport
    }
    if (!(Test-Path $evalReport)) {
        Run-Python -m sqlpilot baseline --model $merged --adapter $adapter --device cuda --output $evalReport
    }
}

$ranked = foreach ($tag in @("01", "03")) {
    $report = Get-Content "reports/qwen_full_dpo_${tag}_slice.json" -Raw | ConvertFrom-Json
    [pscustomobject]@{ Tag = $tag; Accuracy = $report.overall.execution_accuracy }
}
$winner = $ranked | Sort-Object -Property @{Expression = "Accuracy"; Descending = $true}, Tag | Select-Object -First 1
$candidate = "models/qwen-full-merged-dpo-$($winner.Tag)"
if (!(Test-Path "$candidate/tokenizer.json")) {
    Run-Python -m sqlpilot.dpo merge --model $merged --adapter "models/qwen-full-dpo-$($winner.Tag)" --output $candidate
}
$reference = "reports/qwen_full_benchmark_torch.json"
Run-Python -m sqlpilot.benchmark --model $candidate --backend torch --limit 100 --output $reference
Run-Python -m sqlpilot.export gguf --model $candidate --output models/qwen-full-gguf --llama-dir $LlamaSource --quantizer "$LlamaBin/llama-quantize.exe" --report reports/qwen_full_export_gguf.json

$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
$listener.Start()
$port = $listener.LocalEndpoint.Port
$listener.Stop()
$url = "http://127.0.0.1:$port"
$gguf = "models/qwen-full-gguf/model-Q4_K_M.gguf"
$server = Start-Process "$LlamaBin/llama-server.exe" -WindowStyle Hidden -PassThru -ArgumentList @("-m", $gguf, "--host", "127.0.0.1", "--port", $port, "--threads", "6", "--ctx-size", "2048", "--parallel", "1")
try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        if ($server.HasExited) { throw "llama-server exited during startup." }
        try {
            $ready = (Invoke-RestMethod "$url/health" -TimeoutSec 2).status -eq "ok"
            if ($ready) { break }
        } catch {
            Start-Sleep -Seconds 2
        }
    }
    if (!$ready) { throw "llama-server did not become ready." }
    Run-Python -m sqlpilot.benchmark --backend gguf --model $gguf --tokenizer $candidate --gguf-server $url --server-pid $server.Id --limit 100 --reference $reference --output reports/qwen_full_benchmark_gguf.json
} finally {
    if (!$server.HasExited) { Stop-Process -Id $server.Id }
}
Run-Python -m sqlpilot.export onnx --model $candidate --output models/qwen-full-onnx --report reports/qwen_full_export_onnx.json
Run-Python -m sqlpilot.benchmark --backend onnx --model models/qwen-full-onnx/int8 --limit 100 --reference $reference --output reports/qwen_full_benchmark_onnx.json
