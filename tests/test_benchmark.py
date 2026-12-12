from sqlpilot.benchmark import summarize


def test_benchmark_uses_per_request_latency_and_throughput():
    rows = [
        {
            "correct": True,
            "exact": True,
            "valid": True,
            "extracted": False,
            "latency_ms": 10.0,
            "tokens": 3,
        },
        {
            "correct": False,
            "exact": False,
            "valid": True,
            "extracted": False,
            "latency_ms": 20.0,
            "tokens": 3,
        },
    ]
    report = summarize(rows)
    assert report["p50_ms"] == 10
    assert report["p95_ms"] == 20
    assert report["tokens_per_second"] == 200
    assert report["execution_accuracy"] == 0.5
