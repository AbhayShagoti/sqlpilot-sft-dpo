# Phase 14 deployment verification

The local kind cluster ran Kubernetes 1.34.11 on Windows Docker Desktop.
Both containers became ready. A request through the Kubernetes service
asked “How many singers are there?” against `concert_singer`.

```json
{"sql": "SELECT count(*) FROM singer", "rows": [[6]]}
```

Terraform 1.13.5 validated the AWS configuration with AWS provider 6.75.0.
TFLint 0.59.1 passed recursively, including the optional SageMaker module.
AWS validation was local and created no AWS resources.

The [public Gradio Space](https://huggingface.co/spaces/acode26/sqlpilot)
is running on ZeroGPU with the [merged SmolLM2 checkpoint](https://huggingface.co/acode26/sqlpilot-model).
Its live endpoint returned the same query and count for the singer question.
