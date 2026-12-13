# SQLPilot deployment

## Local Kubernetes

Start Docker Desktop and install `kind` and `kubectl`. Put your Q4 GGUF at
`models/gguf-sft/model-Q4_K_M.gguf` and its matching Hugging Face tokenizer
in `models/merged-sft`. The API image bundles the public concert and flight
databases.

```powershell
uv run python scripts/kind_cluster.py up
uv run python scripts/kind_cluster.py smoke
uv run python scripts/kind_cluster.py down
```

The script uses Kubernetes 1.34 for compatibility with Docker hosts using
cgroup v1. It loads the local API image and mounts the model files read-only.
The two containers share a Pod. The API listens on port 8000 and connects to
llama-server on port 8080. The smoke test sends an actual SQL question
through the service. To deploy the base on another cluster, supply the
`sqlpilot-models` PVC and replace the API image with your registry image.

## AWS

Run `make tf-validate` to format-check, initialize, validate and lint the
configuration. Deployment requires AWS credentials, an allowed client CIDR,
and a budget notification email. The budget sends alerts, so costs can
continue beyond the threshold.

From `deploy/terraform/aws`, review the plan with `desired_count=0` before
creating any infrastructure. After approval, apply that plan and get
`terraform output -raw ecr_repository_url`. From the repository root, build
and push the two images to that repository using its `api` and `gguf` tags.
The ECR repository uses immutable tags.

```powershell
docker build -f deploy/demo.Dockerfile -t sqlpilot-demo:local .
docker build -f deploy/terraform/aws/api.Dockerfile --build-context tokenizer=models/merged-sft -t "${repository}:api" .
docker build -f deploy/terraform/aws/gguf.Dockerfile --build-context weights=outputs/fargate-weights -t "${repository}:gguf" .
```

Set `$repository` to the ECR URL and put the exported GGUF at
`outputs/fargate-weights/model.gguf` first. After ECR login and both pushes,
review a plan with `desired_count=1`. ECS exposes port 8000 only to the
configured CIDR. It uses a public task IP and is intended for a temporary
demo. Destroy test infrastructure after use. The optional SageMaker endpoint
requires a SageMaker-compatible image and the configured artifact in S3.

## Hugging Face

After authenticating with a write token, publish merged weights and the
Gradio Space from the project root.

```powershell
uv run --extra train python scripts/push_to_hub.py --weights models/merged-sft --model-repo YOUR_ACCOUNT/sqlpilot --space-repo YOUR_ACCOUNT/sqlpilot
```

Select ZeroGPU in Space settings. The publishing script uploads the app,
public demo data, and reusable SQLPilot code, and sets the model repository.
See the [Hugging Face ZeroGPU requirements](https://huggingface.co/docs/hub/spaces-zerogpu).
