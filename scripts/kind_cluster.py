"""Start and smoke-test a local SQLPilot cluster."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def run(*command: str) -> None:
    subprocess.run(command, check=True)


def check_smoke_payload(payload: dict) -> None:
    sql = payload["choices"][0]["message"]["content"]
    rows = payload["rows"]
    if not sql or rows != [[6]]:
        raise SystemExit(
            "Smoke requires executable SQL that counts the 6 concert singers; "
            f"got sql={sql!r} rows={rows!r}"
        )


def smoke(context: str) -> None:
    # Run from the API pod to check service DNS and routing through Kubernetes.
    script = """
import json
from urllib.request import Request, urlopen

address = "http://sqlpilot"
with urlopen(address + "/healthz", timeout=10) as response:
    assert json.load(response)["status"] == "ok"

body = {
    "model": "sqlpilot",
    "db_id": "concert_singer",
    "execute": True,
    "messages": [{"role": "user", "content": "How many singers are there?"}],
}
request = Request(
    address + "/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=120) as response:
    print(json.dumps(json.load(response)))
"""
    completed = subprocess.run(
        [
            "kubectl",
            "--context",
            context,
            "exec",
            "deployment/sqlpilot",
            "-c",
            "api",
            "--",
            "python",
            "-c",
            script,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    check_smoke_payload(payload)
    print(
        json.dumps(
            {
                "sql": payload["choices"][0]["message"]["content"],
                "rows": payload["rows"],
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["up", "smoke", "down"])
    parser.add_argument("--name", default="sqlpilot")
    args = parser.parse_args()
    context = f"kind-{args.name}"
    if args.action == "smoke":
        smoke(context)
    elif args.action == "down":
        run("kind", "delete", "cluster", "--name", args.name)
    else:
        models = Path("models").resolve(strict=True)
        for file in ("gguf-sft/model-Q4_K_M.gguf", "merged-sft/tokenizer.json"):
            if not (models / file).is_file():
                parser.error(f"Missing artifact: {models / file}")
        run(
            "docker",
            "build",
            "-f",
            "deploy/demo.Dockerfile",
            "-t",
            "sqlpilot-demo:local",
            ".",
        )
        config = {
            "kind": "Cluster",
            "apiVersion": "kind.x-k8s.io/v1alpha4",
            "nodes": [
                {
                    "role": "control-plane",
                    "extraMounts": [
                        {
                            "hostPath": models.as_posix(),
                            "containerPath": "/sqlpilot-models",
                            "readOnly": True,
                        }
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kind.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            run(
                "kind",
                "create",
                "cluster",
                "--name",
                args.name,
                "--image",
                "kindest/node:v1.34.11",
                "--config",
                str(path),
                "--wait",
                "180s",
            )
        run("kind", "load", "docker-image", "sqlpilot-demo:local", "--name", args.name)
        run("kubectl", "--context", context, "apply", "-k", "deploy/k8s/overlays/kind")
        run(
            "kubectl",
            "--context",
            context,
            "rollout",
            "status",
            "deployment/sqlpilot",
            "--timeout=300s",
        )


if __name__ == "__main__":
    main()
