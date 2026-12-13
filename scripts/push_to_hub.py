"""Publish merged model weights and the SQLPilot Gradio Space."""

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, SpaceHardware


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model-repo", required=True)
    parser.add_argument("--space-repo", required=True)
    args = parser.parse_args()
    if not (args.weights / "tokenizer.json").is_file() or not list(
        args.weights.glob("*.safetensors")
    ):
        parser.error(
            "Provide the merged model directory with its tokenizer and weights."
        )
    api = HfApi()
    api.whoami()
    api.create_repo(
        args.space_repo,
        repo_type="space",
        space_sdk="gradio",
        space_hardware=SpaceHardware.ZERO_A10G,
        exist_ok=True,
    )
    api.create_repo(args.model_repo, exist_ok=True)
    api.upload_folder(
        repo_id=args.model_repo,
        folder_path=args.weights,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.md",
            "*.jinja",
            "LICENSE",
            "NOTICE",
        ],
    )
    api.add_space_variable(args.space_repo, "SQLPILOT_MODEL", args.model_repo)
    with tempfile.TemporaryDirectory() as folder:
        staged = Path(folder) / "space"
        shutil.copytree("space", staged, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(
            "src/sqlpilot",
            staged / "sqlpilot",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        api.upload_folder(
            repo_id=args.space_repo, repo_type="space", folder_path=staged
        )


if __name__ == "__main__":
    main()
