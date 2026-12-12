"""Track local JSON reports and register adapters behind an accuracy gate."""

import argparse
import math
import os
from pathlib import Path
from typing import Any

from .data import read_json, write_json


def slice_score(report: dict[str, Any]) -> float:
    if (
        report["split"] != "slice"
        or report["limit"] is not None
        or report["overall"]["n"] != 100
    ):
        raise ValueError("Promotion requires the complete frozen Spider slice")
    score = float(report["overall"]["execution_accuracy"])
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid execution accuracy")
    return score


def check_candidate(candidate: dict[str, Any], champion: dict[str, Any]) -> None:
    for key in ("evaluation_sha256", "dataset_sha256"):
        if candidate[key] != champion[key]:
            raise ValueError(f"Evaluation datasets differ: {key}")
    if slice_score(candidate) < slice_score(champion):
        raise ValueError("Candidate execution accuracy is below the champion")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="sqlpilot")
    parser.add_argument("--name", default="sqlpilot-text2sql")
    commands = parser.add_subparsers(dest="command", required=True)
    gate = commands.add_parser("gate")
    gate.add_argument("--report", type=Path, required=True)
    gate.add_argument("--champion", type=Path, required=True)
    for action in ("log", "register"):
        command = commands.add_parser(action)
        command.add_argument("--report", type=Path, required=True)
        command.add_argument("--stage", required=True)
        if action == "register":
            command.add_argument("--adapter", type=Path, required=True)
            command.add_argument("--base", required=True)
    promote = commands.add_parser("promote")
    promote.add_argument("--version", required=True)
    args = parser.parse_args()
    if args.command == "gate":
        check_candidate(read_json(args.report), read_json(args.champion))
        print("Evaluation gate passed")
        return

    import mlflow
    from mlflow.exceptions import MlflowException

    uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///outputs/mlflow.db")
    Path("outputs").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient()
    if args.command == "promote":
        staging = client.get_model_version_by_alias(args.name, "staging")
        if staging.version != args.version:
            raise ValueError("Only the staged version can become champion")
        candidate = {
            key: staging.tags[key] for key in ("evaluation_sha256", "dataset_sha256")
        }
        candidate.update(
            split="slice",
            limit=None,
            overall={
                "n": 100,
                "execution_accuracy": staging.tags["execution_accuracy"],
            },
        )
        try:
            champion = client.get_model_version_by_alias(args.name, "champion")
        except MlflowException as error:
            if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
        else:
            previous = {
                key: champion.tags[key]
                for key in ("evaluation_sha256", "dataset_sha256")
            }
            previous.update(
                split="slice",
                limit=None,
                overall={
                    "n": 100,
                    "execution_accuracy": champion.tags["execution_accuracy"],
                },
            )
            check_candidate(candidate, previous)
        client.set_registered_model_alias(args.name, "champion", args.version)
        return

    report = read_json(args.report)
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=args.stage) as run:
        report["mlflow_run_id"] = run.info.run_id
        scores = report.get("overall", report)
        mlflow.log_metrics(
            {
                key: value
                for key, value in scores.items()
                if type(value) in (int, float) and math.isfinite(value)
            }
        )
        if args.command == "register":
            import hashlib

            digest = hashlib.sha256(
                (args.adapter / "adapter_model.safetensors").read_bytes()
            ).hexdigest()
            if digest != report.get("adapter_sha256"):
                raise ValueError("Adapter weights do not match the evaluation report")
            tags = {key: report[key] for key in ("evaluation_sha256", "dataset_sha256")}
            tags["execution_accuracy"] = str(slice_score(report))
            tags["base_model"] = args.base
            try:
                champion = client.get_model_version_by_alias(args.name, "champion")
            except MlflowException as error:
                if error.error_code != "RESOURCE_DOES_NOT_EXIST":
                    raise
            else:
                previous = {
                    key: champion.tags[key]
                    for key in ("evaluation_sha256", "dataset_sha256")
                }
                previous.update(
                    split="slice",
                    limit=None,
                    overall={
                        "n": 100,
                        "execution_accuracy": champion.tags["execution_accuracy"],
                    },
                )
                check_candidate(report, previous)
            mlflow.log_artifacts(str(args.adapter), "adapter")
            version = mlflow.register_model(
                f"runs:/{run.info.run_id}/adapter", args.name, tags=tags
            )
            client.set_registered_model_alias(args.name, "staging", version.version)
            report["registered_version"] = version.version
        write_json(args.report, report)
        mlflow.log_artifact(str(args.report))


if __name__ == "__main__":
    main()
