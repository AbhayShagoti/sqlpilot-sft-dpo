"""Track local JSON reports and register adapters behind an accuracy gate."""

import argparse
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .data import lf_bytes, read_json, write_json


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


def slice_digests(path: Path) -> set[str]:
    import hashlib

    normalized = lf_bytes(path.read_bytes())
    return {
        hashlib.sha256(normalized).hexdigest(),
        hashlib.sha256(normalized.replace(b"\n", b"\r\n")).hexdigest(),
    }


def same_evaluation(candidate: str, champion: str) -> bool:
    if candidate == champion:
        return True
    # Historical Windows reports hashed the frozen slice with CRLF newlines.
    slice_path = Path("eval/dev_slice_100.json")
    if not slice_path.is_file():
        return False
    allowed = slice_digests(slice_path)
    return candidate in allowed and champion in allowed


def check_candidate(candidate: dict[str, Any], champion: dict[str, Any]) -> None:
    if candidate["dataset_sha256"] != champion["dataset_sha256"]:
        raise ValueError("Evaluation datasets differ: dataset_sha256")
    if not same_evaluation(
        candidate["evaluation_sha256"], champion["evaluation_sha256"]
    ):
        raise ValueError("Evaluation datasets differ: evaluation_sha256")
    if slice_score(candidate) < slice_score(champion):
        raise ValueError("Candidate execution accuracy is below the champion")


def tagged_report(tags: Mapping[str, str]) -> dict[str, Any]:
    return {
        "split": "slice",
        "limit": None,
        "evaluation_sha256": tags["evaluation_sha256"],
        "dataset_sha256": tags["dataset_sha256"],
        "overall": {"n": 100, "execution_accuracy": tags["execution_accuracy"]},
    }


def gate_against_champion(client: Any, name: str, candidate: dict[str, Any]) -> None:
    from mlflow.exceptions import MlflowException

    try:
        registered = client.get_registered_model(name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
    else:
        if "champion" not in registered.aliases:
            return
        champion = client.get_model_version_by_alias(name, "champion")
        check_candidate(candidate, tagged_report(champion.tags))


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

    # MLflow's emoji status output can fail in redirected Windows consoles.
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    import mlflow

    uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///outputs/mlflow.db")
    Path("outputs").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient()
    if args.command == "promote":
        staging = client.get_model_version_by_alias(args.name, "staging")
        if str(staging.version) != args.version:
            raise ValueError("Only the staged version can become champion")
        gate_against_champion(client, args.name, tagged_report(staging.tags))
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
            gate_against_champion(client, args.name, report)
            mlflow.log_artifacts(str(args.adapter), "adapter")
            from mlflow.exceptions import MlflowException

            try:
                client.create_registered_model(args.name)
            except MlflowException as error:
                if error.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
            version = client.create_model_version(
                args.name,
                f"{run.info.artifact_uri}/adapter",
                run_id=run.info.run_id,
                tags=tags,
            )
            client.set_registered_model_alias(args.name, "staging", version.version)
            report["registered_version"] = version.version
        write_json(args.report, report)
        mlflow.log_artifact(str(args.report))


if __name__ == "__main__":
    main()
