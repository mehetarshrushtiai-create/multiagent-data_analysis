import re
from pathlib import Path

import mlflow

DB_PATH = Path(__file__).resolve().parent.parent / "mlflow.db"


def _clean(name: str) -> str:
    """MLflow metric names can't contain brackets and some other symbols."""
    return re.sub(r"[^A-Za-z0-9_.\- /]", "", name).strip().replace(" ", "_")


def log_run(info: dict, question: str, dataset: str, artifact_paths: list) -> None:
    mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")
    mlflow.set_experiment("data-analyst-agents")

    attempt = info.get("attempt", 1)
    run_name = f"{dataset} | {info['best_model']}"
    if attempt > 1:
        run_name += f" | attempt {attempt}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "dataset": dataset[:200],
            "question": question[:250],
            "target": info["target"],
            "task": info["task"],
            "best_model": info["best_model"],
            "n_features": len(info["features"]),
            "cv_metric": info["cv_metric"],
            "cv_folds": info["cv_folds"],
            "attempt": attempt,
            "excluded_features": ",".join(info.get("excluded", []))[:250] or "none",
        })
        for name, m in info["results"].items():
            mlflow.log_metric(f"cv_{_clean(name)}", m["cv_mean"])
        for key, value in info["test_metrics"].items():
            mlflow.log_metric(f"test_{key}", value)
        for path in artifact_paths:
            if Path(path).exists():
                mlflow.log_artifact(str(path))