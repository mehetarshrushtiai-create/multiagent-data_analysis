import numpy as np
import pandas as pd

from tools.ml_utils import pick_features, run_models


def test_pick_features_drops_ids_constants_and_free_text():
    n = 100
    df = pd.DataFrame({
        "row_id": range(n),
        "constant": 1,
        "name": [f"person {i}" for i in range(n)],
        "age": np.linspace(20, 60, n),
        "group": ["a", "b"] * (n // 2),
        "target": [0, 1] * (n // 2),
    })
    kept, dropped = pick_features(df, "target")
    assert kept == ["age", "group"]
    assert dropped["row_id"] == "looks like an ID"
    assert dropped["constant"] == "constant column"
    assert dropped["name"] == "too many unique text values"


def test_run_models_classification(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    df = pd.DataFrame({
        "x": x,
        "colour": rng.choice(["red", "blue"], 200),
        "target": (x + rng.normal(scale=0.7, size=200) > 0).astype(int),
    })
    info = run_models(df, "target", "classification", save_dir=tmp_path)
    assert not info["best_model"].startswith("Dummy")
    assert "roc_auc" in info["test_metrics"]
    assert info["results"][info["best_model"]]["cv_mean"] > 0.6
    assert (tmp_path / info["model_file"]).exists()


def test_run_models_regression():
    rng = np.random.default_rng(2)
    x = rng.normal(size=200)
    df = pd.DataFrame({"x": x, "target": 3 * x + rng.normal(scale=0.3, size=200)})
    info = run_models(df, "target", "regression")
    assert {"rmse", "mae", "r2"} <= set(info["test_metrics"])
    assert info["test_metrics"]["r2"] > 0.8
    assert info["model_file"] is None