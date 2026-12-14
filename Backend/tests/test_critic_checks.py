import numpy as np
import pandas as pd

from tools.critic_checks import review_run, single_feature_scores


def make_info(features, cv=0.90, test=0.88, n_test=120):
    return {
        "results": {
            "Dummy (always most common class)": {"cv_mean": 0.5, "cv_std": 0.0},
            "XGBoost": {"cv_mean": cv, "cv_std": 0.01},
        },
        "best_model": "XGBoost",
        "cv_metric": "roc_auc",
        "test_metrics": {"roc_auc": test, "accuracy": 0.8},
        "target": "target",
        "features": features,
        "n_test": n_test,
        "class_balance": {"0": 0.5, "1": 0.5},
    }


def make_data(leaky, n=400):
    rng = np.random.default_rng(0)
    signal = rng.normal(size=n)
    target = (signal + rng.normal(scale=1.0, size=n) > 0).astype(int)
    df = pd.DataFrame({"signal": signal, "noise": rng.normal(size=n), "target": target})
    if leaky:
        df["leak"] = target  # a column that simply copies the answer
    return df


def test_single_feature_scores_flag_the_leak():
    df = make_data(leaky=True)
    scores = single_feature_scores(
        df, "target", ["signal", "noise", "leak"], "classification"
    )
    assert scores["leak"] > 0.97
    assert scores["signal"] < 0.95
    assert scores["noise"] < 0.65


def test_review_reports_leakage_as_an_error():
    df = make_data(leaky=True)
    findings = review_run(df, make_info(["signal", "noise", "leak"]), "classification")
    leaks = [f for f in findings if f["check"] == "leakage"]
    assert leaks and leaks[0]["features"] == ["leak"]
    assert leaks[0]["severity"] == "error"


def test_review_finds_no_leakage_in_clean_data():
    df = make_data(leaky=False)
    findings = review_run(df, make_info(["signal", "noise"]), "classification")
    assert all(f["check"] != "leakage" for f in findings)


def test_review_warns_about_cv_test_gap_and_small_test_set():
    df = make_data(leaky=False)
    info = make_info(["signal"], cv=0.90, test=0.80, n_test=60)
    checks = {f["check"] for f in review_run(df, info, "classification")}
    assert "cv_test_gap" in checks
    assert "small_test" in checks


def test_review_warns_when_the_model_barely_beats_the_dummy():
    df = make_data(leaky=False)
    info = make_info(["signal"], cv=0.52, test=0.51)
    checks = {f["check"] for f in review_run(df, info, "classification")}
    assert "weak_model" in checks