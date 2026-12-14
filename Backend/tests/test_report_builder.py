from tools.report_builder import build_html, build_markdown, strip_images


def model_state():
    return {
        "csv_path": "data/abcd1234_titanic.csv",
        "question": "Which passengers survive?",
        "data_summary": "Rows: 10, Columns: 3",
        "plan": "**Approach:** predictive",
        "cleaning_log": "- filled 2 missing values",
        "eda_insights": "- 38% survived",
        "chart_files": [],
        "cleaning_code": "print('clean')",
        "eda_code": "print('eda')",
        "needs_modeling": True,
        "target_column": "Survived",
        "task_type": "classification",
        "target_reason": "binary outcome",
        "excluded_features": [],
        "critic_findings": [
            {"severity": "warning", "check": "cv_test_gap", "detail": "gap of 0.07"}
        ],
        "critic_report": "- check the gap",
        "critic_retries": 0,
        "model_results": {
            "best_model": "XGBoost",
            "cv_folds": 5,
            "cv_metric": "roc_auc",
            "results": {
                "Dummy (always most common class)": {"cv_mean": 0.5, "cv_std": 0.0},
                "XGBoost": {"cv_mean": 0.88, "cv_std": 0.02},
            },
            "n_test": 179,
            "test_metrics": {"roc_auc": 0.81, "accuracy": 0.8},
            "features": ["Sex", "Pclass"],
            "dropped": {"Name": "too many unique text values"},
            "top_features": [{"feature": "Sex_female", "importance": 1.4}],
            "explain_files": [],
            "model_file": "xgboost_Survived.joblib",
        },
    }


def test_report_contains_the_key_sections():
    md = build_markdown(model_state(), "Short summary text.")
    assert "# Data analysis report" in md
    assert "**Dataset:** titanic.csv" in md
    assert "Which passengers survive?" in md
    assert "Short summary text." in md
    assert "XGBoost (best)" in md
    assert "gap of 0.07" in md
    assert "Limitations" in md


def test_descriptive_report_has_no_model_sections():
    state = model_state()
    state["needs_modeling"] = False
    md = build_markdown(state, "Answer.")
    assert "(best)" not in md
    assert "Critic review" not in md
    assert "No predictive model was trained" in md


def test_strip_images_replaces_image_lines():
    out = strip_images("![shap importance](IMG:run/shap_importance.png)\n")
    assert "IMG:" not in out
    assert "shap importance" in out


def test_build_html_embeds_images(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "c.png").write_bytes(b"not-really-a-png")
    html = build_html("![c](IMG:run/c.png)\n", tmp_path)
    assert "data:image/png;base64," in html
    assert "IMG:" not in html


def test_build_html_survives_a_missing_image(tmp_path):
    html = build_html("![c](IMG:run/missing.png)\n", tmp_path)
    assert "<html>" in html