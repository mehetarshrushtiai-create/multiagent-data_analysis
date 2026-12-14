"""
Evaluation harness: runs the full agent pipeline on several datasets and compares it
with a plain scikit-learn baseline.

Run from the project root, with the venv active:
    python evaluation/run_eval.py                 (all datasets)
    python evaluation/run_eval.py titanic wine    (only these)
    python evaluation/run_eval.py --list          (show dataset names)
"""
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from graph import graph
from tools.ml_utils import build_preprocessor, pick_features
from tools.ml_utils import test_metrics as compute_metrics

EVAL_DIR = ROOT / "evaluation"
DATA_DIR = ROOT / "data" / "eval"
RESULTS_JSON = EVAL_DIR / "results.json"
RESULTS_MD = EVAL_DIR / "results.md"

PAUSE_BETWEEN_RUNS = 8  # seconds, to stay under free-tier rate limits


# ---------------------------------------------------------------- datasets
def spec(csv, target, task, question, synthetic=False):
    return {
        "csv": str(csv),
        "target": target,
        "task": task,
        "question": question,
        "synthetic": synthetic,
    }


def build_titanic():
    src = ROOT / "data" / "titanic.csv"
    if not src.exists():
        raise FileNotFoundError("data/titanic.csv not found")
    dst = DATA_DIR / "titanic.csv"
    shutil.copy(src, dst)
    return spec(dst, "Survived", "classification",
                "Which passengers were most likely to survive?")


def build_breast_cancer():
    from sklearn.datasets import load_breast_cancer
    df = load_breast_cancer(as_frame=True).frame.copy()
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    df = df.drop(columns=["target"])
    path = DATA_DIR / "breast_cancer.csv"
    df.to_csv(path, index=False)
    return spec(path, "diagnosis", "classification",
                "Can we predict whether a tumor is malignant or benign from its measurements?")


def build_wine():
    from sklearn.datasets import load_wine
    d = load_wine(as_frame=True)
    df = d.frame.copy()
    df["cultivar"] = df["target"].map(dict(enumerate(d.target_names)))
    df = df.drop(columns=["target"])
    path = DATA_DIR / "wine.csv"
    df.to_csv(path, index=False)
    return spec(path, "cultivar", "classification",
                "Can we predict which cultivar a wine comes from based on its chemistry?")


def build_diabetes():
    from sklearn.datasets import load_diabetes
    df = load_diabetes(as_frame=True).frame.copy()
    df = df.rename(columns={"target": "disease_progression"})
    path = DATA_DIR / "diabetes.csv"
    df.to_csv(path, index=False)
    return spec(path, "disease_progression", "regression",
                "What factors drive disease progression after one year?")


def build_credit_g():
    from sklearn.datasets import fetch_openml
    df = fetch_openml("credit-g", version=1, as_frame=True).frame.copy()
    df = df.rename(columns={"class": "credit_risk"})
    for col in df.columns:
        if str(df[col].dtype) == "category":
            df[col] = df[col].astype(str)
    path = DATA_DIR / "credit_g.csv"
    df.to_csv(path, index=False)
    return spec(path, "credit_risk", "classification",
                "Which applicants are most likely to be a bad credit risk?")


def build_california():
    from sklearn.datasets import fetch_california_housing
    df = fetch_california_housing(as_frame=True).frame.copy()
    df = df.sample(n=5000, random_state=42).reset_index(drop=True)
    path = DATA_DIR / "california.csv"
    df.to_csv(path, index=False)
    return spec(path, "MedHouseVal", "regression",
                "What factors drive median house value in a district?")


def build_housing_demo():
    src = ROOT / "data" / "housing_demo.csv"
    if not src.exists():
        raise FileNotFoundError("data/housing_demo.csv not found (run make_demo_data.py)")
    dst = DATA_DIR / "housing_demo.csv"
    shutil.copy(src, dst)
    return spec(dst, "price", "regression", "What factors drive house prices?", synthetic=True)


DATASETS = {
    "titanic": build_titanic,
    "breast_cancer": build_breast_cancer,
    "wine": build_wine,
    "diabetes": build_diabetes,
    "credit_g": build_credit_g,
    "california": build_california,
    "housing_demo": build_housing_demo,
}


# ---------------------------------------------------------------- scoring
METRIC_KEY = {"ROC-AUC": "roc_auc", "weighted F1": "f1_weighted", "RMSE": "rmse"}


def choose_metric(task, test_metrics, n_classes):
    if task == "regression":
        return "RMSE"
    if n_classes == 2 and "roc_auc" in test_metrics:
        return "ROC-AUC"
    return "weighted F1"


def baseline_scores(csv, target, task):
    """One Random Forest, same preprocessing helper, raw data, same split settings."""
    df = pd.read_csv(csv).dropna(subset=[target])
    features, _ = pick_features(df, target)
    X, y = df[features], df[target]

    if task == "classification":
        y = pd.Series(LabelEncoder().fit_transform(y), index=y.index)
        stratify = y if y.value_counts().min() >= 2 else None
        model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    else:
        stratify = None
        model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    pipe = Pipeline([("prep", build_preprocessor(X)), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = None
    if task == "classification" and y.nunique() == 2:
        proba = pipe.predict_proba(X_test)[:, 1]
    return compute_metrics(task, y_test, pred, proba), int(len(X_test))


def verdict(metric, pipe_value, base_value):
    if metric == "RMSE":
        if not base_value:
            return "tie"
        rel = (base_value - pipe_value) / base_value
        return "better" if rel > 0.02 else "worse" if rel < -0.02 else "tie"
    diff = pipe_value - base_value
    return "better" if diff > 0.01 else "worse" if diff < -0.01 else "tie"


def run_pipeline(csv, question):
    last = None
    for attempt in range(2):
        try:
            return graph.invoke({"csv_path": csv, "question": question})
        except Exception as e:
            last = e
            msg = str(e).lower()
            limited = any(k in msg for k in ("429", "resource_exhausted", "rate limit"))
            if attempt == 0 and limited:
                print("   rate limit hit, waiting 65 seconds, then retrying once...")
                time.sleep(65)
                continue
            break
    raise last


# ---------------------------------------------------------------- one dataset
def run_one(name):
    row = {
        "dataset": name, "status": "skipped", "task": "", "rows": None,
        "synthetic": False, "expected_target": "", "chosen_target": "",
        "target_ok": None, "analysis_type": "", "metric": "", "pipeline": None,
        "baseline": None, "verdict": "", "best_model": "", "seconds": None,
        "attempts": None, "removed": [], "critic_warnings": None,
        "n_test_pipeline": None, "n_test_baseline": None, "r2": None, "error": "",
    }

    try:
        s = DATASETS[name]()
    except Exception as e:
        row["error"] = f"could not prepare the dataset: {e}"
        return row

    row.update(task=s["task"], expected_target=s["target"], synthetic=s["synthetic"])
    row["rows"] = int(len(pd.read_csv(s["csv"])))

    start = time.time()
    try:
        result = run_pipeline(s["csv"], s["question"])
    except Exception as e:
        row.update(status="failed", error=str(e)[:300], seconds=round(time.time() - start, 1))
        return row
    row["seconds"] = round(time.time() - start, 1)

    row["analysis_type"] = result.get("analysis_type", "")
    if row["analysis_type"] != "predictive":
        row.update(status="wrong_route",
                   error=f"the planner chose '{row['analysis_type']}' for a predictive question")
        return row

    mr = result.get("model_results") or {}
    if mr.get("error"):
        row.update(status="failed", error=mr["error"][:300])
        return row

    row["chosen_target"] = result.get("target_column", "")
    row["target_ok"] = row["chosen_target"].lower() == s["target"].lower()
    row["best_model"] = mr.get("best_model", "")
    row["attempts"] = result.get("critic_retries", 0) + 1
    row["removed"] = result.get("excluded_features", [])
    row["critic_warnings"] = sum(
        1 for f in result.get("critic_findings", []) if f["severity"] != "info"
    )
    row["n_test_pipeline"] = mr.get("n_test")
    tm = mr.get("test_metrics", {})
    row["r2"] = tm.get("r2")

    n_classes = len(mr.get("classes") or [])
    metric = choose_metric(s["task"], tm, n_classes)
    row["metric"] = metric
    row["pipeline"] = tm.get(METRIC_KEY[metric])

    if not row["target_ok"]:
        row["status"] = "wrong_target"
        row["error"] = f"expected '{s['target']}' but the pipeline predicted '{row['chosen_target']}'"
        return row

    try:
        base_tm, n_test_base = baseline_scores(s["csv"], s["target"], s["task"])
        row["baseline"] = base_tm.get(METRIC_KEY[metric])
        row["n_test_baseline"] = n_test_base
        row["verdict"] = verdict(metric, row["pipeline"], row["baseline"])
        row["status"] = "ok"
    except Exception as e:
        row.update(status="failed", error=f"baseline failed: {e}"[:300])
    return row


# ---------------------------------------------------------------- reporting
def fmt(v):
    return "-" if v is None else f"{v:.4g}"


def notes_for(r):
    n = []
    if r["synthetic"]:
        n.append("synthetic data")
    if r["attempts"] and r["attempts"] > 1:
        n.append(f"critic retried, removed: {', '.join(r['removed'])}")
    if r["status"] == "ok" and r["n_test_pipeline"] != r["n_test_baseline"]:
        n.append("test sets differ in size")
    if r["r2"] is not None and r["task"] == "regression":
        n.append(f"R2 {r['r2']}")
    if r["status"] != "ok" and r["error"]:
        n.append(r["error"].replace("|", "/").replace("\n", " ")[:120])
    return "; ".join(n)


def write_outputs(results):
    ordered = [results[n] for n in DATASETS if n in results]
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    ran = [r for r in ordered if r["status"] != "skipped"]
    ok = [r for r in ordered if r["status"] == "ok"]
    target_checked = [r for r in ran if r["target_ok"] is not None]

    lines = ["# Evaluation results", ""]
    lines.append(
        f"Datasets run: {len(ran)} of {len(ordered)}. Completed with a baseline "
        f"comparison: {len(ok)}."
    )
    if target_checked:
        good = sum(1 for r in target_checked if r["target_ok"])
        lines.append(f"Target column identified correctly: {good} of {len(target_checked)}.")
    if ok:
        counts = {v: sum(1 for r in ok if r["verdict"] == v) for v in ("better", "tie", "worse")}
        lines.append(
            f"Against the baseline: better {counts['better']}, tie {counts['tie']}, "
            f"worse {counts['worse']}."
        )
        secs = [r["seconds"] for r in ok if r["seconds"] is not None]
        if secs:
            lines.append(f"Median pipeline runtime: {statistics.median(secs):.0f} seconds.")
    lines.append("")

    header = ("| Dataset | Task | Rows | Target found | Metric | Pipeline | Baseline | "
              "Verdict | Best model | Time (s) | Notes |")
    lines += [header, "|" + "|".join(["---"] * 11) + "|"]
    for r in ordered:
        found = {True: "yes", False: "NO", None: "-"}[r["target_ok"]]
        lines.append(
            f"| {r['dataset']} | {r['task'] or '-'} | {r['rows'] or '-'} | {found} | "
            f"{r['metric'] or '-'} | {fmt(r['pipeline'])} | {fmt(r['baseline'])} | "
            f"{r['verdict'] or r['status']} | {r['best_model'] or '-'} | "
            f"{fmt(r['seconds'])} | {notes_for(r)} |"
        )

    lines += [
        "",
        "## How to read this",
        "- **Pipeline** is the full agent graph (planner, cleaner, EDA, 4 models with "
        "cross-validation, critic). **Baseline** is one Random Forest (300 trees) with the "
        "same preprocessing helper on the raw CSV, with no LLM involved.",
        "- Both are scored on a held-out 20% test split (seed 42). ROC-AUC and weighted F1: "
        "higher is better. RMSE: lower is better.",
        "- **Verdict** counts as a tie when the difference is within 0.01 (classification) "
        "or 2% of RMSE (regression), which is within normal noise for these dataset sizes.",
        "",
        "## Caveats",
        "- One train/test split per dataset, so differences between pipeline and baseline "
        "are noisy.",
        "- Several datasets are small and easy, so scores are naturally high.",
        "- The cleaning step is written by an LLM, so the pipeline may differ slightly "
        "between runs of the same dataset.",
        "- The pipeline's accuracy is not expected to beat a strong baseline by much. "
        "Its value is the automation and the safeguards (leakage check, cross-validation, "
        "honest reporting).",
    ]
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = sys.argv[1:]
    if "--list" in args:
        print("Datasets:", ", ".join(DATASETS))
        return

    names = [a for a in args if not a.startswith("--")] or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        print("Unknown dataset(s):", ", ".join(unknown))
        print("Available:", ", ".join(DATASETS))
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    if RESULTS_JSON.exists():
        try:
            results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    for i, name in enumerate(names, 1):
        print(f"\n[{i}/{len(names)}] {name} ...")
        row = run_one(name)
        results[name] = row
        write_outputs(results)  # save after every dataset, so a crash loses nothing

        if row["status"] == "ok":
            print(f"   {row['metric']}: pipeline {fmt(row['pipeline'])}, "
                  f"baseline {fmt(row['baseline'])} -> {row['verdict']} "
                  f"({row['seconds']}s, attempts: {row['attempts']})")
        else:
            print(f"   {row['status']}: {row['error']}")

        if i < len(names):
            time.sleep(PAUSE_BETWEEN_RUNS)

    print(f"\nDone. Results written to:\n  {RESULTS_MD}\n  {RESULTS_JSON}")


if __name__ == "__main__":
    main()