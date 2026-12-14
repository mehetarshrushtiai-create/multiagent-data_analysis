from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def pick_features(df: pd.DataFrame, target: str):
    """Choose usable feature columns and say why the others were dropped."""
    kept, dropped = [], {}
    n = len(df)
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        if s.nunique(dropna=True) <= 1:
            dropped[col] = "constant column"
        elif pd.api.types.is_numeric_dtype(s):
            if pd.api.types.is_integer_dtype(s) and s.nunique() == n:
                dropped[col] = "looks like an ID"
            else:
                kept.append(col)
        else:
            if s.nunique() > 50 or s.nunique() > 0.5 * n:
                dropped[col] = "too many unique text values"
            else:
                kept.append(col)
    return kept, dropped


def build_preprocessor(X: pd.DataFrame):
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )


def get_models(task: str) -> dict:
    """Return {name: model}. The FIRST entry is the dummy baseline."""
    if task == "classification":
        models = {
            "Dummy (always most common class)": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(
                n_estimators=300, random_state=42, n_jobs=-1
            ),
        }
        if HAS_XGB:
            models["XGBoost"] = XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.1,
                eval_metric="logloss", random_state=42,
            )
    else:
        models = {
            "Dummy (always the mean)": DummyRegressor(strategy="mean"),
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(
                n_estimators=300, random_state=42, n_jobs=-1
            ),
        }
        if HAS_XGB:
            models["XGBoost"] = XGBRegressor(
                n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42
            )
    return models


def test_metrics(task, y_test, pred, proba=None) -> dict:
    if task == "classification":
        m = {
            "accuracy": accuracy_score(y_test, pred),
            "f1_weighted": f1_score(y_test, pred, average="weighted"),
        }
        if proba is not None:
            m["roc_auc"] = roc_auc_score(y_test, proba)
    else:
        m = {
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "mae": mean_absolute_error(y_test, pred),
            "r2": r2_score(y_test, pred),
        }
    return {k: round(float(v), 4) for k, v in m.items()}


def _dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)


def explain_model(pipe, X_train, X_test, out_dir) -> dict:
    """SHAP explanation for a fitted pipeline. Saves charts, returns top features."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]
    names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]

    background = _dense(prep.transform(X_train))
    if len(background) > 100:
        idx = np.random.RandomState(42).choice(len(background), 100, replace=False)
        background = background[idx]
    data = _dense(prep.transform(X_test))[:300]

    if isinstance(model, (RandomForestClassifier, RandomForestRegressor)) or (
        HAS_XGB and isinstance(model, (XGBClassifier, XGBRegressor))
    ):
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(data, check_additivity=False)
    else:
        explainer = shap.LinearExplainer(model, background)
        values = explainer.shap_values(data)

    if isinstance(values, list):  # older SHAP: one array per class
        values = np.stack(values, axis=-1)
    values = np.asarray(values)

    multiclass = False
    if values.ndim == 3:
        if values.shape[2] == 2:
            values = values[:, :, 1]  # positive class
        else:
            multiclass = True

    if multiclass:
        importance = np.abs(values).mean(axis=(0, 2))
    else:
        importance = np.abs(values).mean(axis=0)

    files = []

    # chart 1: which features matter most
    plt.figure()
    if multiclass:
        order = np.argsort(importance)[::-1][:15][::-1]
        plt.barh([names[i] for i in order], importance[order])
        plt.xlabel("mean |SHAP value| (averaged over classes)")
    else:
        shap.summary_plot(values, data, feature_names=names, plot_type="bar", show=False)
    plt.title("Feature importance (SHAP)")
    plt.savefig(out_dir / "shap_importance.png", dpi=100, bbox_inches="tight")
    plt.close()
    files.append("shap_importance.png")

    # chart 2: direction of each feature's effect (not for multiclass)
    if not multiclass:
        plt.figure()
        shap.summary_plot(values, data, feature_names=names, show=False)
        plt.title("How each feature pushes predictions (SHAP)")
        plt.savefig(out_dir / "shap_beeswarm.png", dpi=100, bbox_inches="tight")
        plt.close()
        files.append("shap_beeswarm.png")

    order = np.argsort(importance)[::-1][:10]
    top = [
        {"feature": names[i], "importance": round(float(importance[i]), 4)}
        for i in order
    ]
    return {"top_features": top, "explain_files": files}


def make_diagnostics(task, y_test, pred, out_dir, classes=None) -> list:
    """Save test-set diagnostic charts and return their file names."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []

    if task == "regression":
        y_true = np.asarray(y_test, dtype=float)
        y_pred = np.asarray(pred, dtype=float)

        fig, ax = plt.subplots()
        ax.scatter(y_true, y_pred, alpha=0.5)
        lo = float(min(y_true.min(), y_pred.min()))
        hi = float(max(y_true.max(), y_pred.max()))
        ax.plot([lo, hi], [lo, hi], linestyle="--")
        ax.set_xlabel("Actual value")
        ax.set_ylabel("Predicted value")
        ax.set_title("Predicted vs actual (test set)")
        fig.savefig(out_dir / "predicted_vs_actual.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        files.append("predicted_vs_actual.png")

        fig, ax = plt.subplots()
        ax.hist(y_true - y_pred, bins=30)
        ax.set_xlabel("Residual (actual - predicted)")
        ax.set_ylabel("Count")
        ax.set_title("Residuals (test set)")
        fig.savefig(out_dir / "residuals.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        files.append("residuals.png")
    else:
        labels = list(range(len(classes))) if classes else None
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, labels=labels, display_labels=classes, ax=ax, colorbar=False
        )
        ax.set_title("Confusion matrix (test set)")
        fig.savefig(out_dir / "confusion_matrix.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        files.append("confusion_matrix.png")

    return files


def run_models(
    df: pd.DataFrame, target: str, task: str, save_dir=None, explain_dir=None
) -> dict:
    df = df.dropna(subset=[target])
    features, dropped = pick_features(df, target)
    if not features:
        raise ValueError("No usable feature columns were found.")

    X, y = df[features], df[target]

    class_balance = None
    classes = None
    if task == "classification":
        class_balance = {
            str(k): round(float(v), 3) for k, v in y.value_counts(normalize=True).items()
        }
        le = LabelEncoder()  # XGBoost needs labels 0..n-1
        y = pd.Series(le.fit_transform(y), index=y.index)
        classes = [str(c) for c in le.classes_]

    stratify = y if task == "classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    # cross-validation setup
    if task == "classification":
        n_splits = int(max(2, min(5, y_train.value_counts().min())))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scoring = "roc_auc" if y.nunique() == 2 else "f1_weighted"
        cv_metric = scoring
    else:
        n_splits = 5
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        scoring = "neg_root_mean_squared_error"
        cv_metric = "rmse"

    models = get_models(task)
    results = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring)
        if task == "regression":
            scores = -scores  # show RMSE as a positive number
        results[name] = {
            "cv_mean": round(float(scores.mean()), 4),
            "cv_std": round(float(scores.std()), 4),
        }

    # pick the best REAL model (skip the dummy, which is the first entry)
    real = {k: v for k, v in results.items() if not k.startswith("Dummy")}
    if task == "classification":
        best = max(real, key=lambda k: real[k]["cv_mean"])
    else:
        best = min(real, key=lambda k: real[k]["cv_mean"])

    # evaluate the best model ONCE on the untouched test set
    best_pipe = Pipeline([("prep", build_preprocessor(X)), ("model", models[best])])
    best_pipe.fit(X_train, y_train)
    pred = best_pipe.predict(X_test)
    proba = None
    if task == "classification" and y.nunique() == 2:
        proba = best_pipe.predict_proba(X_test)[:, 1]
    final_test = test_metrics(task, y_test, pred, proba)

    # explanations and diagnostic charts (a failure here must not break the run)
    top_features, explain_files, explain_errors = [], [], []
    if explain_dir is not None:
        try:
            ex = explain_model(best_pipe, X_train, X_test, explain_dir)
            top_features = ex["top_features"]
            explain_files += ex["explain_files"]
        except Exception as e:
            explain_errors.append(f"SHAP: {e}")
        try:
            explain_files += make_diagnostics(task, y_test, pred, explain_dir, classes)
        except Exception as e:
            explain_errors.append(f"diagnostics: {e}")
    explain_error = "; ".join(explain_errors) or None

    # save a copy refit on all the data
    model_file = None
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        final_pipe = Pipeline([("prep", build_preprocessor(X)), ("model", models[best])])
        final_pipe.fit(X, y)
        model_file = f"{best.lower().replace(' ', '_')}_{target}.joblib"
        joblib.dump(final_pipe, save_dir / model_file)

    return {
        "target": target,
        "task": task,
        "features": features,
        "dropped": dropped,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_metric": cv_metric,
        "cv_folds": n_splits,
        "results": results,
        "best_model": best,
        "test_metrics": final_test,
        "model_file": model_file,
        "class_balance": class_balance,
        "classes": classes,
        "xgboost_available": HAS_XGB,
        "top_features": top_features,
        "explain_files": explain_files,
        "explain_error": explain_error,
    }