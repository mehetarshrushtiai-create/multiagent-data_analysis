import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from tools.ml_utils import build_preprocessor

LEAK_SCORE = 0.97          # a single feature this predictive is suspicious
MAX_FEATURES_CHECKED = 40
GAP_WARN = 0.05            # CV score minus test score (classification)
GAP_WARN_REL = 0.25        # relative RMSE increase on test (regression)
MIN_MARGIN = 0.05          # best model must beat the dummy by this much (classification)
IMBALANCE_WARN = 0.10      # minority class below 10%
SMALL_DATA = 300
SMALL_TEST = 100


def single_feature_scores(df, target, features, task):
    """Score each feature ALONE with a shallow tree. A near-perfect score means leakage."""
    d = df.dropna(subset=[target])
    y = d[target]

    if task == "classification":
        y = pd.Series(LabelEncoder().fit_transform(y), index=y.index)
        scoring = "roc_auc" if y.nunique() == 2 else "balanced_accuracy"
        n_splits = int(max(2, min(3, y.value_counts().min())))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        def make_tree():
            return DecisionTreeClassifier(max_depth=4, random_state=42)
    else:
        scoring = "r2"
        cv = KFold(n_splits=3, shuffle=True, random_state=42)

        def make_tree():
            return DecisionTreeRegressor(max_depth=4, random_state=42)

    scores = {}
    for col in features[:MAX_FEATURES_CHECKED]:
        X1 = d[[col]]
        pipe = Pipeline([("prep", build_preprocessor(X1)), ("model", make_tree())])
        try:
            scores[col] = float(cross_val_score(pipe, X1, y, cv=cv, scoring=scoring).mean())
        except Exception:
            continue
    return scores


def review_run(df, info, task):
    """Run all checks and return a list of findings (dicts)."""
    findings = []
    results = info["results"]
    best = info["best_model"]
    cv_best = results[best]["cv_mean"]
    cv_metric = info["cv_metric"]
    test = info["test_metrics"]
    target = info["target"]

    # 1. Target leakage
    scores = single_feature_scores(df, target, info["features"], task)
    leaks = {f: s for f, s in scores.items() if s >= LEAK_SCORE}
    if leaks:
        listing = ", ".join(f"'{f}' ({s:.3f})" for f, s in leaks.items())
        findings.append({
            "severity": "error",
            "check": "leakage",
            "features": list(leaks),
            "detail": (
                f"Suspected target leakage: {listing} predict the target almost perfectly "
                f"on their own (score >= {LEAK_SCORE}). A real predictor is rarely this good."
            ),
        })
    elif scores:
        top = max(scores, key=scores.get)
        findings.append({
            "severity": "info",
            "check": "strongest_feature",
            "features": [top],
            "detail": (
                f"No leakage detected. The strongest single feature is '{top}', "
                f"which alone scores {scores[top]:.3f}."
            ),
        })

    # 2. Cross-validation vs test gap
    if cv_metric in test:
        if task == "classification":
            gap = cv_best - test[cv_metric]
            if gap > GAP_WARN:
                findings.append({
                    "severity": "warning",
                    "check": "cv_test_gap",
                    "features": [],
                    "detail": (
                        f"Cross-validation {cv_metric} was {cv_best:.3f} but the held-out test "
                        f"{cv_metric} was {test[cv_metric]:.3f} (gap {gap:.3f}). This can mean mild "
                        f"overfitting, or just a noisy small test set ({info['n_test']} rows)."
                    ),
                })
        elif cv_best > 0:
            rel = (test[cv_metric] - cv_best) / cv_best
            if rel > GAP_WARN_REL:
                findings.append({
                    "severity": "warning",
                    "check": "cv_test_gap",
                    "features": [],
                    "detail": (
                        f"Test RMSE ({test[cv_metric]:.3f}) is {rel * 100:.0f}% higher than "
                        f"cross-validation RMSE ({cv_best:.3f}), which may mean overfitting."
                    ),
                })

    # 3. Does the best model clearly beat the dummy baseline?
    dummy = next((k for k in results if k.startswith("Dummy")), None)
    if dummy:
        d = results[dummy]["cv_mean"]
        if task == "classification" and cv_best - d < MIN_MARGIN:
            findings.append({
                "severity": "warning",
                "check": "weak_model",
                "features": [],
                "detail": (
                    f"The best model ({cv_best:.3f}) barely beats the dummy baseline ({d:.3f}). "
                    "The features may not contain much signal for this target."
                ),
            })
        elif task == "regression" and d > 0 and cv_best > 0.9 * d:
            findings.append({
                "severity": "warning",
                "check": "weak_model",
                "features": [],
                "detail": (
                    f"The best model's RMSE ({cv_best:.3f}) is not much lower than the dummy's ({d:.3f})."
                ),
            })

    # 4. Class imbalance
    balance = info.get("class_balance")
    if balance and min(balance.values()) < IMBALANCE_WARN:
        findings.append({
            "severity": "warning",
            "check": "class_imbalance",
            "features": [],
            "detail": (
                f"The smallest class is only {min(balance.values()) * 100:.1f}% of the data, "
                "so accuracy can look good even for a poor model. Look at ROC-AUC and F1 as well."
            ),
        })

    # 5. Small dataset / small test set
    if len(df) < SMALL_DATA:
        findings.append({
            "severity": "warning",
            "check": "small_data",
            "features": [],
            "detail": f"Only {len(df)} rows. Results will vary a lot with a different split.",
        })
    if info["n_test"] < SMALL_TEST:
        findings.append({
            "severity": "warning",
            "check": "small_test",
            "features": [],
            "detail": f"The test set has only {info['n_test']} rows, so test metrics are noisy.",
        })

    # 6. Suspiciously perfect score (even if no single leaky feature was found)
    too_good = (
        (task == "classification" and test.get("roc_auc", 0) > 0.99)
        or (task == "regression" and test.get("r2", 0) > 0.99)
    )
    if too_good and not leaks:
        findings.append({
            "severity": "warning",
            "check": "suspicious_score",
            "features": [],
            "detail": (
                "The test score is almost perfect. Double-check that no feature gives away "
                "the answer through a combination of columns or through time ordering."
            ),
        })

    return findings