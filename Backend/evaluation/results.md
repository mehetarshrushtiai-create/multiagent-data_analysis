# Evaluation results

Datasets run: 7 of 7. Completed with a baseline comparison: 7.
Target column identified correctly: 7 of 7.
Against the baseline: better 2, tie 3, worse 2.
Median pipeline runtime: 23 seconds.

| Dataset | Task | Rows | Target found | Metric | Pipeline | Baseline | Verdict | Best model | Time (s) | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| titanic | classification | 891 | yes | ROC-AUC | 0.8094 | 0.8287 | worse | XGBoost | 28.3 |  |
| breast_cancer | classification | 569 | yes | ROC-AUC | 0.996 | 0.9944 | tie | Logistic Regression | 21 |  |
| wine | classification | 178 | yes | weighted F1 | 1 | 1 | tie | Random Forest | 23.7 |  |
| diabetes | regression | 442 | yes | RMSE | 53.85 | 54.92 | tie | Linear Regression | 18.3 | R2 0.4526 |
| credit_g | classification | 1000 | yes | ROC-AUC | 0.7594 | 0.7827 | worse | Logistic Regression | 22.8 |  |
| california | regression | 5000 | yes | RMSE | 0.5138 | 0.5852 | better | XGBoost | 26.1 | R2 0.8045 |
| housing_demo | regression | 600 | yes | RMSE | 1.721e+04 | 2.233e+04 | better | Linear Regression | 23.3 | synthetic data; R2 0.9407 |

## How to read this
- **Pipeline** is the full agent graph (planner, cleaner, EDA, 4 models with cross-validation, critic). **Baseline** is one Random Forest (300 trees) with the same preprocessing helper on the raw CSV, with no LLM involved.
- Both are scored on a held-out 20% test split (seed 42). ROC-AUC and weighted F1: higher is better. RMSE: lower is better.
- **Verdict** counts as a tie when the difference is within 0.01 (classification) or 2% of RMSE (regression), which is within normal noise for these dataset sizes.

## Caveats
- One train/test split per dataset, so differences between pipeline and baseline are noisy.
- Several datasets are small and easy, so scores are naturally high.
- The cleaning step is written by an LLM, so the pipeline may differ slightly between runs of the same dataset.
- The pipeline's accuracy is not expected to beat a strong baseline by much. Its value is the automation and the safeguards (leakage check, cross-validation, honest reporting).
