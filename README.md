# Multi-Agent Data Analyst

Upload a CSV, ask a question in plain English, and a team of agents cleans the data,
explores it, trains and compares models, reviews its own work, and writes a report.

**Sample reports (no setup needed):**
[open the sample reports](https://mehetarshrushtiai-create.github.io/multiagent-data_analysis/)

## What it does

- Reads your question and decides whether it needs a predictive model or just a summary
  of the data.
- Cleans the data and explores it with charts and statistics.
- Trains four models (a dummy baseline, a linear model, Random Forest and XGBoost),
  compares them with cross-validation, and tests the best one once on unseen data.
- Explains the best model with SHAP and diagnostic charts.
- A critic agent checks for target leakage and other warning signs, and sends the work
  back to the modeler when it finds a suspected leak.
- Produces an HTML report (with embedded charts) and a Markdown report.
- Shows live progress in the browser while the agents work.

## Architecture

```mermaid
flowchart LR
    A[CSV + question] --> B[Profiler]
    B --> C[Planner]
    C --> D[Cleaner]
    D --> E[EDA]
    E -->|predictive| F[Modeler]
    E -->|descriptive or exploratory| H[Reporter]
    F --> G[Critic]
    G -->|leakage suspected, max 2 retries| F
    G -->|pass| H
    H --> I[HTML and Markdown report]
```

| Agent | Job | Uses an LLM? |
|---|---|---|
| Profiler | Row, column, type and missing-value summary | No |
| Planner | Classifies the question and picks the target column | Yes |
| Cleaner | Writes and runs pandas cleaning code (retries on errors) | Yes |
| EDA | Writes and runs chart and statistics code (retries on errors) | Yes |
| Modeler | Trains and compares models, SHAP, MLflow logging | Only to pick the target |
| Critic | Leakage, overfitting and baseline checks | Only to phrase findings |
| Reporter | Builds the report from computed results | One summary paragraph |

## Design choices

- **The LLM writes code only for cleaning and charts.** Modeling is ordinary, tested Python,
  so the numbers do not depend on what a model generates.
- **Honest evaluation.** Models are compared with cross-validation on the training data only.
  The test set is used once, for the winner. A dummy baseline shows how much the models learned.
- **The critic's checks are plain code.** Each feature is scored on its own, and one that
  predicts the target almost perfectly is flagged. The LLM only turns the findings into
  readable text.
- **Reports stay grounded.** Tables and figures come from the pipeline's computed results.
  The LLM writes one summary paragraph from a JSON of those facts.

## Evaluation

Run on 7 datasets (6 real, 1 synthetic) and compared with a single Random Forest baseline
(300 trees, same preprocessing helper, no LLM). Both are scored on the same 80/20 split
(seed 42).

| Dataset | Metric | Pipeline | Baseline | Verdict |
|---|---|---|---|---|
| titanic | ROC-AUC | 0.8094 | 0.8287 | worse |
| breast_cancer | ROC-AUC | 0.996 | 0.9944 | tie |
| wine | weighted F1 | 1.0 | 1.0 | tie |
| diabetes | RMSE (lower is better) | 53.85 | 54.92 | tie |
| credit_g | ROC-AUC | 0.7594 | 0.7827 | worse |
| california | RMSE (lower is better) | 0.5138 | 0.5852 | better |
| housing_demo (synthetic) | RMSE (lower is better) | 17,210 | 22,330 | better |

- The planner identified the target column correctly on 7 of 7 datasets.
- Against the baseline: better 2 (one of them synthetic), tie 3, worse 2.
- Median runtime: about 23 seconds per dataset.
- No critic retries were triggered on these datasets.

**How to read this.** A "tie" means within 0.01 (classification) or 2% of RMSE (regression).
Wine and breast_cancer are close to a perfect score for both models, so they say little about
which approach is better. The two "worse" results are about 0.02 ROC-AUC lower on test sets
of 179 and 200 rows, which is within the noise of a single split. `housing_demo` is synthetic
(generated from a linear formula), so it is shown for completeness and not as evidence.
The pipeline's value is the automation and its safeguards, not beating a strong baseline.

Reproduce with `python evaluation/run_eval.py` from the `Backend` folder. Results are written
to `Backend/evaluation/results.md`.

## Quick start

Requires Python 3.10+, Node.js, and a free Gemini API key from Google AI Studio.

```bash
git clone https://github.com/mehetarshrushtiai-create/multiagent-data_analysis.git
cd multiagent-data_analysis/Backend
python -m venv venv
venv\Scripts\activate            # Windows (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env           # then put your key in .env (Mac/Linux: cp)
python make_demo_data.py         # creates a small synthetic dataset to try
python -m uvicorn api:app --reload --port 8000
```

In a second terminal:
```bash
cd multiagent-data_analysis/Frontend
npm install
npm run dev
```

Open http://localhost:5173, upload a CSV (or a ZIP containing one), ask a question, and
click Analyze.

**Command line** (from `Backend`):
```bash
python graph.py data/housing_demo.csv "What factors drive house prices?"
```

**Experiment tracking** (from `Backend`):
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5050
```

## Tests

From the `Backend` folder:
```bash
pytest -q
```
Covers the code executor, the critic's leakage check, model training, the report builder
and input validation. The agents that call the LLM are not unit-tested.

## Project structure

```
Backend/
  api.py                FastAPI: upload, background jobs, progress, report downloads
  graph.py              the LangGraph pipeline and all agents
  tools/                code executor, ML utilities, critic checks, reports, validation
  evaluation/           benchmark script and results
  tests/                pytest tests
  cleanup.py            removes old run files from data/
Frontend/               React (Vite) app
docs/                   sample reports page (GitHub Pages)
```

## Limitations

- The code written by the LLM runs in a separate process on your machine with a time limit,
  a memory limit, a scrubbed environment (your API key is not passed to it) and a static
  safety check that blocks file, network and shell access. This reduces risk but is **not a
  security sandbox**: on Windows there is no network or filesystem isolation. Run it only on
  a machine you trust, and use a container with no network access before exposing it to others.
- A few sample rows and summary statistics from your file are sent to the Gemini API so it can
  write the analysis code. The full file stays on your machine.
- The leakage check only catches a single column that gives the answer away. It cannot catch
  leakage through combinations of columns or through time ordering, and it can flag a
  legitimately strong predictor.
- Results come from one train/test split, and the test sets are small, so small differences
  are noise.
- The planner is an LLM and can misread a question. If its answer cannot be parsed, the full
  pipeline runs.
- Jobs are kept in memory and one analysis runs at a time. This is a local tool, not a
  multi-user service.
- The free Gemini tier has rate limits.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named ...` | Activate the venv first (`venv\Scripts\activate`) |
| Startup error about a missing API key | Create `.env` from `.env.example` and add your key |
| 404 or "model not found" from Gemini | The model name was retired. Update it in `graph.py` |
| 429 or quota message | Wait a minute and retry |
| MLflow port error on Windows | Use another port, for example `--port 5050` |
| "Failed to fetch" in the browser | The backend is not running, or the page is on an unlisted port (see `allow_origins` in `api.py`) |

## Tech stack

Python, LangGraph, Gemini, pandas, scikit-learn, XGBoost, SHAP, MLflow, FastAPI,
React (Vite).

Built by Shrushti Mehetar.
