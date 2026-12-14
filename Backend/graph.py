import json
import re
import sys
import pandas as pd
from pathlib import Path
from typing import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI

from tools.code_executor import run_python_code
from tools.critic_checks import review_run
from tools.ml_utils import run_models
from tools.report_builder import build_reports
from tools.tracking import log_run

load_dotenv()

BASE_DIR = Path(__file__).parent
CHARTS_DIR = BASE_DIR / "data" / "charts"
MODELS_DIR = BASE_DIR / "data" / "models"
REPORTS_DIR = BASE_DIR / "data" / "reports"
MAX_CRITIC_RETRIES = 2

ANALYSIS_TYPES = ("predictive", "descriptive", "exploratory")
DEFAULT_STEPS = [
    "Clean the data",
    "Explore it with charts and statistics",
    "Train and compare models",
    "Review the results and write the report",
]


class State(TypedDict):
    csv_path: str
    question: str
    data_summary: str
    plan: str
    analysis_type: str
    needs_modeling: bool
    task_hint: str
    target_hint: str
    plan_reason: str
    cleaned_path: str
    cleaning_code: str
    cleaning_log: str
    eda_code: str
    eda_stats: str
    eda_insights: str
    chart_files: list[str]
    target_column: str
    task_type: str
    target_reason: str
    model_results: dict
    excluded_features: list[str]
    critic_findings: list[dict]
    critic_report: str
    critic_verdict: str
    critic_retries: int
    report_summary: str
    report_md: str
    report_html: str


def get_text(content):
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") for block in content if isinstance(block, dict)
    )


def extract_code(text: str) -> str:
    """Pull the code out of a ```python ... ``` block."""
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


# NODE 1: Profiler
def profiler(state: State):
    df = pd.read_csv(state["csv_path"])
    summary = (
        f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n\n"
        f"Column types:\n{df.dtypes.to_string()}\n\n"
        f"Missing values:\n{df.isnull().sum().to_string()}\n\n"
        f"Sample rows:\n{df.head(3).to_string()}"
    )
    return {"data_summary": summary}


# NODE 2: Planner (decides the route through the graph)
def planner(state: State):
    cols = list(pd.read_csv(state["csv_path"], nrows=0).columns)
    lookup = {c.lower(): c for c in cols}

    prompt = f"""You are a data science planner.
User question: {state['question']}

Dataset columns: {cols}

Dataset summary:
{state['data_summary']}

Decide how to answer the question. Reply with ONLY a JSON object in this form:
{{
  "analysis_type": "predictive",
  "task": "classification",
  "target_hint": "<exact column name or null>",
  "reason": "<one short sentence>",
  "steps": ["<step 1>", "<step 2>", "<step 3>"]
}}

Rules:
- analysis_type is one of "predictive", "descriptive", "exploratory".
- "predictive": the question asks to predict something, to estimate who or what is most
  likely to have an outcome, or to find what drives, affects or influences ONE outcome
  column. A model will be trained.
- "descriptive": the question asks for counts, totals, averages, percentages, rankings or
  comparisons that can be answered by summarizing the data. No model is trained.
- "exploratory": the question asks about patterns, trends or relationships without a single
  outcome to predict. No model is trained.
- task is "classification" or "regression" for predictive questions, otherwise null.
- target_hint must be an exact column name from the list above for predictive questions,
  otherwise null.
- steps: 3 to 6 short steps, in order."""

    plan = {}
    parsed = False
    try:
        text = get_text(llm.invoke(prompt).content)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        plan = json.loads(match.group(0))
        parsed = isinstance(plan, dict)
    except Exception:
        plan = {}
    if not parsed:
        plan = {}

    analysis_type = plan.get("analysis_type")
    if analysis_type not in ANALYSIS_TYPES:
        analysis_type = "predictive"  # safe default: run the full pipeline

    task_hint = plan.get("task") if plan.get("task") in ("classification", "regression") else ""

    hint = plan.get("target_hint")
    target_hint = lookup.get(str(hint).lower(), "") if hint else ""

    reason = str(plan.get("reason") or "").strip() or "No reason given."
    if not parsed:
        reason = "The planner's answer could not be read, so the full pipeline was used."

    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        steps = DEFAULT_STEPS
    steps = [str(s) for s in steps][:6]

    plan_md = (
        f"**Approach:** {analysis_type} - {reason}\n\n"
        + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    )

    return {
        "plan": plan_md,
        "analysis_type": analysis_type,
        "needs_modeling": analysis_type == "predictive",
        "task_hint": task_hint,
        "target_hint": target_hint,
        "plan_reason": reason,
    }


# NODE 3: Cleaner
def cleaner(state: State):
    src = Path(state["csv_path"])
    out_path = (src.parent / f"cleaned_{src.stem}.csv").resolve()
    out_posix = out_path.as_posix()

    modeling = state.get("needs_modeling", True)
    hint = state.get("target_hint", "")

    if modeling:
        target_line = (
            f'- NEVER drop or modify the target column "{hint}"'
            if hint
            else "- do NOT drop the column the user is most likely trying to predict"
        )
        rules = f"""- handle missing values sensibly (impute, or drop columns with too much missing data)
- remove duplicate rows
- fix wrong data types
{target_line}
- do NOT one-hot encode (a later agent will do that)
- print a short bullet list of every change you made, with counts"""
    else:
        rules = """- do NOT fill, impute or drop any values, rows or columns: the analysis must report the real data
- fix wrong data types and strip stray whitespace in text columns
- print the number of missing values per column and the number of exact duplicate rows (do not remove them)
- print a short bullet list of every change you made, with counts"""

    base_prompt = f"""You are a data cleaning agent.
A pandas DataFrame named `df` is already loaded, and pandas (pd) and numpy (np) are already imported.
Do not read the CSV again.

User question: {state['question']}

Dataset summary:
{state['data_summary']}

Write Python code that cleans `df` using these rules:
{rules}
- finally save the result with: df.to_csv(r"{out_posix}", index=False)

Only touch `df`. No network access, no deleting files, no other file writes.
Return ONLY the code inside one ```python block."""

    feedback = ""
    code = ""
    result = {"success": False, "stdout": "", "stderr": ""}

    for attempt in range(3):
        out_path.unlink(missing_ok=True)
        response = llm.invoke(base_prompt + feedback)
        code = extract_code(get_text(response.content))
        result = run_python_code(code, state["csv_path"])

        if result["success"] and out_path.exists():
            return {
                "cleaned_path": str(out_path),
                "cleaning_code": code,
                "cleaning_log": result["stdout"],
            }

        error = result["stderr"] or "The cleaned file was not saved."
        feedback = (
            f"\n\nYour previous code:\n```python\n{code}\n```\n"
            f"failed with this error:\n{error[-1500:]}\n"
            "Fix the problem and return the full corrected code."
        )

    return {
        "cleaned_path": state["csv_path"],
        "cleaning_code": code,
        "cleaning_log": "Cleaning failed after 3 attempts. Using the original data.\n"
        + result["stderr"][-1000:],
    }


# NODE 4: EDA agent
def eda(state: State):
    cleaned = Path(state["cleaned_path"])
    chart_dir = (CHARTS_DIR / cleaned.stem).resolve()
    chart_posix = chart_dir.as_posix()

    df = pd.read_csv(cleaned)
    info = (
        f"Column types:\n{df.dtypes.to_string()}\n\n"
        f"Numeric summary:\n{df.describe().to_string()}\n\n"
        f"Sample rows:\n{df.head(3).to_string()}"
    )

    extra = ""
    if state.get("analysis_type") == "descriptive":
        extra = (
            "\nThe question is descriptive. Print the exact figures that answer it "
            "(counts, sums, averages, percentages) with clear labels, and print how many "
            "non-missing values each figure is based on.\n"
        )

    base_prompt = f"""You are an exploratory data analysis agent.
A pandas DataFrame named `df` (already cleaned) is loaded. pandas (pd), numpy (np)
and matplotlib.pyplot (plt) are already imported. Do not read the CSV again.

User question: {state['question']}
{extra}
Dataset info:
{info}

Write Python code that:
1. Creates 4 to 6 charts that best help answer the user's question
   (distributions, comparisons across groups, relationship with the likely target column).
2. Saves each chart with plt.savefig(r"{chart_posix}/<short_name>.png", dpi=100, bbox_inches="tight")
   and then plt.close(). Give every chart a title and labelled axes. Never call plt.show().
3. Prints key statistics with real numbers (counts, percentages, group comparisons,
   correlations with the likely target). Print only values computed from df.

Use only pandas, numpy and matplotlib. No network access, no deleting files,
no file writes except the chart PNGs.
Return ONLY the code inside one ```python block."""

    feedback = ""
    code = ""
    result = {"success": False, "stdout": "", "stderr": ""}
    pngs = []

    for attempt in range(3):
        chart_dir.mkdir(parents=True, exist_ok=True)
        for old in chart_dir.glob("*.png"):
            old.unlink()

        response = llm.invoke(base_prompt + feedback)
        code = extract_code(get_text(response.content))
        result = run_python_code(code, str(cleaned))
        pngs = sorted(chart_dir.glob("*.png"))

        if result["success"] and pngs:
            break

        error = result["stderr"] or "No chart images were saved."
        feedback = (
            f"\n\nYour previous code:\n```python\n{code}\n```\n"
            f"failed with this error:\n{error[-1500:]}\n"
            "Fix the problem and return the full corrected code."
        )
    else:
        return {
            "eda_code": code,
            "eda_stats": "EDA failed after 3 attempts.\n" + result["stderr"][-1000:],
            "eda_insights": "The EDA agent could not produce charts for this dataset.",
            "chart_files": [],
        }

    summary_prompt = f"""You are a data analyst. User question: {state['question']}

These statistics were computed from the data:
{result['stdout']}

Write 4 to 6 short bullet-point insights that answer the question.
Use only numbers that appear above. Do not invent any figures."""
    insights = get_text(llm.invoke(summary_prompt).content)

    return {
        "eda_code": code,
        "eda_stats": result["stdout"],
        "eda_insights": insights,
        "chart_files": [f"{cleaned.stem}/{p.name}" for p in pngs],
    }


def route_after_eda(state: State):
    return "modeler" if state.get("needs_modeling", True) else "reporter"


# Helpers for the modeler: decide WHAT to predict
def fix_task(df: pd.DataFrame, target: str, task) -> str:
    """Sanity-check the task type against the real data."""
    if not pd.api.types.is_numeric_dtype(df[target]):
        return "classification"
    if df[target].nunique() > 15:
        return "regression"
    return task if task in ("classification", "regression") else "classification"


def choose_target(df: pd.DataFrame, question: str, hint: str = "", task_hint: str = ""):
    lookup = {c.lower(): c for c in df.columns}
    if hint and hint.lower() in lookup:
        target = lookup[hint.lower()]
        return target, fix_task(df, target, task_hint), "Target chosen by the planner from the question."

    cols_info = "\n".join(
        f"- {c}: {df[c].dtype}, {df[c].nunique()} unique values, "
        f"e.g. {df[c].dropna().unique()[:3].tolist()}"
        for c in df.columns
    )
    prompt = f"""You are a data science assistant.
User question: {question}

Columns:
{cols_info}

Decide which single column should be the prediction target to answer the question,
and whether it is a "classification" or "regression" task.
Return ONLY a JSON object like:
{{"target": "<column name>", "task": "classification", "reason": "<one short sentence>"}}"""

    target, task, reason = None, None, ""
    try:
        text = get_text(llm.invoke(prompt).content)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        data = json.loads(match.group(0))
        target = data.get("target")
        task = data.get("task")
        reason = data.get("reason", "")
    except Exception:
        pass

    if target not in df.columns:
        target = df.columns[-1]
        reason = "Could not tell the target from the question, so the last column was used."

    return target, fix_task(df, target, task), reason


# NODE 5: Modeler (multiple models, cross-validation, SHAP, diagnostics, MLflow)
def modeler(state: State):
    df = pd.read_csv(state["cleaned_path"])
    excluded = list(state.get("excluded_features", []))

    # reuse the target chosen on the first attempt, so retries don't change it
    if state.get("target_column"):
        target = state["target_column"]
        task = state["task_type"]
        reason = state["target_reason"]
    else:
        target, task, reason = choose_target(
            df, state["question"], state.get("target_hint", ""), state.get("task_hint", "")
        )

    # drop features the critic flagged as suspected leakage
    df = df.drop(columns=[c for c in excluded if c != target], errors="ignore")
    stem = Path(state["cleaned_path"]).stem

    try:
        info = run_models(
            df, target, task,
            save_dir=MODELS_DIR,
            explain_dir=CHARTS_DIR / stem,
        )
        info["explain_files"] = [f"{stem}/{f}" for f in info["explain_files"]]
        info["attempt"] = state.get("critic_retries", 0) + 1
        info["excluded"] = excluded

        # log the run to MLflow (a failure here must not break the run)
        try:
            artifacts = [CHARTS_DIR / f for f in info["explain_files"]]
            if info["model_file"]:
                artifacts.append(MODELS_DIR / info["model_file"])
            log_run(info, state["question"], Path(state["csv_path"]).name, artifacts)
            info["tracked"] = True
        except Exception as e:
            info["tracked"] = False
            info["tracking_error"] = str(e)
    except Exception as e:
        info = {"error": f"Modeling failed: {e}"}

    return {
        "target_column": target,
        "task_type": task,
        "target_reason": reason,
        "model_results": info,
    }


# Helper for the critic: turn the findings into a short readable review
def write_review_text(findings, info, removed_now, removed_before):
    best = info["best_model"]
    prompt = f"""You are a strict but fair reviewer of a machine learning run.

Best model: {best}
Cross-validation {info['cv_metric']}: {info['results'][best]['cv_mean']}
Held-out test metrics: {info['test_metrics']}
Features removed as suspected leakage in earlier attempts: {removed_before or 'none'}
Features flagged just now (will be removed and the model re-run): {removed_now or 'none'}

Findings from automated checks:
{json.dumps(findings, indent=2)}

Write a short review as 3 to 6 bullet points: what looks fine, what is concerning, and
what the user should double-check. Use only the facts above and invent no numbers.
Removing a feature as suspected leakage is a precaution, not something that "looks fine".
If any feature was removed or flagged as suspected leakage, say plainly that the user
should confirm it is really leakage and not a legitimately strong predictor."""
    try:
        return get_text(llm.invoke(prompt).content)
    except Exception:
        return "\n".join(f"- [{f['severity']}] {f['detail']}" for f in findings)


# NODE 6: Critic
def critic(state: State):
    info = state["model_results"]
    retries = state.get("critic_retries", 0)
    excluded = list(state.get("excluded_features", []))

    if info.get("error"):
        return {
            "critic_findings": [],
            "critic_report": "The critic could not review this run because modeling failed.",
            "critic_verdict": "pass",
            "critic_retries": retries,
            "excluded_features": excluded,
        }

    df = pd.read_csv(state["cleaned_path"])
    findings = review_run(df, info, state["task_type"])

    leaks = [
        feat
        for fnd in findings if fnd["check"] == "leakage"
        for feat in fnd["features"]
    ]
    remaining = [f for f in info["features"] if f not in leaks]
    retry = bool(leaks) and retries < MAX_CRITIC_RETRIES and len(remaining) >= 1

    report = write_review_text(findings, info, leaks if retry else [], excluded)

    if retry:
        return {
            "critic_findings": findings,
            "critic_report": report,
            "critic_verdict": "retry",
            "critic_retries": retries + 1,
            "excluded_features": excluded + leaks,
        }
    return {
        "critic_findings": findings,
        "critic_report": report,
        "critic_verdict": "pass",
        "critic_retries": retries,
        "excluded_features": excluded,
    }


def route_after_critic(state: State):
    return "modeler" if state.get("critic_verdict") == "retry" else "reporter"


# Helper for the reporter: a short summary written ONLY from real results
def write_summary(state: State) -> str:
    # descriptive / exploratory questions: answer from the printed statistics
    if not state.get("needs_modeling", True):
        prompt = f"""You are writing the executive summary of a data analysis report.
User question: {state['question']}

Notes from the data cleaning step:
{state.get('cleaning_log', '')[:1500]}

Statistics computed from the data:
{state.get('eda_stats', '')[:4000]}

Write 3 to 5 plain sentences in one paragraph that answer the question. Use ONLY the
numbers above and invent no figures. If the statistics do not contain the answer, say so
plainly. Do not claim that anything causes anything."""
        try:
            return get_text(llm.invoke(prompt).content).strip()
        except Exception:
            return state.get("eda_insights", "")

    mr = state.get("model_results") or {}
    if mr.get("error"):
        return f"The analysis could not train models. {mr['error']}"

    best = mr["best_model"]
    dummy_cv = next(
        (v["cv_mean"] for k, v in mr["results"].items() if k.startswith("Dummy")), None
    )
    facts = {
        "question": state["question"],
        "target": state["target_column"],
        "task": state["task_type"],
        "best_model": best,
        "cv_metric": mr["cv_metric"],
        "best_model_cv_score": mr["results"][best]["cv_mean"],
        "dummy_baseline_cv_score": dummy_cv,
        "held_out_test_metrics": mr["test_metrics"],
        "test_rows": mr["n_test"],
        "top_features": mr.get("top_features", [])[:3],
        "critic_warnings_and_errors": [
            f["detail"] for f in state.get("critic_findings", [])
            if f["severity"] != "info"
        ],
        "removed_as_suspected_leakage": state.get("excluded_features", []),
    }
    prompt = f"""You are writing the executive summary of a data analysis report.

Facts (JSON):
{json.dumps(facts, indent=2)}

Write 4 to 6 plain sentences in one paragraph. Answer the user's question, name the best
model and its main scores, name the strongest features, and mention the main caveats from
the critic. Use only the facts above and invent no numbers. Do not claim that any feature
causes the outcome."""
    try:
        return get_text(llm.invoke(prompt).content).strip()
    except Exception:
        return (
            f"The best model was {best}, with a cross-validation {mr['cv_metric']} of "
            f"{mr['results'][best]['cv_mean']} and held-out test results of "
            f"{mr['test_metrics']}."
        )


# NODE 7: Reporter
def reporter(state: State):
    stem = Path(state["cleaned_path"]).stem
    summary = write_summary(state)

    md, html_doc = build_reports(state, summary, CHARTS_DIR)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"{stem}.md").write_text(md, encoding="utf-8")
    (REPORTS_DIR / f"{stem}.html").write_text(html_doc, encoding="utf-8")

    return {
        "report_summary": summary,
        "report_md": f"{stem}.md",
        "report_html": f"{stem}.html",
    }


# BUILD THE GRAPH
builder = StateGraph(State)
builder.add_node("profiler", profiler)
builder.add_node("planner", planner)
builder.add_node("cleaner", cleaner)
builder.add_node("eda", eda)
builder.add_node("modeler", modeler)
builder.add_node("critic", critic)
builder.add_node("reporter", reporter)

builder.set_entry_point("profiler")
builder.add_edge("profiler", "planner")
builder.add_edge("planner", "cleaner")
builder.add_edge("cleaner", "eda")
builder.add_conditional_edges(
    "eda", route_after_eda, {"modeler": "modeler", "reporter": "reporter"}
)
builder.add_edge("modeler", "critic")
builder.add_conditional_edges(
    "critic", route_after_critic, {"modeler": "modeler", "reporter": "reporter"}
)
builder.add_edge("reporter", END)

graph = builder.compile()


# Quick test from the terminal:
#   python graph.py
#   python graph.py data/titanic.csv "How many passengers survived, and what was the average fare by class?"
#   python graph.py data/housing_demo.csv "What factors drive house prices?"
if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else "data/titanic.csv"
    question = (
        sys.argv[2] if len(sys.argv) > 2 else "Which passengers were most likely to survive?"
    )
    result = graph.invoke({"csv_path": csv, "question": question})

    print("=== PLANNER ===")
    print("type:", result["analysis_type"], "| modeling:", result["needs_modeling"])
    print(result["plan"])

    mr = result.get("model_results") or {}
    if result["needs_modeling"] and mr and not mr.get("error"):
        print("\n=== TARGET ===")
        print(result["target_column"], "|", result["task_type"], "|", result["target_reason"])

        print("\n=== MODEL RESULTS ===")
        print(json.dumps({k: mr.get(k) for k in
              ["best_model", "cv_metric", "results", "test_metrics", "features", "attempt"]},
              indent=2))

        print("\n=== TOP FEATURES (SHAP) ===")
        for f in mr.get("top_features", []):
            print(f["feature"], f["importance"])

        print("\n=== CHARTS FROM THE MODELER ===")
        print(mr.get("explain_files"), "| problems:", mr.get("explain_error"))

        print("\n=== CRITIC ===")
        print("attempts:", result.get("critic_retries", 0) + 1,
              "| removed as suspected leakage:", result.get("excluded_features", []))
        for f in result.get("critic_findings", []):
            print(f"[{f['severity']}] {f['check']}: {f['detail']}")
    elif mr.get("error"):
        print("\nMODELING ERROR:", mr["error"])

    print("\n=== EXECUTIVE SUMMARY ===")
    print(result["report_summary"])

    print("\n=== REPORT FILES ===")
    print(REPORTS_DIR / result["report_html"])
    print(REPORTS_DIR / result["report_md"])