import base64
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, unquote

import markdown

CSS = """
body { font-family: 'Segoe UI', Arial, sans-serif; max-width: 900px; margin: 32px auto;
       padding: 0 16px; line-height: 1.55; color: #1f2937; }
h1 { border-bottom: 2px solid #e5e7eb; padding-bottom: 8px; }
h2 { margin-top: 34px; border-bottom: 1px solid #e5e7eb; padding-bottom: 4px; }
table { border-collapse: collapse; margin: 12px 0; }
th, td { border: 1px solid #d1d5db; padding: 6px 10px; text-align: left; }
th { background: #f3f4f6; }
pre { background: #f3f4f6; padding: 12px; overflow-x: auto; font-size: 13px; }
code { font-family: Consolas, monospace; }
img { max-width: 100%; border: 1px solid #e5e7eb; margin: 8px 0; }
@media print { body { margin: 0; max-width: none; } }
"""


def _cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers, rows) -> str:
    head = "| " + " | ".join(_cell(h) for h in headers) + " |"
    sep = "|" + "|".join(["---"] * len(headers)) + "|"
    body = ["| " + " | ".join(_cell(c) for c in r) + " |" for r in rows]
    return "\n".join([head, sep] + body)


def _images(files) -> str:
    out = []
    for f in files:
        label = Path(f).stem.replace("_", " ")
        out.append(f"![{label}](IMG:{quote(f)})")
    return "\n\n".join(out)


def _regression_note(mr: dict, target: str) -> str:
    best = mr["results"][mr["best_model"]]["cv_mean"]
    dummy = next(
        (v["cv_mean"] for k, v in mr["results"].items() if k.startswith("Dummy")), None
    )
    note = f"RMSE is measured in the same units as **{target}**. "
    if dummy and dummy > 0:
        drop = (1 - best / dummy) * 100
        note += (
            f"The best model's cross-validated RMSE is {best}, compared with {dummy} "
            f"for always predicting the average ({drop:.0f}% lower)."
        )
    return note


def build_markdown(state: dict, summary: str) -> str:
    mr = state.get("model_results") or {}
    needs_modeling = state.get("needs_modeling", True)
    has_model = bool(mr) and not mr.get("error")
    dataset = re.sub(r"^[0-9a-f]{8}_", "", Path(state["csv_path"]).name)

    count = [0]

    def heading(title: str) -> str:
        count[0] += 1
        return f"## {count[0]}. {title}"

    p = []
    p.append("# Data analysis report")
    p.append(
        f"*Generated {datetime.now():%Y-%m-%d %H:%M}*  \n"
        f"**Dataset:** {dataset}  \n"
        f"**Question:** {state['question']}"
    )

    p.append("## Executive summary")
    p.append(summary)

    p.append(heading("Analysis approach"))
    p.append(state.get("plan", ""))
    if not needs_modeling:
        p.append(
            "*No predictive model was trained, because the question can be answered "
            "by summarizing the data.*"
        )

    p.append(heading("Data overview"))
    p.append("~~~text\n" + state.get("data_summary", "") + "\n~~~")
    p.append("### Cleaning steps")
    p.append(state.get("cleaning_log", "") or "No cleaning log available.")

    p.append(heading("Exploratory findings"))
    p.append(state.get("eda_insights", ""))
    if state.get("chart_files"):
        p.append(_images(state["chart_files"]))

    if needs_modeling:
        p.append(heading("Models"))
        if mr.get("error"):
            p.append(f"Modeling failed: {mr['error']}")
        elif has_model:
            best = mr["best_model"]
            target = state["target_column"]
            p.append(
                f"Target: **{target}** ({state['task_type']}). "
                f"{state.get('target_reason', '')}"
            )
            p.append(
                f"Models were compared with {mr['cv_folds']}-fold cross-validation on "
                f"**{mr['cv_metric']}**, using the training data only."
            )
            rows = [
                [name + (" (best)" if name == best else ""), m["cv_mean"], m["cv_std"]]
                for name, m in mr["results"].items()
            ]
            p.append(_table(["Model", f"CV {mr['cv_metric']} (mean)", "CV std"], rows))

            p.append(
                f"The best model, **{best}**, was then evaluated once on "
                f"{mr['n_test']} unseen rows:"
            )
            p.append(_table(["Metric", "Test value"], list(mr["test_metrics"].items())))
            if state["task_type"] == "regression":
                p.append(_regression_note(mr, target))

            p.append("**Features used:** " + ", ".join(mr["features"]))
            dropped = ", ".join(f"{c} ({why})" for c, why in mr["dropped"].items())
            p.append("**Columns not used:** " + (dropped or "none"))
            if state.get("excluded_features"):
                p.append(
                    "**Removed by the critic as suspected leakage:** "
                    + ", ".join(state["excluded_features"])
                )

            files = mr.get("explain_files", [])
            shap_files = [f for f in files if Path(f).name.startswith("shap_")]
            diag_files = [f for f in files if not Path(f).name.startswith("shap_")]

            if mr.get("top_features"):
                p.append(heading("What drives the predictions (SHAP)"))
                p.append(
                    _table(
                        ["Feature", "Importance"],
                        [[f["feature"], f["importance"]] for f in mr["top_features"]],
                    )
                )
                if shap_files:
                    p.append(_images(shap_files))
                p.append(
                    "*SHAP shows which features the model relies on. It does not show "
                    "what causes the outcome.*"
                )

            if diag_files:
                p.append(heading("Model diagnostics"))
                p.append(_images(diag_files))

        if state.get("critic_findings") or state.get("critic_report"):
            p.append(heading("Critic review"))
            retries = state.get("critic_retries", 0)
            p.append(f"Modeling attempts: **{retries + 1}**.")
            findings = state.get("critic_findings", [])
            if findings:
                p.append("\n".join(
                    f"- **{f['severity']}** ({f['check']}): {f['detail']}"
                    for f in findings
                ))
            p.append(state.get("critic_report", ""))

    p.append(heading("Limitations"))
    limits = [
        "The relationships found are associations, not proof of cause and effect.",
        "The cleaning and EDA code was written by an LLM and run automatically. "
        "Review it (see the appendix) before relying on the results.",
    ]
    if needs_modeling:
        n_test = mr.get("n_test", "a small number of")
        limits += [
            f"The held-out test set has {n_test} rows, so test metrics carry real uncertainty.",
            "Results come from one train/test split (random seed 42).",
            "The automatic leakage check only catches a single column that gives the "
            "answer away. It cannot catch leakage that comes from combinations of columns "
            "or from time ordering.",
        ]
    else:
        limits.append(
            "For descriptive questions the data was not imputed or filtered, so every "
            "figure is based only on the rows where that value exists."
        )
    p.append("\n".join(f"- {x}" for x in limits))

    p.append("## Appendix")
    if mr.get("model_file"):
        p.append(f"Saved model file: `{mr['model_file']}`")
    p.append("### Cleaning code\n~~~python\n" + state.get("cleaning_code", "") + "\n~~~")
    p.append("### EDA code\n~~~python\n" + state.get("eda_code", "") + "\n~~~")

    return "\n\n".join(p) + "\n"


def strip_images(md: str) -> str:
    """For the Markdown download: replace image lines with a plain note."""
    return re.sub(
        r"^!\[([^\]]*)\]\(IMG:[^)]*\)\s*$",
        r"*[Chart: \1 (see the HTML report)]*",
        md,
        flags=re.M,
    )


def build_html(md: str, charts_dir: Path) -> str:
    body = markdown.markdown(md, extensions=["tables", "fenced_code"])

    def embed(match):
        path = Path(charts_dir) / unquote(match.group(1))
        try:
            data = base64.b64encode(path.read_bytes()).decode()
        except OSError:
            return 'src=""'
        return f'src="data:image/png;base64,{data}"'

    body = re.sub(r'src="IMG:([^"]+)"', embed, body)
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Data analysis report</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )


def build_reports(state: dict, summary: str, charts_dir: Path):
    md_full = build_markdown(state, summary)
    return strip_images(md_full), build_html(md_full, charts_dir)