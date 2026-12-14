import os
import shutil
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from tools.validation import InputError, check_api_key, friendly_error, validate_csv

try:
    check_api_key()
except InputError as e:
    sys.exit(f"\nSTARTUP ERROR: {e}\n")

from graph import graph  # noqa: E402  (imported after the key check on purpose)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("data", exist_ok=True)
charts_dir = Path(__file__).parent / "data" / "charts"
charts_dir.mkdir(parents=True, exist_ok=True)
reports_dir = Path(__file__).parent / "data" / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

app.mount("/charts", StaticFiles(directory=str(charts_dir)), name="charts")
app.mount("/reports", StaticFiles(directory=str(reports_dir)), name="reports")

LABELS = {
    "profiler": "Profiler",
    "planner": "Planner",
    "cleaner": "Cleaner",
    "eda": "EDA",
    "modeler": "Modeler",
    "critic": "Critic",
    "reporter": "Reporter",
}

JOBS: dict = {}
JOBS_LOCK = threading.Lock()   # protects the JOBS dictionary
RUN_LOCK = threading.Lock()    # only one analysis runs at a time
MAX_JOBS_KEPT = 20


# ---------- helpers ----------
def discard(*paths):
    """Delete files if they exist (used when an upload is rejected)."""
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


def next_node(node: str, state: dict):
    """Which agent runs after this one (mirrors the graph's routing)."""
    if node == "profiler":
        return "planner"
    if node == "planner":
        return "cleaner"
    if node == "cleaner":
        return "eda"
    if node == "eda":
        return "modeler" if state.get("needs_modeling", True) else "reporter"
    if node == "modeler":
        return "critic"
    if node == "critic":
        return "modeler" if state.get("critic_verdict") == "retry" else "reporter"
    return None  # reporter is the last step


def describe(node: str, update: dict, state: dict) -> str:
    """A short human-readable note about what an agent just did."""
    try:
        if node == "profiler":
            return (update.get("data_summary") or "").splitlines()[0]
        if node == "planner":
            kind = update.get("analysis_type", "")
            return f"{kind} question, " + (
                "models will be trained" if update.get("needs_modeling") else "no model needed"
            )
        if node == "cleaner":
            log = update.get("cleaning_log", "")
            if "failed after 3 attempts" in log:
                return "cleaning failed, using the original data"
            notes = [ln for ln in log.splitlines() if ln.strip()]
            return f"{len(notes)} cleaning notes"
        if node == "eda":
            return f"{len(update.get('chart_files', []))} charts created"
        if node == "modeler":
            mr = update.get("model_results") or {}
            if mr.get("error"):
                return "modeling failed"
            best = mr["best_model"]
            return f"best model: {best} ({mr['cv_metric']} {mr['results'][best]['cv_mean']})"
        if node == "critic":
            if update.get("critic_verdict") == "retry":
                removed = ", ".join(update.get("excluded_features", []))
                return f"suspected leakage ({removed}), re-running the model"
            serious = [
                f for f in update.get("critic_findings", []) if f["severity"] != "info"
            ]
            return f"{len(serious)} warnings or errors"
        if node == "reporter":
            return "report written"
    except Exception:
        pass
    return ""


def extract_csv_from_zip(zip_path: str, run_id: str) -> str:
    """Pull the largest CSV out of a ZIP and return its saved path."""
    with zipfile.ZipFile(zip_path) as zf:
        csv_files = [
            info for info in zf.infolist()
            if info.filename.lower().endswith(".csv")
            and not info.is_dir()
            and "__MACOSX" not in info.filename
        ]
        if not csv_files:
            raise HTTPException(status_code=400, detail="No CSV file found inside the ZIP.")

        chosen = max(csv_files, key=lambda i: i.file_size)
        out_path = os.path.join("data", f"{run_id}_{os.path.basename(chosen.filename)}")

        with zf.open(chosen) as src, open(out_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return out_path


def build_response(result: dict, csv_path: str) -> dict:
    mr = result.get("model_results") or {}
    return {
        "file_used": os.path.basename(csv_path).split("_", 1)[1],
        "analysis_type": result.get("analysis_type", "predictive"),
        "needs_modeling": result.get("needs_modeling", True),
        "plan": result.get("plan", ""),
        "data_summary": result.get("data_summary", ""),
        "cleaning_log": result.get("cleaning_log", ""),
        "cleaning_code": result.get("cleaning_code", ""),
        "eda_stats": result.get("eda_stats", ""),
        "eda_insights": result.get("eda_insights", ""),
        "eda_code": result.get("eda_code", ""),
        "charts": [f"/charts/{c}" for c in result.get("chart_files", [])],
        "target_column": result.get("target_column", ""),
        "task_type": result.get("task_type", ""),
        "target_reason": result.get("target_reason", ""),
        "model_results": mr or None,
        "explain_charts": [f"/charts/{c}" for c in mr.get("explain_files", [])],
        "critic_report": result.get("critic_report", ""),
        "critic_findings": result.get("critic_findings", []),
        "excluded_features": result.get("excluded_features", []),
        "critic_retries": result.get("critic_retries", 0),
        "report_summary": result.get("report_summary", ""),
        "report_view_url": f"/reports/{result['report_html']}",
        "report_html_download": f"/download/{result['report_html']}",
        "report_md_download": f"/download/{result['report_md']}",
    }


def run_job(job_id: str, csv_path: str, question: str):
    """Runs in a background thread: streams the graph and records each finished step."""
    job = JOBS[job_id]
    with RUN_LOCK:  # wait here if another analysis is running
        state = {"csv_path": csv_path, "question": question}
        counts: dict = {}
        with JOBS_LOCK:
            job["status"] = "running"
            job["current_node"] = "profiler"
            job["step_started"] = time.time()
            job["started"] = time.time()

        try:
            for chunk in graph.stream(dict(state), stream_mode="updates"):
                for node, update in chunk.items():
                    if node not in LABELS:
                        continue
                    update = update or {}
                    state.update(update)

                    now = time.time()
                    counts[node] = counts.get(node, 0) + 1
                    label = LABELS[node]
                    if node in ("modeler", "critic") and counts[node] > 1:
                        label += f" (attempt {counts[node]})"

                    nxt = next_node(node, state)
                    with JOBS_LOCK:
                        job["steps"].append({
                            "node": node,
                            "label": label,
                            "detail": describe(node, update, state),
                            "seconds": round(now - job["step_started"], 1),
                        })
                        job["current_node"] = nxt
                        job["current_label"] = (
                            LABELS[nxt]
                            + (f" (attempt {counts.get(nxt, 0) + 1})"
                               if nxt in ("modeler", "critic") and counts.get(nxt, 0) >= 1
                               else "")
                            if nxt else None
                        )
                        job["step_started"] = now

            result = build_response(state, csv_path)
            with JOBS_LOCK:
                job["result"] = result
                job["current_node"] = None
                job["current_label"] = None
                job["total_seconds"] = round(time.time() - job["started"], 1)
                job["status"] = "done"
        except Exception as e:
            with JOBS_LOCK:
                failed = job.get("current_label") or job.get("current_node") or "pipeline"
                job["error"] = f"The {failed} step failed: {friendly_error(e)}"
                job["current_node"] = None
                job["current_label"] = None
                job["status"] = "error"


# ---------- endpoints ----------
@app.get("/download/{filename}")
def download_report(filename: str):
    """Send a report as a file download."""
    safe = os.path.basename(filename)
    path = reports_dir / safe
    if path.suffix not in (".md", ".html") or not path.exists():
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(path, filename=safe)


@app.post("/jobs")
def create_job(file: UploadFile = File(...), question: str = Form(...)):
    name = os.path.basename(file.filename or "")
    if not name.lower().endswith((".csv", ".zip")):
        raise HTTPException(status_code=400, detail="Please upload a .csv or .zip file.")
    if len(question.strip()) < 3:
        raise HTTPException(
            status_code=400, detail="Please type a question about the data."
        )

    run_id = uuid.uuid4().hex[:8]  # unique per request, so runs never overwrite each other
    upload_path = os.path.join("data", f"{run_id}_upload_{name}")
    with open(upload_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    csv_path = None
    try:
        if zipfile.is_zipfile(upload_path):
            csv_path = extract_csv_from_zip(upload_path, run_id)
            os.remove(upload_path)
        else:
            csv_path = os.path.join("data", f"{run_id}_{name}")
            os.replace(upload_path, csv_path)
        validate_csv(csv_path)
    except InputError as e:
        discard(upload_path, csv_path)
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        discard(upload_path, csv_path)
        raise

    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "queued",
            "steps": [],
            "current_node": None,
            "current_label": None,
            "step_started": time.time(),
            "started": time.time(),
            "total_seconds": None,
            "error": None,
            "result": None,
        }
        # keep memory small: forget the oldest jobs
        while len(JOBS) > MAX_JOBS_KEPT:
            JOBS.pop(next(iter(JOBS)))

    threading.Thread(
        target=run_job, args=(job_id, csv_path, question), daemon=True
    ).start()
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job.")
        current = None
        if job["status"] == "running" and job.get("current_label"):
            current = {
                "label": job["current_label"],
                "seconds": round(time.time() - job["step_started"], 1),
            }
        return {
            "status": job["status"],
            "steps": list(job["steps"]),
            "current": current,
            "total_seconds": job.get("total_seconds"),
            "error": job["error"],
            "result": job["result"] if job["status"] == "done" else None,
        }