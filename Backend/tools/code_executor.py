import ast
import os
import re
import subprocess
import sys
import tempfile
import time

try:
    import psutil
except ImportError:  # the memory limit is skipped when psutil is missing
    psutil = None

ALLOWED_IMPORTS = {
    "pandas", "numpy", "matplotlib", "scipy", "seaborn", "sklearn",
    "math", "statistics", "re", "json", "datetime", "collections", "itertools",
    "functools", "string", "warnings", "typing", "decimal", "fractions",
    "textwrap", "calendar", "random", "copy", "operator", "numbers",
}
BLOCKED_CALLS = {
    "eval", "exec", "compile", "open", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "exit", "quit",
}
BLOCKED_ATTRS = {
    "read_pickle", "to_pickle", "read_html", "read_clipboard", "to_clipboard",
    "read_sql", "read_sql_query", "read_sql_table", "to_sql", "read_xml",
    "system", "popen", "environ", "getenv", "rmtree", "unlink", "rmdir",
    "urlopen", "urlretrieve",
}
URL_PATTERN = re.compile(r"^\s*(https?|ftp|file)://", re.IGNORECASE)
SAFE_ENV_KEYS = {
    "PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR",
    "HOME", "USERPROFILE", "LANG", "LC_ALL",
}
MAX_OUTPUT_CHARS = 20000
DEFAULT_MEMORY_MB = 2048


def check_code(code: str) -> list:
    """Read the code WITHOUT running it. Returns a list of problems (empty = allowed)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []  # let Python report the syntax error in the normal way

    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_IMPORTS:
                    problems.append(f"import of '{top}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if node.level or top not in ALLOWED_IMPORTS:
                problems.append(f"import from '{node.module or '.'}' is not allowed")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_CALLS:
                problems.append(f"call to '{node.func.id}()' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                problems.append(f"access to '{node.attr}' is not allowed")
            elif node.attr in BLOCKED_ATTRS:
                problems.append(f"use of '.{node.attr}' is not allowed")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__") and node.id != "__name__":
                problems.append(f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if URL_PATTERN.match(node.value):
                problems.append("web or file URLs are not allowed")
    return list(dict.fromkeys(problems))  # remove duplicates, keep order


def safe_environment(tmp: str) -> dict:
    """Only harmless variables. Secrets such as GOOGLE_API_KEY are NOT passed on."""
    env = {k: v for k, v in os.environ.items() if k.upper() in SAFE_ENV_KEYS}
    env.update(
        PYTHONIOENCODING="utf-8",
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=tmp,
    )
    return env


def memory_mb(proc) -> float:
    if psutil is None:
        return 0.0
    try:
        parent = psutil.Process(proc.pid)
        total = parent.memory_info().rss
        for child in parent.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return total / (1024 * 1024)
    except psutil.Error:
        return 0.0


def kill_tree(proc):
    try:
        if psutil is not None:
            for child in psutil.Process(proc.pid).children(recursive=True):
                try:
                    child.kill()
                except psutil.Error:
                    pass
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    extra = len(text) - MAX_OUTPUT_CHARS
    return text[:MAX_OUTPUT_CHARS] + f"\n... (output truncated, {extra} more characters)"


def run_python_code(
    code: str,
    csv_path: str,
    timeout: int = 60,
    max_memory_mb: int = DEFAULT_MEMORY_MB,
    enforce_policy: bool = True,
) -> dict:
    """Run Python code in a separate process. 'df' is preloaded from the CSV."""
    if enforce_policy:
        problems = check_code(code)
        if problems:
            return {
                "success": False,
                "stdout": "",
                "stderr": (
                    "Blocked by the safety check:\n- " + "\n- ".join(problems)
                    + "\nRewrite the code using only pandas, numpy and matplotlib, "
                    "with no file access except the paths you were told to write."
                ),
                "blocked": True,
            }

    csv_path = os.path.abspath(csv_path)
    header = (
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        f"df = pd.read_csv(r'{csv_path}')\n"
    )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        script = os.path.join(tmp, "script.py")
        out_file = os.path.join(tmp, "stdout.txt")
        err_file = os.path.join(tmp, "stderr.txt")
        with open(script, "w", encoding="utf-8") as f:
            f.write(header + code)

        reason = None
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with open(out_file, "wb") as out_f, open(err_file, "wb") as err_f:
            proc = subprocess.Popen(
                [sys.executable, script],
                stdout=out_f,
                stderr=err_f,
                cwd=tmp,
                env=safe_environment(tmp),
                creationflags=flags,
            )
            started = time.time()
            while proc.poll() is None:
                if time.time() - started > timeout:
                    reason = f"Timed out after {timeout} seconds"
                    kill_tree(proc)
                    break
                if psutil is not None and memory_mb(proc) > max_memory_mb:
                    reason = f"Stopped: the code used more than {max_memory_mb} MB of memory"
                    kill_tree(proc)
                    break
                time.sleep(0.1)

        with open(out_file, "rb") as f:
            stdout = f.read().decode("utf-8", errors="replace")
        with open(err_file, "rb") as f:
            stderr = f.read().decode("utf-8", errors="replace")

        return {
            "success": reason is None and proc.returncode == 0,
            "stdout": clip(stdout),
            "stderr": reason if reason else clip(stderr),
        }