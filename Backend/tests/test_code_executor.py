import pytest

from tools.code_executor import run_python_code


def make_csv(tmp_path):
    path = tmp_path / "small.csv"
    path.write_text("a,b\n1,x\n2,y\n3,z\n", encoding="utf-8")
    return str(path)


def test_runs_good_code(tmp_path):
    result = run_python_code("print(df.shape)", make_csv(tmp_path))
    assert result["success"] is True
    assert "(3, 2)" in result["stdout"]


def test_reports_errors(tmp_path):
    result = run_python_code("print(df['missing'])", make_csv(tmp_path))
    assert result["success"] is False
    assert "KeyError" in result["stderr"]


def test_stops_infinite_loops(tmp_path):
    result = run_python_code("while True: pass", make_csv(tmp_path), timeout=2)
    assert result["success"] is False
    assert "Timed out" in result["stderr"]


def test_blocks_dangerous_imports(tmp_path):
    result = run_python_code("import os\nprint(os.listdir('.'))", make_csv(tmp_path))
    assert result["success"] is False
    assert result.get("blocked") is True
    assert "'os'" in result["stderr"]


def test_blocks_open_and_eval(tmp_path):
    result = run_python_code("print(open('x.txt').read())", make_csv(tmp_path))
    assert result.get("blocked") is True
    assert "open()" in result["stderr"]


def test_blocks_urls(tmp_path):
    code = "import pandas as pd\nx = pd.read_csv('https://example.com/data.csv')"
    result = run_python_code(code, make_csv(tmp_path))
    assert result.get("blocked") is True
    assert "URL" in result["stderr"]


def test_blocks_dunder_tricks(tmp_path):
    result = run_python_code("print(().__class__)", make_csv(tmp_path))
    assert result.get("blocked") is True


def test_allows_normal_data_science_code(tmp_path):
    code = (
        "import matplotlib.pyplot as plt\n"
        "from scipy import stats\n"
        "print(df['a'].mean())\n"
    )
    result = run_python_code(code, make_csv(tmp_path))
    assert result["success"] is True
    assert "2.0" in result["stdout"]


def test_syntax_errors_are_reported_normally(tmp_path):
    result = run_python_code("def (:", make_csv(tmp_path))
    assert result["success"] is False
    assert "SyntaxError" in result["stderr"]
    assert not result.get("blocked")


def test_api_key_is_not_passed_to_the_child_process(tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-value-123")
    code = "import os\nprint(os.environ.get('GOOGLE_API_KEY'))"
    result = run_python_code(code, make_csv(tmp_path), enforce_policy=False)
    assert result["success"] is True
    assert "secret-value-123" not in result["stdout"]
    assert "None" in result["stdout"]


def test_long_output_is_truncated(tmp_path):
    result = run_python_code("print('x' * 50000)", make_csv(tmp_path))
    assert result["success"] is True
    assert len(result["stdout"]) < 25000
    assert "truncated" in result["stdout"]


def test_memory_limit_stops_the_process(tmp_path):
    pytest.importorskip("psutil")
    code = "x = [0] * 100_000_000\nimport time\ntime.sleep(15)\n"
    result = run_python_code(
        code, make_csv(tmp_path), timeout=25, max_memory_mb=300, enforce_policy=False
    )
    assert result["success"] is False
    assert "memory" in result["stderr"]