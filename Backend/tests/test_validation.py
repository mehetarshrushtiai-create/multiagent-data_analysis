import pytest

from tools.validation import InputError, check_api_key, friendly_error, validate_csv


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_accepts_a_normal_csv(tmp_path):
    rows = "\n".join(f"{i},{i * 2}" for i in range(30))
    info = validate_csv(write(tmp_path, "ok.csv", "a,b\n" + rows + "\n"))
    assert info == {"rows": 30, "cols": 2}


def test_rejects_an_empty_file(tmp_path):
    with pytest.raises(InputError, match="empty"):
        validate_csv(write(tmp_path, "empty.csv", ""))


def test_rejects_a_single_column(tmp_path):
    text = "a\n" + "\n".join(str(i) for i in range(30)) + "\n"
    with pytest.raises(InputError, match="at least 2 columns"):
        validate_csv(write(tmp_path, "one.csv", text))


def test_rejects_too_few_rows(tmp_path):
    with pytest.raises(InputError, match="rows"):
        validate_csv(write(tmp_path, "tiny.csv", "a,b\n1,2\n3,4\n"))


def test_rejects_binary_files(tmp_path):
    path = tmp_path / "x.csv"
    path.write_bytes(b"PK\x00\x01\x02binary")
    with pytest.raises(InputError, match="text CSV"):
        validate_csv(str(path))


def test_missing_api_key_is_reported(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(InputError, match="API key"):
        check_api_key()


def test_present_api_key_passes(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy")
    check_api_key()


def test_friendly_error_rate_limit():
    msg = friendly_error(Exception("429 RESOURCE_EXHAUSTED: quota exceeded"))
    assert "rate limit" in msg


def test_friendly_error_bad_key():
    msg = friendly_error(Exception("API key not valid. Please pass a valid API key."))
    assert "GOOGLE_API_KEY" in msg


def test_friendly_error_retired_model():
    msg = friendly_error(Exception("404 NOT_FOUND: model is no longer available"))
    assert "model name" in msg


def test_friendly_error_passes_unknown_errors_through():
    assert friendly_error(Exception("something odd")) == "something odd"