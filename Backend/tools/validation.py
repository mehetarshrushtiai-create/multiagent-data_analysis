import os

import pandas as pd

MAX_UPLOAD_MB = 50
MIN_ROWS = 20
MIN_COLS = 2


class InputError(Exception):
    """A problem with the user's input that we can explain in plain words."""


def check_api_key():
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        raise InputError(
            "No Gemini API key found. Add a line GOOGLE_API_KEY=your_key to the .env "
            "file (see .env.example) and restart the server."
        )


def validate_csv(path: str) -> dict:
    """Check that a saved upload is a usable CSV. Returns its size, or raises InputError."""
    size = os.path.getsize(path)
    if size == 0:
        raise InputError("The file is empty.")
    if size > MAX_UPLOAD_MB * 1024 * 1024:
        raise InputError(
            f"The file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller sample of it."
        )

    with open(path, "rb") as f:
        head = f.read(4096)
    if b"\x00" in head:
        raise InputError(
            "This does not look like a text CSV file. If it is an Excel file, "
            "save it as CSV first."
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise InputError("The file has no columns or data.") from None
    except UnicodeDecodeError:
        raise InputError(
            "The file is not UTF-8 text. In Excel, use 'Save as' and choose 'CSV UTF-8'."
        ) from None
    except pd.errors.ParserError as e:
        raise InputError(f"The file could not be read as a CSV: {e}") from None
    except Exception as e:
        raise InputError(f"The file could not be read: {e}") from None

    rows, cols = df.shape
    if cols < MIN_COLS:
        raise InputError(
            f"The file has {cols} column. It needs at least {MIN_COLS} columns. "
            "Check that the values are separated by commas."
        )
    if rows < MIN_ROWS:
        raise InputError(
            f"The file has only {rows} rows. It needs at least {MIN_ROWS} rows to analyze."
        )
    return {"rows": int(rows), "cols": int(cols)}


def friendly_error(exc) -> str:
    """Turn common API errors into a plain explanation. Other errors pass through."""
    text = str(exc)
    low = text.lower()
    if any(k in low for k in ("429", "resource_exhausted", "rate limit", "quota")):
        return "The Gemini API rate limit or quota was reached. Wait a minute and try again."
    if "api_key_invalid" in low or (
        "api key" in low and ("not valid" in low or "invalid" in low)
    ):
        return "The Gemini API key was rejected. Check GOOGLE_API_KEY in your .env file."
    if "no longer available" in low or ("model" in low and "not found" in low):
        return (
            "The Gemini model name was not found. Update the model name in graph.py "
            "(Google AI Studio lists the current names)."
        )
    return text