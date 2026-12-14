"""
Delete old run files from data/. Dry run by default.

    python cleanup.py              show what would be deleted (older than 3 days)
    python cleanup.py --days 0     include everything from earlier runs
    python cleanup.py --delete     really delete

Never touches data/eval/, data/titanic.csv or data/housing_demo.csv.
Do not run it while an analysis is running.
"""
import re
import shutil
import sys
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
RUN_CSV = re.compile(r"^(cleaned_.*|[0-9a-f]{8}_.*)\.csv$")


def size_of(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def candidates():
    for p in DATA.glob("*.csv"):
        if RUN_CSV.match(p.name):
            yield p
    for sub in ("charts", "reports", "models"):
        folder = DATA / sub
        if folder.exists():
            yield from folder.iterdir()


def main():
    args = sys.argv[1:]
    days = 3.0
    if "--days" in args:
        try:
            days = float(args[args.index("--days") + 1])
        except (IndexError, ValueError):
            sys.exit("Usage: python cleanup.py [--days N] [--delete]")
    really_delete = "--delete" in args

    if not DATA.exists():
        print("No data/ folder found.")
        return

    cutoff = time.time() - days * 86400
    old = [p for p in candidates() if p.stat().st_mtime <= cutoff]

    total = 0
    for p in old:
        size = size_of(p)
        total += size
        print(f"{'DELETE' if really_delete else 'would delete'}: "
              f"{p.relative_to(DATA.parent)} ({size / 1024:.0f} KB)")
        if really_delete:
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)

    verb = "Deleted" if really_delete else "Would delete"
    print(f"\n{verb} {len(old)} items, {total / 1024 / 1024:.1f} MB.")
    if not really_delete and old:
        print("Run again with --delete to remove them.")


if __name__ == "__main__":
    main()