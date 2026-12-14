"""Builds the docs/ folder that GitHub Pages serves: an index page plus the sample reports."""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

items = []
for f in sorted(SAMPLES.glob("*.html")):
    shutil.copy(f, DOCS / f.name)
    title = f.stem.replace("_", " ").title()
    items.append(f'<li><a href="{f.name}">{title}</a></li>')

page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Multi-Agent Data Analyst: sample reports</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:700px;margin:40px auto;padding:0 16px;
line-height:1.6;color:#1f2937}}</style></head>
<body>
<h1>Multi-Agent Data Analyst: sample reports</h1>
<p>These reports were generated automatically by the pipeline from a CSV and a plain-English
question. They are static pages, so nothing here runs any code.</p>
<ul>
{chr(10).join(items)}
</ul>
<p><a href="https://github.com/mehetarshrushtiai-create/data-analyst-agents">Source code on GitHub</a></p>
</body></html>
"""
(DOCS / "index.html").write_text(page, encoding="utf-8")
print(f"Wrote docs/index.html with {len(items)} report(s)")