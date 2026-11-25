"""Q8 - build report/report.docx from the Markdown sections and the results.

Supported Markdown: # / ## / ### headings, paragraphs, "- " bullets,
"1. " numbered items, **bold**, `code`, images ![caption](path) and these
placeholders on a line of their own:

    {{table:results/some.csv}}           a CSV rendered as a Word table
    {{table:results/some.csv|col1,col2}} only the listed columns
    {{q6_tables}}                        the 2x2 metric tables of Q6
    {{pagebreak}}

Run after the result scripts:  python scripts/build_report.py
"""
import re

import _setup  # noqa: F401
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

from bpm.evaluation import metric_tables

ROOT = _setup.ROOT
SECTIONS = sorted((ROOT / "report" / "sections").glob("*.md"))
OUT = ROOT / "report" / "report.docx"

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)
for section in doc.sections:
    section.left_margin = section.right_margin = Cm(2.2)


def add_runs(paragraph, text):
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))", text):
        if not part:
            continue
        if part.startswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(10)
        elif re.fullmatch(r"\[[^\]]+\]\([^)]+\)", part):
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", part).groups()
            run = paragraph.add_run(f"{label} ({url})" if label != url else url)
            run.font.color.rgb = RGBColor(0x1F, 0x5F, 0xAF)
            run.underline = True
        else:
            paragraph.add_run(part)


def add_table(df: pd.DataFrame, index: bool = False):
    if index:
        df = df.reset_index()
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].map(lambda v: "" if pd.isna(v) else f"{v:.4g}")
    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Light Grid Accent 1"
    for cell, name in zip(table.rows[0].cells, df.columns):
        cell.text = str(name)
    for _, row in df.iterrows():
        for cell, value in zip(table.add_row().cells, row):
            cell.text = "" if pd.isna(value) else str(value)
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()


def placeholder(line: str) -> bool:
    m = re.fullmatch(r"\{\{(.+?)\}\}", line.strip())
    if not m:
        return False
    key = m.group(1)
    if key == "pagebreak":
        doc.add_page_break()
    elif key == "q6_tables":
        runs_path = ROOT / "results" / "q6_runs.csv"
        if runs_path.exists():
            for metric, table in metric_tables(pd.read_csv(runs_path)).items():
                doc.add_paragraph().add_run(metric).bold = True
                add_table(table, index=True)
    elif key.startswith("table:"):
        spec = key[len("table:"):]
        path, _, cols = spec.partition("|")
        if (ROOT / path).exists():
            df = pd.read_csv(ROOT / path)
            add_table(df[cols.split(",")] if cols else df)
        else:
            doc.add_paragraph(f"[missing: {path} - run the scripts first]")
    return True


def render(md: str):
    for block in re.split(r"\n\s*\n", md.strip()):
        lines = block.splitlines()
        first = lines[0]
        if placeholder(first) and len(lines) == 1:
            continue
        if first.startswith("#"):
            level = len(first) - len(first.lstrip("#"))
            doc.add_heading(first.lstrip("#").strip(), level=min(level, 3))
            rest = "\n".join(lines[1:]).strip()
            if rest:
                render(rest)
            continue
        img = re.fullmatch(r"!\[(.*?)\]\((.+?)\)", first.strip())
        if img:
            caption, path = img.groups()
            if (ROOT / path).exists():
                doc.add_picture(str(ROOT / path), width=Cm(16))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = cap.add_run(caption)
            run.italic = True
            run.font.size = Pt(9)
            continue
        if first.startswith("> "):
            p = doc.add_paragraph(style="Quote")
            add_runs(p, " ".join(ln.lstrip("> ").strip() for ln in lines))
            continue
        if all(re.match(r"\s*(- |\d+\. )", ln) for ln in lines):
            for ln in lines:
                numbered = re.match(r"\s*\d+\. ", ln)
                p = doc.add_paragraph(style="List Number" if numbered else "List Bullet")
                add_runs(p, re.sub(r"^\s*(- |\d+\. )", "", ln))
            continue
        add_runs(doc.add_paragraph(), " ".join(ln.strip() for ln in lines))


for path in SECTIONS:
    render(path.read_text(encoding="utf-8"))

OUT.parent.mkdir(exist_ok=True)
doc.save(OUT)
print(f"Wrote {OUT}")
