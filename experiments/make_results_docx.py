"""Write every available result table to results.docx (tables only)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.shared import Pt, Cm

import analyze
import summarize

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
A = HERE / "analysis"


def fmt(v):
    if isinstance(v, float):
        return "" if np.isnan(v) else f"{v:.3f}"
    return "" if v is None else str(v)


def add_table(doc, title, df):
    doc.add_heading(title, level=2)
    if df is None or len(df) == 0:
        doc.add_paragraph("No finished runs.")
        return
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    for i, c in enumerate(df.columns):
        t.rows[0].cells[i].text = str(c)
    for r in df.itertuples(index=False):
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = fmt(v)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(7)


def main():
    per_run = pd.read_csv(A / "per_run.csv")
    per_dataset = pd.read_csv(A / "per_dataset.csv")
    cols = ["dataset", "variant", "train_included", "test_included", "found", "recall_included",
            "recall_excluded", "hitl_included_retained", "hitl_excluded_auto", "auc", "avg_precision",
            "wss95", "wss100"]

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(1.5))
    doc.add_heading("Results", level=1)

    add_table(doc, "Table 1. Datasets", pd.read_csv(HERE / "data" / "summary.csv"))
    splits = [dict(dataset=f.parent.name, **json.loads(f.read_text())) for f in sorted(RUNS.glob("*/time80_split.json"))]
    add_table(doc, "Table 2. Temporal 80/20 split per dataset", pd.DataFrame(splits))

    pools = pd.DataFrame([p for p in (analyze.pooled(per_run, t, v) for t in ("temporal", "holdout")
                                      for v in ("adaptive DAF", "adaptive no DAF", "TF-IDF + LR baseline")) if p])
    add_table(doc, "Table 3. Pooled over 22 Cochrane reviews (value [95% CI, cluster bootstrap])", pools)

    for n, (test, title) in enumerate([("temporal", "Temporal 80/20 test"), ("update 2025", "Park 2025 update set"),
                                       ("holdout", "Holdout 50/50 (stage 6; park: mean of 5 seeds)")], start=4):
        d = per_dataset[per_dataset["test"] == test].sort_values(["dataset", "variant"])[cols]
        add_table(doc, f"Table {n}. {title}, per dataset and model", d)

    tests = []
    compared = ("recall_included", "recall_excluded", "hitl_included_retained", "hitl_excluded_auto", "auc", "wss95")
    for (test, a, b), metrics in [
        (("temporal", "adaptive DAF", "adaptive no DAF"), compared),
        (("temporal", "adaptive DAF", "TF-IDF + LR baseline"), compared),
        (("holdout", "adaptive DAF", "TF-IDF + LR baseline"), compared)]:
        for m in metrics:
            r = analyze.paired(per_dataset, test, a, b, m)
            if r:
                tests.append(r)
    add_table(doc, "Table 7. Paired comparisons across datasets (Wilcoxon signed-rank)", pd.DataFrame(tests))

    trend = analyze.included_plot(per_dataset, A / "performance_vs_included.png")
    add_table(doc, "Table 8. Performance vs Included training records (Spearman)", trend)
    doc.add_picture(str(A / "performance_vs_included.png"), width=Cm(24))

    add_table(doc, "Table 9. Park ablation (temporal 80/20 split, one seed)", summarize.park_ablation())

    hold = summarize.collect("holdout")
    add_table(doc, "Table 10. Stage-6 holdout summary (adaptive)", hold)

    out = HERE / "results.docx"
    doc.save(out)
    print(out)


if __name__ == "__main__":
    main()
