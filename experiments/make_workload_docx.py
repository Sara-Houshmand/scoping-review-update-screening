"""Screening workload table (park + pooled Cochrane reviews) to workload.docx. Run workload.py first."""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Pt

HERE = Path(__file__).resolve().parent


def pct(n, d):
    return f"{n:,} ({100 * n / d:.1f}%)"


def main():
    df = pd.read_csv(HERE / "analysis" / "workload.csv")
    inc = pd.read_csv(HERE / "analysis" / "per_run.csv")
    inc = inc[inc["variant"] == "adaptive DAF"].groupby(["dataset", "test"])["test_included"].first()
    df["included"] = [inc.get((d, t)) for d, t in zip(df["dataset"], df["test"])]

    coch = df[df["dataset"].str.startswith("CD")].groupby(["test", "model"], as_index=False)[
        ["records", "auto_excluded", "auto_included", "manual", "included_in_auto_excluded", "included"]].sum()
    coch["dataset"] = "Cochrane (22 reviews, pooled)"
    park = df[df["dataset"] == "park"].assign(dataset="Park accessibility")
    rows = pd.concat([park, coch]).sort_values(["dataset", "test", "model"], ascending=[False, True, True])

    doc = Document()
    doc.add_heading("Table *. Screening workload by decision category", level=2)
    cols = ["Dataset", "Test", "Model", "Records", "Auto-excluded", "Auto-included", "Manual screening",
            "Human review", "Included studies auto-excluded"]
    t = doc.add_table(rows=1, cols=len(cols))
    t.style = "Light Grid Accent 1"
    for i, c in enumerate(cols):
        t.rows[0].cells[i].text = c
    for r in rows.itertuples():
        review = r.manual + r.auto_included
        vals = [r.dataset, r.test, "Adaptive DAF" if r.model == "adaptive DAF" else "TF-IDF + LR (threshold 0.5)",
                f"{r.records:,}", pct(r.auto_excluded, r.records), pct(r.auto_included, r.records),
                pct(r.manual, r.records), f"{100 * review / r.records:.1f}%",
                f"{r.included_in_auto_excluded} of {int(r.included)}"]
        cells = t.add_row().cells
        for i, v in enumerate(vals):
            cells[i].text = v
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8)
    doc.add_paragraph("Human review = manual screening + auto-included records (verified by a reviewer). "
                      "TF-IDF + LR at the default threshold has no manual-screening category.").runs[0].font.size = Pt(8)
    out = HERE / "workload.docx"
    doc.save(out)
    print(rows[["dataset", "test", "model", "records", "auto_excluded", "auto_included", "manual",
                "included_in_auto_excluded", "included"]].to_string(index=False))


if __name__ == "__main__":
    main()
