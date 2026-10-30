"""
Manual screening workload per dataset: share of test records auto-excluded, auto-included and
sent to manual screening. Adaptive DAF from its predictions; TF-IDF + LR at the default 0.5
threshold has no manual band (flagged records are its auto-included ones).

    python workload.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
TESTS = {"temporal": "time80", "update 2025": "paper_update"}


def main():
    rows = []
    for test, exp in TESTS.items():
        for f in sorted(RUNS.glob(f"*/adaptive/{exp}/results/temporal_update/predictions.xlsx")):
            p = pd.read_excel(f, usecols=["label", "disposition"])
            n = len(p)
            d = p["disposition"].str.lower()
            auto_inc = d.str.startswith("included") | d.str.startswith("auto") & d.str.contains("includ")
            manual = d.str.contains("manual")
            auto_exc = ~auto_inc & ~manual
            rows.append(dict(dataset=f.parts[-6], test=test, model="adaptive DAF", records=n,
                             auto_excluded=int(auto_exc.sum()), auto_included=int(auto_inc.sum()),
                             manual=int(manual.sum()),
                             included_in_auto_excluded=int((auto_exc & (p["label"] == 1)).sum())))
    tf = pd.read_csv(HERE / "analysis" / "per_run.csv")
    tf = tf[(tf["variant"] == "TF-IDF + LR baseline") & tf["test"].isin(TESTS)]
    for r in tf.itertuples():
        rows.append(dict(dataset=r.dataset, test=r.test, model="TF-IDF + LR (0.5)", records=r.test_records,
                         auto_excluded=r.test_records - r.flagged, auto_included=r.flagged, manual=0,
                         included_in_auto_excluded=r.test_included - r.found))
    df = pd.DataFrame(rows)
    for c in ("auto_excluded", "auto_included", "manual"):
        df[f"{c}_%"] = (100 * df[c] / df["records"]).round(1)
    df["human_review_%"] = (100 * (df["manual"] + df["auto_included"]) / df["records"]).round(1)
    df = df.sort_values(["test", "dataset", "model"])
    df.to_csv(HERE / "analysis" / "workload.csv", index=False)

    coch = df[df["dataset"].str.startswith("CD")].groupby(["test", "model"])[
        ["records", "auto_excluded", "auto_included", "manual", "included_in_auto_excluded"]].sum()
    for c in ("auto_excluded", "auto_included", "manual"):
        coch[f"{c}_%"] = (100 * coch[c] / coch["records"]).round(1)
    print(df[~df["dataset"].str.startswith("CD")].to_string(index=False))
    print("\nCochrane pooled (22 reviews)\n", coch.to_string())


if __name__ == "__main__":
    main()
