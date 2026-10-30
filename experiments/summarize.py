"""
Collect every finished run into summary tables.

    python summarize.py

Writes results_summary.md and results_*.csv next to this script.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
VERSIONS = ("manual", "adaptive")


def mean_sd(values, scale=1.0, digits=1):
    v = np.array(values, dtype=float) * scale
    if len(v) == 0:
        return ""
    if len(v) == 1:
        return f"{v[0]:.{digits}f}"
    return f"{np.nanmean(v):.{digits}f} ± {np.nanstd(v, ddof=1):.{digits}f}"


def row(dataset, version, runs):
    m = [r["metrics"] for r in runs]
    hp = [r["training"].get("hyperparameters", {}) for r in runs]
    return {
        "dataset": dataset, "version": version, "runs": len(runs),
        "test records": mean_sd([x["n"] for x in m], digits=0),
        "test Included": mean_sd([x["n_included"] for x in m], digits=0),
        "Recall Included %": mean_sd([x["recall_included"] for x in m], 100),
        "Recall Excluded %": mean_sd([x["recall_excluded"] for x in m], 100),
        "FN": mean_sd([x["FN"] for x in m]),
        "FP": mean_sd([x["FP"] for x in m]),
        "HITL Included retained %": mean_sd([x["hitl"]["included_retained_pct"] for x in m]),
        "HITL Excluded auto-excluded %": mean_sd([x["hitl"]["excluded_auto_excluded_pct"] for x in m]),
        "K": mean_sd([h["clustering"]["n_clusters"] for h in hp if "clustering" in h]),
        "gamma": mean_sd([h["gamma"] for h in hp if "gamma" in h], digits=2),
        "epoch kept": mean_sd([h["epochs_kept"] for h in hp if "epochs_kept" in h]),
        "thresholds": ", ".join(sorted({h.get("threshold_method", "") for h in hp} - {""})),
    }


def collect(experiment):
    rows = []
    for ds_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        for version in VERSIONS:
            base = ds_dir / version / experiment / "results"
            if experiment.startswith("holdout"):
                stage = "stage4" if experiment.endswith("nodaf") else "stage6"
                files = sorted((ds_dir / version / "holdout" / "results").glob(f"{stage}/seed*/metrics.json"))
            else:
                files = [f for f in [base / "temporal_update" / "metrics.json"] if f.exists()]
            runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
            if runs:
                rows.append(row(ds_dir.name, version, runs))
    return pd.DataFrame(rows)


PARK_ABLATIONS = [  # (variant, experiment suffix)
    ("Full adaptive method (stage 6)", ""),
    ("DAF replaced by focal loss (stage 4)", "_nodaf"),
    ("Random undersampling, same budget (stage 7)", "_s7"),
    ("Without oversampling (stage 8)", "_s8"),
    ("Without CNN, BERT only (stage 9)", "_s9"),
    ("Without undersampling, all Excluded kept (stage 10)", "_s10"),
]


def park_ablation():
    """One row per variant on the park temporal 80/20 split."""
    base = RUNS / "park" / "adaptive"
    rows = []
    for name, suffix in PARK_ABLATIONS:
        path = base / f"time80{suffix}" / "results" / "temporal_update" / "metrics.json"
        if not path.exists():
            rows.append([name, "", "", "", ""])
            continue
        m = json.loads(path.read_text(encoding="utf-8"))["metrics"]
        rows.append([name, f"{m['TP']}/{m['n_included']} ({100 * m['recall_included']:.1f}%)",
                     f"{100 * m['recall_excluded']:.1f}%", m["FN"], m["FP"]])
    return pd.DataFrame(rows, columns=["variant", "Included found", "Excluded recall", "FN", "FP"])


def markdown(df):
    if df.empty:
        return "_no finished runs yet_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    sections = [
        ("time80", "Temporal 80/20 test (train on the oldest ~80% of records, test on the newest ~20%)"),
        ("time80_nodaf", "Temporal 80/20 test, DAF replaced by focal loss (stage 4)"),
        ("paper_update", "Park 2025 update set"),
        ("holdout", "Holdout 50/50 (stage 6, mean ± SD over seeds)"),
    ]
    out = ["# Results summary", ""]
    for exp, title in sections:
        df = collect(exp)
        df.to_csv(HERE / f"results_{exp}.csv", index=False)
        out += [f"## {title}", "", markdown(df), ""]
    ablation = park_ablation()
    ablation.to_csv(HERE / "results_park_ablation.csv", index=False)
    out += ["## Park ablation (temporal 80/20 split, one component changed at a time)", "", markdown(ablation), ""]
    splits = []
    for f in sorted(RUNS.glob("*/time80_split.json")):
        splits.append(dict(dataset=f.parent.name, **json.loads(f.read_text(encoding="utf-8"))))
    if splits:
        out += ["## Temporal split per dataset", "", markdown(pd.DataFrame(splits)), ""]
    (HERE / "results_summary.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
