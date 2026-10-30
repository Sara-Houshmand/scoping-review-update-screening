"""
How the stage-6 park models treat Excluded test records from each training cluster.
Each test record gets the cluster of its nearest Excluded training record (GloVe space).

    python park_cluster_check.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / "adaptive"
SHARED = HERE / "runs" / "park"

sys.path.insert(0, str(PKG))
os.chdir(PKG)
import config as C
from screening import pipeline

C.PREPARED_PATH = SHARED / "prepared.xlsx"
C.GLOVE_CACHE = SHARED / "glove_vectors.npz"
C.PARAPHRASE_PATH = SHARED / "paraphrases.xlsx"


def check(name, year, experiment):
    dev, update, X = pipeline.load_data(C, year)
    labels = dev["label"].to_numpy()
    fit, _ = pipeline.validation_split(labels, np.arange(len(dev)), C, C.BASE_SEED)
    train, X_train = dev.iloc[fit].reset_index(drop=True), X[fit]
    pos = np.where(train["label"].to_numpy() == 1)[0]
    para = pipeline.load_paraphrases(C, True)
    n_para = int(para["record_id"].isin(set(train["record_id"].iloc[pos])).sum())
    n_pos_final = pipeline.planned_positive_count(len(pos), "paraphrase", C, n_para)
    us = pipeline.undersample_training(train, X_train, "spectral", n_pos_final, C, C.BASE_SEED)

    # GloVe vectors of the test records, row-aligned with `update`
    prepared = pd.read_excel(C.PREPARED_PATH, usecols=["record_id"])
    X_all = np.load(C.GLOVE_CACHE)["X"]
    row = {r: i for i, r in enumerate(prepared["record_id"])}
    X_test = X_all[[row[r] for r in update["record_id"]]]

    preds = pd.read_excel(SHARED / "adaptive" / experiment / "results" / "temporal_update" / "predictions.xlsx")
    test = update[["record_id"]].merge(preds, on="record_id")
    ok = ~np.isnan(X_test).any(axis=1)
    nearest = cdist(X_test[ok], X_train[us.neg_v]).argmin(axis=1)
    test["cluster"] = -1
    test.loc[ok, "cluster"] = us.clusters[nearest]

    rows = []
    for c in sorted(us.result.cluster_sizes):
        sub = test[(test["cluster"] == c) & (test["label"] == 0)]
        inc = test[(test["cluster"] == c) & (test["label"] == 1)]
        d = sub["disposition"].value_counts()
        rows.append(dict(test=name, cluster=c, train_excluded=us.result.cluster_sizes[c],
                         train_retained=us.result.kept_per_cluster[c], test_excluded=len(sub),
                         auto_excluded=int(d.get("Excluded", 0)), manual=int(d.get("Manual Screening Required", 0)),
                         auto_included=int(d.get("Included", 0)),
                         rejected_pct=round(100 * (sub["predicted"] == 0).mean(), 1) if len(sub) else np.nan,
                         test_included=len(inc)))
    print(test["disposition"].value_counts().to_dict())
    return rows


def main():
    split = json.loads((SHARED / "time80_split.json").read_text())
    rows = check("temporal 80/20", split["cutoff_year"], "time80") + check("2025 update", 2025, "paper_update")
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "analysis" / "park_cluster_check.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
