"""
Evaluation, the TF-IDF + logistic regression baseline and statistics for every finished run.

    python analyze.py

For each test set (temporal 80/20, park 2025 update, holdout) and each model variant
(adaptive DAF, adaptive without DAF, manual configuration where it exists, and a TF-IDF +
logistic regression baseline fitted here on the same training records):
  * recall on Included / Excluded at the model's own threshold (baseline: p = 0.5)
  * ROC-AUC and average precision, with a stratified bootstrap 95% CI for the AUC
  * WSS@95 and WSS@100 (work saved over sampling, Cohen et al. 2006): the share of records
    a reviewer can skip when screening in score order until 95% / 100% of the Included
    records are found, minus the 5% / 0% a random order would save
Across datasets:
  * Wilcoxon signed-rank tests (paired by dataset) and cluster-bootstrap 95% CIs over reviews
  * AUC and WSS@95 against the number of Included records available for training (Spearman)

Writes analysis/{per_run.csv, per_dataset.csv, statistics.md, performance_vs_included.png,
analysis_report.md}.
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from run import PACKAGES, dataset_settings

sys.path.insert(0, str(PACKAGES["adaptive"]))
from screening.metrics import dispositions  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = HERE / "analysis"
RNG = np.random.default_rng(42)
N_BOOT = 2000

# (experiment folder, test name, variant name)
SOURCES = [
    ("adaptive/time80", "temporal", "adaptive DAF"),
    ("adaptive/time80_nodaf", "temporal", "adaptive no DAF"),
    ("manual/time80", "temporal", "manual configuration"),
    ("adaptive/paper_update", "update 2025", "adaptive DAF"),
    ("adaptive/paper_update_nodaf", "update 2025", "adaptive no DAF"),
]


# ---------------------------------------------------------------- metrics

def wss(scores, labels, recall):
    """Work saved over sampling at `recall` when records are screened in descending score order."""
    order = np.argsort(-scores, kind="stable")
    hits = np.cumsum(labels[order] == 1)
    needed = int(np.ceil(recall * labels.sum()))
    n_screened = int(np.argmax(hits >= needed)) + 1
    return (len(labels) - n_screened) / len(labels) - (1 - recall)


def auc_ci(scores, labels, n_boot=N_BOOT):
    pos, neg = np.where(labels == 1)[0], np.where(labels == 0)[0]
    stats = []
    for _ in range(n_boot):
        idx = np.concatenate([RNG.choice(pos, len(pos)), RNG.choice(neg, len(neg))])
        if len(np.unique(labels[idx])) == 2:
            stats.append(roc_auc_score(labels[idx], scores[idx]))
    return np.percentile(stats, [2.5, 97.5])


def evaluate(scores, labels, predicted, disposition):
    """Ranking metrics, the binary decision and the human-in-the-loop dispositions."""
    scores, labels, predicted, disposition = map(np.asarray, (scores, labels, predicted, disposition))
    lo, hi = auc_ci(scores, labels)
    tp = int(((predicted == 1) & (labels == 1)).sum())
    tn = int(((predicted == 0) & (labels == 0)).sum())
    auto_excluded = disposition == "Excluded"
    return dict(
        test_records=len(labels), test_included=int(labels.sum()), test_excluded=int((labels == 0).sum()),
        found=tp, excluded_correct=tn, flagged=int((predicted == 1).sum()),
        recall_included=tp / labels.sum(), recall_excluded=tn / (labels == 0).sum(),
        hitl_included_retained=float(((~auto_excluded) & (labels == 1)).sum() / labels.sum()),
        hitl_excluded_auto=float((auto_excluded & (labels == 0)).sum() / (labels == 0).sum()),
        hitl_to_review=float((~auto_excluded).mean()),
        auc=roc_auc_score(labels, scores), auc_lo=lo, auc_hi=hi,
        avg_precision=average_precision_score(labels, scores),
        wss95=wss(scores, labels, 0.95), wss100=wss(scores, labels, 1.0),
    )


# ---------------------------------------------------------------- data

def load_prepared(ds):
    df = pd.read_excel(RUNS / ds / "prepared.xlsx", usecols=["record_id", "combined", "year", "label"])
    df["combined"] = df["combined"].fillna("").astype(str)
    return df


def tfidf_scores(train, *others):
    """TF-IDF (uni+bigrams) + class-balanced logistic regression; returns logits for `others`."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True, stop_words="english")
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, solver="liblinear")
    clf.fit(vec.fit_transform(train["combined"]), train["label"])
    return [clf.decision_function(vec.transform(o["combined"])) for o in others]


def tfidf_baseline(pool, test):
    """Fitted on the whole training pool; binary decision at p = 0.5, dispositions at logit +-0.5."""
    (scores,) = tfidf_scores(pool, test)
    return scores, (scores >= 0).astype(int), dispositions(scores, 0.5, -0.5)


def training_pool(prepared, ds, experiment, test_ids):
    """The records the corresponding model was allowed to learn from."""
    year = prepared["year"]
    if experiment == "temporal":
        cutoff = json.loads((RUNS / ds / "time80_split.json").read_text())["cutoff_year"]
        pool = prepared[~(year >= cutoff)]
    elif experiment == "update 2025":
        pool = prepared[~(year >= 2025)]
    else:
        before = dataset_settings(ds)["development_before"]
        dev = prepared if before is None else prepared[~(year >= before)]
        pool = dev[~dev["record_id"].isin(test_ids)]
    return pool


def read_predictions(path):
    return pd.read_excel(path) if path.suffix == ".xlsx" else pd.read_csv(path)


def collect():
    rows = []
    for ds_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        ds = ds_dir.name
        prepared = None
        runs = [(ds_dir / folder / "results" / "temporal_update" / "predictions.xlsx", test, variant, None)
                for folder, test, variant in SOURCES]
        runs += [(p, "holdout", "adaptive DAF", int(p.parent.name.replace("seed", "")))
                 for p in sorted((ds_dir / "adaptive" / "holdout" / "results" / "stage6").glob("seed*/predictions.csv"))]
        baseline_done = set()
        for path, test, variant, seed in runs:
            if not path.exists():
                continue
            pred = read_predictions(path)
            labels = pred["label"].to_numpy()
            if labels.sum() == 0 or labels.sum() == len(labels):
                continue
            meta = json.loads((path.parent / "metrics.json").read_text(encoding="utf-8"))
            train_inc = meta.get("training", {}).get("train_included")
            row = dict(dataset=ds, test=test, variant=variant, seed=seed, train_included=train_inc,
                       **evaluate(pred["logit"], labels, pred["predicted"], pred["disposition"]))
            rows.append(row)
            if (test, seed) in baseline_done:
                continue
            baseline_done.add((test, seed))
            if prepared is None:
                prepared = load_prepared(ds)
            test_df = prepared[prepared["record_id"].isin(pred["record_id"])]
            pool = training_pool(prepared, ds, test, set(pred["record_id"])).reset_index(drop=True)
            scores, predicted, disp = tfidf_baseline(pool, test_df)
            rows.append(dict(dataset=ds, test=test, variant="TF-IDF + LR baseline", seed=seed,
                             train_included=int(pool["label"].sum()),
                             **evaluate(scores, test_df["label"].to_numpy(), predicted, disp)))
        print(f"{ds}: {sum(r['dataset'] == ds for r in rows)} result rows", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- statistics

def paired(per_dataset, test, a, b, metric):
    wide = per_dataset[per_dataset["test"] == test].pivot(index="dataset", columns="variant", values=metric)
    wide = wide[[a, b]].dropna()
    diff = wide[a] - wide[b]
    if len(wide) < 5 or np.allclose(diff, 0):
        return None
    res = wilcoxon(wide[a], wide[b])
    nonzero = diff[diff != 0]
    ranks = nonzero.abs().rank()
    r_rb = (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum()
    boot = [diff.iloc[RNG.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(test=test, comparison=f"{a} vs {b}", metric=metric, n_datasets=len(wide),
                mean_difference=diff.mean(), ci_lo=lo, ci_hi=hi, median_difference=diff.median(),
                wins=int((diff > 0).sum()), losses=int((diff < 0).sum()), ties=int((diff == 0).sum()),
                wilcoxon_W=res.statistic, p_value=res.pvalue, rank_biserial=r_rb)


def pooled(per_run, test, variant, cochrane_only=True):
    """
    Cluster bootstrap over reviews. Micro-averaged: Included recall (found / Included), Excluded
    recall, HITL Included retained and Excluded auto-excluded. Macro-averaged: AUC and WSS@95.
    """
    d = per_run[(per_run["test"] == test) & (per_run["variant"] == variant)].copy()
    if cochrane_only:
        d = d[d["dataset"].str.startswith("CD")]
    d["retained_n"] = d["hitl_included_retained"] * d["test_included"]
    d["auto_n"] = d["hitl_excluded_auto"] * d["test_excluded"]
    d = d.groupby("dataset").agg(found=("found", "sum"), inc=("test_included", "sum"),
                                 exc_ok=("excluded_correct", "sum"), exc=("test_excluded", "sum"),
                                 retained=("retained_n", "sum"), auto=("auto_n", "sum"),
                                 auc=("auc", "mean"), wss95=("wss95", "mean"))
    if d.empty:
        return None

    def measures(s):
        return dict(recall=s["found"].sum() / s["inc"].sum(), excluded_recall=s["exc_ok"].sum() / s["exc"].sum(),
                    hitl_retained=s["retained"].sum() / s["inc"].sum(), hitl_auto_excluded=s["auto"].sum() / s["exc"].sum(),
                    mean_auc=s["auc"].mean(), mean_wss95=s["wss95"].mean())

    boot = pd.DataFrame([measures(d.iloc[RNG.integers(0, len(d), len(d))]) for _ in range(5000)])
    out = dict(test=test, variant=variant, reviews=len(d), found=int(d["found"].sum()), included=int(d["inc"].sum()))
    for key, value in measures(d).items():
        lo, hi = np.percentile(boot[key], [2.5, 97.5])
        out[key] = f"{value:.3f} [{lo:.3f}, {hi:.3f}]"
    return out


def included_plot(per_dataset, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    lines = []
    for ax, metric, label in zip(axes, ["auc", "wss95"], ["ROC-AUC", "WSS@95"]):
        for test, marker, color in [("temporal", "o", "#1f77b4"), ("holdout", "s", "#d62728")]:
            d = per_dataset[(per_dataset["test"] == test) & (per_dataset["variant"] == "adaptive DAF")]
            d = d.dropna(subset=["train_included", metric])
            if len(d) < 3:
                continue
            rho, p = spearmanr(d["train_included"], d[metric])
            ax.scatter(d["train_included"], d[metric], marker=marker, color=color, alpha=0.75,
                       label=f"{test} (Spearman rho = {rho:.2f}, p = {p:.3f})")
            for _, r in d[~d["dataset"].str.startswith("CD")].iterrows():
                ax.annotate(r["dataset"], (r["train_included"], r[metric]), fontsize=8,
                            xytext=(4, 4), textcoords="offset points")
            lines.append(dict(test=test, metric=label, n=len(d), spearman_rho=rho, p_value=p))
        ax.set_xscale("log")
        ax.set_xlabel("Included records available for training (log scale)")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Adaptive DAF model: performance vs number of Included training records")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    return pd.DataFrame(lines)


def md(df, floatfmt=3):
    if df is None or len(df) == 0:
        return "_no data_"
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    OUT.mkdir(exist_ok=True)
    per_run = collect()
    per_run.to_csv(OUT / "per_run.csv", index=False)

    # one value per dataset, test and variant (holdout seeds averaged)
    per_dataset = (per_run.groupby(["dataset", "test", "variant"], as_index=False)
                   .agg(runs=("auc", "size"), train_included=("train_included", "mean"),
                        test_included=("test_included", "mean"), found=("found", "mean"),
                        recall_included=("recall_included", "mean"), recall_excluded=("recall_excluded", "mean"),
                        hitl_included_retained=("hitl_included_retained", "mean"),
                        hitl_excluded_auto=("hitl_excluded_auto", "mean"), hitl_to_review=("hitl_to_review", "mean"),
                        auc=("auc", "mean"), avg_precision=("avg_precision", "mean"),
                        wss95=("wss95", "mean"), wss100=("wss100", "mean")))
    per_dataset.to_csv(OUT / "per_dataset.csv", index=False)

    metrics_compared = ("recall_included", "recall_excluded", "hitl_included_retained", "hitl_excluded_auto",
                        "auc", "wss95")
    comparisons = [
        (("temporal", "adaptive DAF", "adaptive no DAF"), metrics_compared),
        (("temporal", "adaptive DAF", "TF-IDF + LR baseline"), metrics_compared),
        (("holdout", "adaptive DAF", "TF-IDF + LR baseline"), metrics_compared),
    ]
    tests = pd.DataFrame([r for (test, a, b), metrics in comparisons for m in metrics
                          if (r := paired(per_dataset, test, a, b, m))])

    pools = pd.DataFrame([p for p in (pooled(per_run, t, v) for t in ("temporal", "holdout")
                                      for v in ("adaptive DAF", "adaptive no DAF", "TF-IDF + LR baseline"))
                          if p])
    trend = included_plot(per_dataset, OUT / "performance_vs_included.png")

    report = [
        "# Analyses", "",
        "## Pooled over the Cochrane reviews (value [cluster-bootstrap 95% CI over reviews])", "",
        "recall, excluded_recall: binary decision at each model's threshold. hitl_*: three-way dispositions "
        "(Included retained = auto-included + manual).", "",
        md(pools), "",
        "## Paired comparisons across datasets (Wilcoxon signed-rank; mean difference with bootstrap 95% CI)", "",
        "Positive difference = first model higher. rank_biserial = matched-pairs effect size.", "",
        md(tests), "",
        "## Performance vs Included training records (Spearman)", "",
        md(trend), "", "![](performance_vs_included.png)", "",
        "## Per dataset", "",
        md(per_dataset.sort_values(["test", "dataset", "variant"])), "",
    ]
    (OUT / "analysis_report.md").write_text("\n".join(report), encoding="utf-8")
    (OUT / "statistics.md").write_text("\n".join(report[:14]), encoding="utf-8")
    print("\n".join(report[:14]))


if __name__ == "__main__":
    main()
