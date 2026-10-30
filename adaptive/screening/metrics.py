"""Screening metrics (paper Section 2.7) and human-in-the-loop dispositions (Section 2.8)."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score

INCLUDED, MANUAL, EXCLUDED = "Included", "Manual Screening Required", "Excluded"


def screening_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    return {
        "n": len(y_true),
        "n_included": tp + fn,
        "n_excluded": tn + fp,
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "recall_included": tp / (tp + fn) if tp + fn else float("nan"),
        "recall_excluded": tn / (tn + fp) if tn + fp else float("nan"),
        "precision_included": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1_included": float(f1_score(y_true, y_pred, zero_division=0)),
        "flagged_for_screening": tp + fp,
    }


def dispositions(logits, include_at, exclude_at):
    logits = np.asarray(logits)
    return np.where(logits >= include_at, INCLUDED, np.where(logits <= exclude_at, EXCLUDED, MANUAL))


def hitl_summary(y_true, disp):
    y = np.asarray(y_true)
    d = np.asarray(disp)
    inc, exc = y == 1, y == 0
    s = {
        "included_auto_included": int((inc & (d == INCLUDED)).sum()),
        "included_manual": int((inc & (d == MANUAL)).sum()),
        "included_auto_excluded": int((inc & (d == EXCLUDED)).sum()),     # missed studies
        "excluded_auto_excluded": int((exc & (d == EXCLUDED)).sum()),
        "excluded_manual": int((exc & (d == MANUAL)).sum()),
        "excluded_auto_included": int((exc & (d == INCLUDED)).sum()),
    }
    s["included_retained_pct"] = 100 * (s["included_auto_included"] + s["included_manual"]) / max(1, inc.sum())
    s["excluded_auto_excluded_pct"] = 100 * s["excluded_auto_excluded"] / max(1, exc.sum())
    return s


def disposition_table(y_true, disp):
    """Expert decision x app disposition."""
    truth = pd.Series(np.where(np.asarray(y_true) == 1, INCLUDED, EXCLUDED), name="Expert assessment")
    tab = pd.crosstab(truth, pd.Series(np.asarray(disp), name="App disposition"))
    tab = tab.reindex(index=[INCLUDED, EXCLUDED], columns=[INCLUDED, MANUAL, EXCLUDED], fill_value=0)
    tab.loc["Total"] = tab.sum()
    return tab


def format_summary(m):
    return "\n".join([
        f"  Included: {m['n_included']} | TP={m['TP']} FN={m['FN']} | recall={m['recall_included']:.4f}",
        f"  Excluded: {m['n_excluded']} | TN={m['TN']} FP={m['FP']} | recall={m['recall_excluded']:.4f}",
        f"  Precision (Included)={m['precision_included']:.4f}  F1={m['f1_included']:.4f}  "
        f"flagged for screening (TP+FP)={m['flagged_for_screening']}",
    ])


def format_hitl(h):
    return "\n".join([
        f"  Included -> auto-included {h['included_auto_included']}, manual {h['included_manual']}, "
        f"auto-excluded (missed) {h['included_auto_excluded']}  [retained {h['included_retained_pct']:.1f}%]",
        f"  Excluded -> auto-excluded {h['excluded_auto_excluded']}, manual {h['excluded_manual']}, "
        f"auto-included {h['excluded_auto_included']}  [auto-excluded {h['excluded_auto_excluded_pct']:.1f}%]",
    ])
