"""Per-dataset cutoff year for the temporal 80/20 test."""
import numpy as np


def time80_cutoff(years, labels, test_share=0.20):
    """
    Cutoff year Y: records published in or after Y (about the newest 20% of the dataset) form the
    test set, everything earlier (and undated records) the training set. Y is the year whose
    test share is closest to `test_share` among years that leave at least one Included record on
    each side. Returns a dict describing the split, or None if no year qualifies.
    """
    years = np.asarray(years, dtype=float)
    labels = np.asarray(labels)
    dated = ~np.isnan(years)
    best = None
    for y in np.unique(years[dated]):
        test = dated & (years >= y)
        if labels[test].sum() < 1 or labels[~test].sum() < 1:
            continue
        gap = abs(test.mean() - test_share)
        if best is None or gap < best[0]:
            best = (gap, y, test)
    if best is None:
        return None
    _, y, test = best
    lo, hi = np.nanmin(years), np.nanmax(years)
    return dict(
        cutoff_year=int(y), year_min=int(lo), year_max=int(hi),
        span_80pct_year=int(np.floor(lo + 0.8 * (hi - lo))),
        train_records=int((~test).sum()), train_included=int(labels[~test].sum()),
        test_records=int(test.sum()), test_included=int(labels[test].sum()),
        test_share=round(float(test.mean()), 3),
    )
