"""Load a screening export and turn it into one clean, labelled table."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

# characters openpyxl refuses to write
_ILLEGAL_XLSX = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def norm_name(name):
    return re.sub(r"\s+", " ", str(name)).strip().lower()


def find_column(df, name):
    """Column lookup that ignores case and extra whitespace/newlines in headers."""
    wanted = norm_name(name)
    for col in df.columns:
        if norm_name(col) == wanted:
            return col
    raise KeyError(f"Column '{name}' not found. Columns in the file: {list(df.columns)}")


def clean_text(value, placeholders=frozenset()):
    if pd.isna(value):
        return ""
    text = re.sub(r"\s+", " ", _ILLEGAL_XLSX.sub(" ", str(value))).strip()
    return "" if text.lower() in placeholders else text


def combine(title, abstract):
    """Title + abstract: the text both the classifier and the app see."""
    return f"{title} {abstract}".strip()


def is_positive(value, positive_values):
    text = clean_text(value).lower()
    if text in positive_values:
        return True
    try:
        return float(text) == 1.0
    except ValueError:
        return False


def read_table(path, sheet_name=0):
    path = str(path)
    if path.lower().endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path, sheet_name=sheet_name)


def _title_key(title):
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def prepare(df, *, title_col, abstract_col, year_col, title_screen_col, abstract_screen_col,
            label_stage, positive_values, placeholders, allow_title_only):
    """
    Returns (prepared, report).

    `prepared` has record_id (row position in the source file), title, abstract, combined,
    year and label (1 = Included) followed by the remaining source columns. Duplicate titles
    are collapsed (keeping an Included copy if there is one) and, unless allow_title_only,
    records without an abstract are dropped as in the paper.
    """
    tcol, acol = find_column(df, title_col), find_column(df, abstract_col)
    ts_col, as_col = find_column(df, title_screen_col), find_column(df, abstract_screen_col)

    out = pd.DataFrame({
        "record_id": np.arange(len(df)),
        "title": df[tcol].map(clean_text).to_numpy(),
        "abstract": df[acol].map(lambda v: clean_text(v, placeholders)).to_numpy(),
        "year": pd.to_numeric(df[find_column(df, year_col)], errors="coerce").to_numpy() if year_col else np.nan,
    })
    title_yes = df[ts_col].map(lambda v: is_positive(v, positive_values)).to_numpy(dtype=bool)
    abstract_yes = df[as_col].map(lambda v: is_positive(v, positive_values)).to_numpy(dtype=bool)
    if label_stage == "abstract":
        out["label"] = abstract_yes.astype(int)
    elif label_stage == "title":
        out["label"] = title_yes.astype(int)
    else:
        raise ValueError("label_stage must be 'abstract' or 'title'")

    report = {
        "records_in_file": len(df),
        "passed_title_screening": int(title_yes.sum()),
        "passed_abstract_screening": int(abstract_yes.sum()),
        "abstract_yes_but_title_no": int((abstract_yes & ~title_yes).sum()),
    }

    rest = df.drop(columns=[tcol, acol])
    out = pd.concat([out, rest.reset_index(drop=True)], axis=1)

    empty = (out["title"] == "") & (out["abstract"] == "")
    report["dropped_empty"] = int(empty.sum())
    out = out[~empty]

    # duplicate titles: keep an Included copy first, then one with an abstract
    out = out.assign(_key=out["title"].map(_title_key), _has_abs=out["abstract"] != "")
    out = out.sort_values(["_key", "label", "_has_abs", "record_id"], ascending=[True, False, False, True])
    dup = out.duplicated("_key", keep="first") & (out["_key"] != "")
    report["dropped_duplicate_titles"] = int(dup.sum())
    out = out[~dup].drop(columns=["_key", "_has_abs"]).sort_values("record_id")

    missing = out["abstract"] == ""
    report["missing_abstract_included"] = int((missing & (out["label"] == 1)).sum())
    report["missing_abstract_excluded"] = int((missing & (out["label"] == 0)).sum())
    if not allow_title_only:
        out = out[~missing]
    report["dropped_missing_abstract"] = 0 if allow_title_only else int(missing.sum())

    out = out.assign(combined=[combine(t, a) for t, a in zip(out["title"], out["abstract"])])
    front = ["record_id", "title", "abstract", "combined", "year", "label"]
    out = out[front + [c for c in out.columns if c not in front]].reset_index(drop=True)

    report["records_kept"] = len(out)
    report["included"] = int((out["label"] == 1).sum())
    report["excluded"] = int((out["label"] == 0).sum())
    if report["included"] == 0 or report["excluded"] == 0:
        raise ValueError(
            "No usable Included/Excluded records left. If every abstract is empty or a placeholder "
            "(the current export has 'www'), fill in the Abstract column, or set ALLOW_TITLE_ONLY = True "
            "in config.py (or pass --title-only) for a title-only dry run.\n"
            f"Report so far: {report}"
        )
    return out, report


def split_by_year(df, from_year):
    """Development records (published before from_year, or undated) and the temporal update set."""
    if from_year is None:
        return df.reset_index(drop=True), df.iloc[0:0]
    newer = df["year"] >= from_year
    return df[~newer].reset_index(drop=True), df[newer].reset_index(drop=True)


def save_excel(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for col in df.columns[df.dtypes == object]:
        df[col] = df[col].map(lambda v: _ILLEGAL_XLSX.sub(" ", v) if isinstance(v, str) else v)
    df.to_excel(path, index=False)


def load_prepared(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run 01_prepare_data.py first.")
    df = pd.read_excel(path)
    for col in ("title", "abstract", "combined"):
        df[col] = df[col].fillna("").astype(str)
    df["record_id"] = df["record_id"].astype(int)
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)
