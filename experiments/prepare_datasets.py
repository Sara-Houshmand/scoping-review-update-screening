"""
Convert every evaluation dataset into the column layout the screening packages read:
Title, Abstract, Publication Year, Screening Title, Screening Abstract (Yes / NO).

    python prepare_datasets.py
    python prepare_datasets.py --park-historical <xlsx> --park-update <xlsx> --cochrane-dir <folder>

  park      national-park accessibility review: historical records + the 65-record Scopus
            update set with its expert labels (Included / Likely Included = Included).
            Update records get Publication Year 2025; historical dates after 2024 are treated
            as unknown, so a cutoff of 2025 isolates the update set.
  CD......  22 Cochrane reviews: "[TIT] ... [ABS] ..." split into title and abstract,
            `included` -> label.

Writes experiments/data/{park.xlsx, cochrane/CD*.csv} and data/summary.csv.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw"
OUT = HERE / "data"

COLUMNS = ["Title", "Abstract", "Publication Year", "Screening Title", "Screening Abstract"]


def yes_no(flags):
    return pd.Series(flags).map(lambda v: "Yes" if v else "NO").to_numpy()


def park(historical, update):
    hist = pd.read_excel(historical)
    inc_hist = pd.to_numeric(hist["Label- relate to park accessibility"], errors="coerce") == 1
    years = pd.to_numeric(hist["Date"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    years = years.where(years <= 2024)
    upd = pd.read_excel(update, sheet_name="unsorted ")
    inc_upd = upd["Actual Label"].astype(str).str.strip().isin(["Included", "Likely Included"])
    out = pd.concat([
        pd.DataFrame({"Title": hist["Title"], "Abstract": hist["Abstract"], "Publication Year": years,
                      "Screening Title": yes_no(inc_hist), "Screening Abstract": yes_no(inc_hist), "Set": "historical"}),
        pd.DataFrame({"Title": upd["Title"], "Abstract": upd["Abstract"], "Publication Year": 2025,
                      "Screening Title": yes_no(inc_upd), "Screening Abstract": yes_no(inc_upd), "Set": "update 2025"}),
    ], ignore_index=True)
    out.to_excel(OUT / "park.xlsx", index=False)
    return out, pd.concat([inc_hist, inc_upd], ignore_index=True)


def cochrane(path):
    df = pd.read_csv(path)
    parts = df["Title_Abstract"].fillna("").astype(str).str.extract(r"\[TIT\](.*?)(?:\[ABS\](.*))?$", flags=re.S)
    inc = df["included"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])
    out = pd.DataFrame({
        "Title": parts[0].fillna("").str.strip(),
        "Abstract": parts[1].fillna("").str.strip(),
        "Publication Year": pd.to_numeric(df["Publication Year"], errors="coerce"),
        "Screening Title": yes_no(inc),
        "Screening Abstract": yes_no(inc),
    })
    name = path.stem.replace("_data_cleaned", "")
    out.to_csv(OUT / "cochrane" / f"{name}.csv", index=False)
    return name, out, inc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--park-historical", type=Path, default=RAW / "park_historical.xlsx")
    ap.add_argument("--park-update", type=Path, default=RAW / "park_update_2025.xlsx")
    ap.add_argument("--cochrane-dir", type=Path, default=RAW / "cochrane")
    args = ap.parse_args()

    (OUT / "cochrane").mkdir(parents=True, exist_ok=True)
    rows = []
    df, inc = park(args.park_historical, args.park_update)
    rows.append(dict(dataset="park", records=len(df), included=int(inc.sum()),
                     with_abstract=int((df["Abstract"].fillna("").astype(str).str.len() > 100).sum())))
    for path in sorted(args.cochrane_dir.rglob("*.csv")):
        name, df, inc = cochrane(path)
        rows.append(dict(dataset=name, records=len(df), included=int(inc.sum()),
                         with_abstract=int((df["Abstract"].str.len() > 100).sum())))
    summary = pd.DataFrame(rows)
    summary["pct_included"] = (100 * summary["included"] / summary["records"]).round(2)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
