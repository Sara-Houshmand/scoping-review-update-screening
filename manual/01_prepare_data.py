"""
Step 1 - clean the screening export and build the Included/Excluded label.

    python 01_prepare_data.py               # records without an abstract are dropped
    python 01_prepare_data.py --title-only  # keep them and classify on the title

Writes outputs/prepared.xlsx.
"""
import argparse

import config as C
from screening import data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--title-only", action="store_true", help="keep records without an abstract (overrides ALLOW_TITLE_ONLY)")
    args = ap.parse_args()

    raw = data.read_table(C.DATA_PATH, C.SHEET_NAME)
    prepared, report = data.prepare(
        raw,
        title_col=C.TITLE_COL, abstract_col=C.ABSTRACT_COL, year_col=C.YEAR_COL,
        title_screen_col=C.TITLE_SCREEN_COL, abstract_screen_col=C.ABSTRACT_SCREEN_COL,
        label_stage=C.LABEL_STAGE, positive_values=C.POSITIVE_VALUES,
        placeholders=C.ABSTRACT_PLACEHOLDERS, allow_title_only=C.ALLOW_TITLE_ONLY or args.title_only,
    )
    data.save_excel(prepared, C.PREPARED_PATH)

    print(f"Source: {C.DATA_PATH.name}  (label = passed {C.LABEL_STAGE} screening)")
    for key, value in report.items():
        print(f"  {key:30s} {value}")
    ratio = report["excluded"] / max(1, report["included"])
    print(f"  Excluded per Included          {ratio:.1f}")

    if C.UPDATE_FROM_YEAR is not None:
        dev, update = data.split_by_year(prepared, C.UPDATE_FROM_YEAR)
        print(f"\nDevelopment set (< {C.UPDATE_FROM_YEAR}): {len(dev)} records, {int(dev['label'].sum())} Included")
        print(f"Temporal update set (>= {C.UPDATE_FROM_YEAR}): {len(update)} records, {int(update['label'].sum())} Included")
    print(f"\nSaved {C.PREPARED_PATH}")


if __name__ == "__main__":
    main()
