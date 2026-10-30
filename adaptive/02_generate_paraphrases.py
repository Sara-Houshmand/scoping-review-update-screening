"""
Step 2 - T5 paraphrases of every Included record (paper Section 2.2).

    python 02_generate_paraphrases.py              # all Included records (resumes if interrupted)
    python 02_generate_paraphrases.py --limit 5    # first 5 only, to check quality

Writes outputs/paraphrases.xlsx with one row per paraphrase. Review the file, edit the title/abstract text if needed, and
set keep = 0 to drop a paraphrase. Training only uses rows with keep = 1, and only for records
in the training partition of each split.
"""
import argparse

import pandas as pd
from tqdm.auto import tqdm

import config as C
from screening import data, oversampling, training

COLUMNS = ["record_id", "paraphrase", "keep", "title", "abstract", "original_title", "note"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="only paraphrase the next N records")
    args = ap.parse_args()

    prepared = data.load_prepared(C.PREPARED_PATH)
    included = prepared[prepared["label"] == 1]
    existing = pd.read_excel(C.PARAPHRASE_PATH) if C.PARAPHRASE_PATH.exists() else pd.DataFrame(columns=COLUMNS)
    todo = included[~included["record_id"].isin(set(existing["record_id"]))]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(included)} Included records, {existing['record_id'].nunique()} already paraphrased, {len(todo)} to do")
    if todo.empty:
        return

    device = training.get_device()
    print(f"Loading {C.PARAPHRASE_MODEL} on {device} ...")
    paraphraser = oversampling.Paraphraser(
        C.PARAPHRASE_MODEL, device, prefix=C.PARAPHRASE_PREFIX, num_beams=C.PARAPHRASE_NUM_BEAMS,
        num_beam_groups=C.PARAPHRASE_BEAM_GROUPS, diversity_penalty=C.PARAPHRASE_DIVERSITY_PENALTY,
        max_length=C.PARAPHRASE_MAX_LEN, batch_size=C.PARAPHRASE_BATCH_SIZE,
    )
    training.seed_everything(C.BASE_SEED)

    rows = existing.reindex(columns=COLUMNS).to_dict("records") if len(existing) else []

    def save():
        data.save_excel(pd.DataFrame(rows, columns=COLUMNS), C.PARAPHRASE_PATH)

    records = todo[["record_id", "title", "abstract", "combined"]].itertuples(index=False)
    for n_done, rec in enumerate(tqdm(records, total=len(todo), desc="paraphrasing"), start=1):
        seen = {rec.combined.lower()}
        for k, (title, abstract) in enumerate(paraphraser.paraphrase_record(rec.title, rec.abstract, C.N_PARAPHRASES), 1):
            text = data.combine(title, abstract).lower()
            duplicate = text in seen
            seen.add(text)
            rows.append(dict(record_id=rec.record_id, paraphrase=k, keep=0 if duplicate else 1,
                             title=title, abstract=abstract, original_title=rec.title,
                             note="identical to the original or another paraphrase" if duplicate else ""))
        if n_done % 20 == 0:
            save()
    save()
    print(f"Saved {C.PARAPHRASE_PATH} - review it and set keep = 0 for paraphrases that change the meaning.")


if __name__ == "__main__":
    main()
