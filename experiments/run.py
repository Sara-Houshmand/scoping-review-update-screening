"""
Run a step of either screening package on any prepared dataset.

    python run.py --version adaptive --dataset park 01_prepare_data.py
    python run.py --version adaptive --dataset park 03_run_experiments.py --stages 6 --seeds 5
    python run.py --version adaptive --dataset CD013295 --experiment time80 04_train_final_model.py
    python run.py --version manual --dataset park --experiment time80 04_train_final_model.py

--version     adaptive  ../adaptive  (data-driven hyperparameters)
              manual    ../manual    (manually configured hyperparameters)
--experiment  holdout       stratified 50/50 splits of the development records (03)
                            (park: historical records; Cochrane: all records)
              paper_update  park only: train on the historical records, screen the 2025
                            update set (04)
              time80        temporal test (04): the newest ~20% of records by publication year
                            form the test set; the cutoff year is found per dataset (splits.py)
              An experiment name may carry a suffix naming a variant (time80_nodaf, time80_s8, ...).

The package's config module is loaded and its data/output settings are pointed at the dataset;
everything after the script name is passed to the script. Prepared data, GloVe vectors and
paraphrases are shared by both versions (runs/<dataset>/); results are kept per version and
experiment (runs/<dataset>/<version>/<experiment>/).
"""
import argparse
import json
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PACKAGES = {
    "manual": BASE / "manual",
    "adaptive": BASE / "adaptive",
}
DATA = HERE / "data"
RUNS = HERE / "runs"


def dataset_settings(name):
    if name == "park":
        return dict(path=DATA / "park.xlsx", development_before=2025)
    path = DATA / "cochrane" / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"Unknown dataset '{name}' (park or a CD... review in {path.parent})")
    return dict(path=path, development_before=None)


def time80_split(shared):
    """Cutoff for the temporal 80/20 test, computed once from the prepared records and cached."""
    cache = shared / "time80_split.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    import pandas as pd

    sys.path.insert(0, str(HERE))
    from splits import time80_cutoff

    prepared = pd.read_excel(shared / "prepared.xlsx", usecols=["year", "label"])
    split = time80_cutoff(prepared["year"], prepared["label"])
    if split is None:
        raise SystemExit("No publication year leaves Included records on both sides of a temporal split.")
    cache.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=sorted(PACKAGES), required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--experiment", default="holdout",
                    help="holdout, paper_update or time80, optionally with a suffix naming a variant "
                         "(time80_nodaf, time80_s8, ...)")
    ap.add_argument("script")
    args, rest = ap.parse_known_args()
    if not args.experiment.startswith(("holdout", "paper_update", "time80")):
        raise SystemExit(f"Unknown experiment '{args.experiment}'")

    package = PACKAGES[args.version]
    ds = dataset_settings(args.dataset)
    shared = RUNS / args.dataset
    own = shared / args.version / args.experiment

    if args.experiment.startswith("time80"):
        split = time80_split(shared)
        update_from_year = split["cutoff_year"]
        print(f"Temporal 80/20 split: train < {update_from_year} ({split['train_records']} records, "
              f"{split['train_included']} Included), test >= {update_from_year} ({split['test_records']} records, "
              f"{split['test_included']} Included); years {split['year_min']}-{split['year_max']}")
    elif args.experiment.startswith("paper_update"):
        if args.dataset != "park":
            raise SystemExit("paper_update exists only for park")
        update_from_year = 2025
    else:
        update_from_year = ds["development_before"]

    sys.path.insert(0, str(package))
    os.chdir(package)
    import config as C

    C.DATA_PATH = ds["path"]
    C.UPDATE_FROM_YEAR = update_from_year
    C.OUTPUT_DIR = own
    C.PREPARED_PATH = shared / "prepared.xlsx"
    C.GLOVE_CACHE = shared / "glove_vectors.npz"
    C.PARAPHRASE_PATH = shared / "paraphrases.xlsx"
    C.RESULTS_DIR = own / "results"
    C.FIGURES_DIR = own / "figures"
    C.SMOKE_DIR = own / "smoke"
    C.APP_MODEL_DIR = own / "app_model"
    if args.experiment.startswith("holdout"):
        C.TRAIN_FRAC = 0.50        # stratified 50/50 holdout
    if args.version == "manual":
        C.KEEP_RATIO = 0.20        # 20% retention of Excluded training records
    own.mkdir(parents=True, exist_ok=True)

    sys.argv = [str(package / args.script)] + rest
    runpy.run_path(str(package / args.script), run_name="__main__")


if __name__ == "__main__":
    main()
