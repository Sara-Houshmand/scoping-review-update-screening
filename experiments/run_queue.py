"""
Run every experiment reported in the paper, in order. Safe to stop and restart: finished steps
are skipped.

    python run_queue.py                     # everything
    python run_queue.py --only park         # just these datasets
    python run_queue.py --phase A           # one or more phases

Phase A  park: prepare, paraphrase; temporal 80/20 test (adaptive, without DAF, manual
         configuration); 2025 update set; ablations on the temporal split (stage 7 random
         undersampling, 8 without oversampling, 9 without CNN, 10 without undersampling)
Phase B  22 Cochrane reviews, smallest first: prepare, paraphrase, temporal 80/20 test (adaptive
         and without DAF); manual configuration on CD013042
Phase C  holdout 50/50: park (5 seeds), Cochrane reviews (1 seed)

Each step's output goes to logs/<dataset>__<version>__<experiment>__<script>.log and progress to
logs/queue_status.txt. A failed step is logged and the queue moves on.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
RUNS = HERE / "runs"
ABLATION_STAGES = (7, 8, 9, 10)
MANUAL_COCHRANE = ("CD013042",)


def cochrane_by_size():
    summary = pd.read_csv(HERE / "data" / "summary.csv")
    return summary[summary["dataset"].str.startswith("CD")].sort_values("records")["dataset"].tolist()


def prepare(ds):
    yield ds, "adaptive", "holdout", "01_prepare_data.py", []
    yield ds, "adaptive", "holdout", "02_generate_paraphrases.py", []


def plan(phases):
    if "A" in phases:
        yield from prepare("park")
        yield "park", "adaptive", "time80", "04_train_final_model.py", []
        yield "park", "adaptive", "time80_nodaf", "04_train_final_model.py", ["--stage", "4"]
        yield "park", "manual", "time80", "04_train_final_model.py", []
        yield "park", "adaptive", "paper_update", "04_train_final_model.py", []
        yield "park", "adaptive", "paper_update_nodaf", "04_train_final_model.py", ["--stage", "4"]
        for n in ABLATION_STAGES:
            yield "park", "adaptive", f"time80_s{n}", "04_train_final_model.py", ["--stage", str(n)]
    if "B" in phases:
        cochrane = cochrane_by_size()
        for ds in cochrane:
            yield from prepare(ds)
            yield ds, "adaptive", "time80", "04_train_final_model.py", []
        for ds in cochrane:
            yield ds, "adaptive", "time80_nodaf", "04_train_final_model.py", ["--stage", "4"]
        for ds in MANUAL_COCHRANE:
            yield ds, "manual", "time80", "04_train_final_model.py", []
    if "C" in phases:
        yield "park", "adaptive", "holdout", "03_run_experiments.py", ["--stages", "6", "--seeds", "5"]
        for ds in cochrane_by_size():
            yield ds, "adaptive", "holdout", "03_run_experiments.py", ["--stages", "6", "--seeds", "1"]


def done(ds, version, experiment, script):
    shared = RUNS / ds
    if script.startswith("01"):
        return (shared / "prepared.xlsx").exists()
    if script.startswith("04"):
        return (shared / version / experiment / "results" / "temporal_update" / "metrics.json").exists()
    return False   # 02 and 03 skip finished work themselves


def status(line):
    LOGS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOGS / "queue_status.txt", "a", encoding="utf-8") as f:
        f.write(f"{stamp}  {line}\n")
    print(f"{stamp}  {line}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=None, help="restrict to these datasets")
    ap.add_argument("--phase", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    args = ap.parse_args()

    env = dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_SYMLINKS_WARNING="1", TQDM_MININTERVAL="60")
    steps = [s for s in plan(args.phase) if args.only is None or s[0] in args.only]
    status(f"queue start: {len(steps)} steps")
    for i, (ds, version, experiment, script, extra) in enumerate(steps, 1):
        name = f"{ds}__{version}__{experiment}__{script.split('_')[0]}"
        if done(ds, version, experiment, script):
            continue
        status(f"[{i}/{len(steps)}] start {name}")
        start = time.time()
        with open(LOGS / f"{name}.log", "a", encoding="utf-8") as log:
            code = subprocess.call(
                [sys.executable, str(HERE / "run.py"), "--version", version, "--dataset", ds,
                 "--experiment", experiment, script, *extra],
                stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(HERE),
            )
        minutes = (time.time() - start) / 60
        status(f"[{i}/{len(steps)}] {'done' if code == 0 else f'FAILED (exit {code})'} {name} in {minutes:.1f} min")
    status("queue finished")


if __name__ == "__main__":
    main()
