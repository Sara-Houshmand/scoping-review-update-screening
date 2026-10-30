"""
Step 3 - holdout evaluation with adaptive hyperparameters: every stage x every stratified split seed.

    python 03_run_experiments.py                       # stages 1-6, 5 seeds
    python 03_run_experiments.py --stages 4 6 --seeds 1
    python 03_run_experiments.py --smoke               # tiny BERT on 300 records: checks the pipeline in minutes

Each run: stratified 50/50 split -> 15% of the training partition held back for validation ->
adaptive clustering and undersampling of the Excluded training records -> oversampling of the
Included training records -> training with the best validation epoch kept -> thresholds set on
the validation split -> evaluation on the held-out set (original records only). Finished runs
are skipped on re-run (--force re-runs them).

Writes outputs/results/stage<N>/seed<S>/{metrics.json, predictions.csv} (metrics.json lists every
adapted value under training.hyperparameters) and outputs/results/table1.{csv,md}.
"""
import argparse

from transformers import AutoTokenizer

import config as C
from screening import metrics, pipeline, training


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", type=int, nargs="+", default=sorted(C.STAGES), choices=sorted(C.ALL_STAGES))
    ap.add_argument("--seeds", type=int, default=C.N_SEEDS, help="number of split draws (seeds 42, 43, ...)")
    ap.add_argument("--smoke", action="store_true", help="tiny BERT, short sequences, 2 epochs, 300 records")
    ap.add_argument("--force", action="store_true", help="re-run finished runs")
    ap.add_argument("--max-len", type=int, default=None, help="fix the sequence length instead of deriving it")
    args = ap.parse_args()

    settings = pipeline.run_settings(C, args.smoke)
    results_dir = C.SMOKE_DIR / "results" if args.smoke else C.RESULTS_DIR
    device = training.get_device()

    dev, _, X = pipeline.load_data(C, C.UPDATE_FROM_YEAR, args.smoke)
    print(f"Development records: {len(dev)} ({int(dev['label'].sum())} Included)")
    tokenizer = AutoTokenizer.from_pretrained(settings["tokenizer_name"])
    pipeline.resolve_max_len(settings, tokenizer, dev["combined"], args.max_len)
    print(f"Device: {device} | BERT: {settings['bert_name']} | max_len {settings['max_len']} | "
          f"up to {settings['epochs']} epochs | batch {settings['batch_size']}")
    tokenized = training.tokenize(tokenizer, dev["combined"], settings["max_len"])
    needs_paraphrases = any(C.ALL_STAGES[s]["oversampler"] == "paraphrase" for s in args.stages)
    paraphrases = pipeline.load_paraphrases(C, needs_paraphrases, args.smoke)

    seeds = [C.BASE_SEED + i for i in range(args.seeds)]
    for s in args.stages:
        stage = C.ALL_STAGES[s]
        for seed in seeds:
            out_dir = results_dir / f"stage{s}" / f"seed{seed}"
            if (out_dir / "metrics.json").exists() and not args.force:
                print(f"[stage {stage['name']} | seed {seed}] done already - skipping")
                continue
            print(f"\n[stage {stage['name']} | seed {seed}] {pipeline.classifier_name(stage)}, "
                  f"{stage['undersampler']} undersampling, {stage['oversampler']} oversampling")
            m = pipeline.run_split(dev, X, tokenized, stage, C, seed, settings, tokenizer, paraphrases, device, out_dir)
            print(metrics.format_summary(m))
            print(metrics.format_hitl(m["hitl"]))

    table = pipeline.summarize(results_dir, C.ALL_STAGES)
    if table.empty:
        return
    results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / "table1.csv", index=False)
    (results_dir / "table1.md").write_text(pipeline.markdown_table(table), encoding="utf-8")
    print("\nHoldout results (mean ± SD over split seeds)\n")
    print(pipeline.markdown_table(table))
    print(f"\nSaved {results_dir / 'table1.csv'}")


if __name__ == "__main__":
    main()
