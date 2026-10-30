"""
Step 4 - train the final configuration (FINAL_STAGE, default stage 6) and export it for the app.

    python 04_train_final_model.py                         # temporal update test with UPDATE_FROM_YEAR
    python 04_train_final_model.py --update-from-year 2025
    python 04_train_final_model.py --update-from-year 0    # no temporal test: train on every record

The model is trained on the development records (published before the update year) minus a 15%
validation split, which picks the epoch and the app's auto-include / auto-exclude thresholds.
It is saved to app/model/ with those thresholds. The newer records form the temporal test set
(paper Section 2.7) and receive the app's three-way dispositions.
"""
import argparse

import numpy as np
from transformers import AutoTokenizer

import config as C
from screening import data, metrics, pipeline, training
from screening.training import take


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, default=C.FINAL_STAGE, choices=sorted(C.ALL_STAGES))
    ap.add_argument("--update-from-year", type=int, default=C.UPDATE_FROM_YEAR,
                    help="records from this year on form the temporal update set (0 = none)")
    ap.add_argument("--smoke", action="store_true", help="tiny BERT on a few hundred records")
    ap.add_argument("--max-len", type=int, default=None, help="fix the sequence length instead of deriving it")
    args = ap.parse_args()

    year = args.update_from_year or None
    stage = C.ALL_STAGES[args.stage]
    settings = pipeline.run_settings(C, args.smoke)
    out_root = C.SMOKE_DIR if args.smoke else C.OUTPUT_DIR
    model_dir = C.SMOKE_DIR / "app_model" if args.smoke else C.APP_MODEL_DIR
    device = training.get_device()

    dev, update, X = pipeline.load_data(C, year, args.smoke)
    print(f"Stage {stage['name']} on {device}")
    print(f"Development records{f' (< {year})' if year else ''}: {len(dev)} ({int(dev['label'].sum())} Included)")
    tokenizer = AutoTokenizer.from_pretrained(settings["tokenizer_name"])
    pipeline.resolve_max_len(settings, tokenizer, dev["combined"], args.max_len)
    paraphrases = pipeline.load_paraphrases(C, stage["oversampler"] == "paraphrase", args.smoke)

    labels = dev["label"].to_numpy()
    ids, mask = training.tokenize(tokenizer, dev["combined"], settings["max_len"])
    fit, val = pipeline.validation_split(labels, np.arange(len(dev)), C, C.BASE_SEED)
    val_arg = None if val is None else ((take(ids, val), take(mask, val)), labels[val])
    model, info, thresholds = pipeline.train_stage(
        dev.iloc[fit].reset_index(drop=True), X[fit], (take(ids, fit), take(mask, fit)), stage, C, C.BASE_SEED,
        settings, tokenizer, paraphrases, device, val=val_arg,
    )
    trained_on = f"{len(fit)} records" + (f" published before {year}" if year else "")
    pipeline.save_app_model(model, tokenizer, stage, C, settings, thresholds, model_dir, trained_on,
                            info["hyperparameters"])
    print(f"Saved app model to {model_dir}")

    if update.empty:
        return
    print(f"\nTemporal update set (>= {year}): {len(update)} records ({int(update['label'].sum())} Included)")
    m, preds = pipeline.evaluate(model, update, training.tokenize(tokenizer, update["combined"], settings["max_len"]),
                                 thresholds, device)
    table = metrics.disposition_table(update["label"], preds["disposition"])
    out_dir = out_root / "results" / "temporal_update"
    data.save_excel(preds, out_dir / "predictions.xlsx")
    table.to_csv(out_dir / "table2.csv")
    pipeline.write_json(out_dir / "metrics.json", dict(stage=stage, update_from_year=year, settings=settings,
                                                       metrics=m, training=info))

    print("\nExpert assessment vs app disposition")
    print(table.to_string())
    print("\nHuman-in-the-loop")
    print(metrics.format_hitl(m["hitl"]))
    print(f"\nBinary decision at logit >= {thresholds['decision']:.3f}")
    print(metrics.format_summary(m))
    print(f"\nSaved {out_dir}")


if __name__ == "__main__":
    main()
