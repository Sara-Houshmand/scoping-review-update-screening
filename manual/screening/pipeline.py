"""
One training run = split -> undersample Excluded -> oversample Included -> train -> evaluate.

Follows the protocol of paper Section 2.6: the stratified split happens first, all resampling
is restricted to the training partition, and the held-out set contains only original records.
Used by 03_run_experiments.py (holdout), 04_train_final_model.py (app model + temporal test) and
05_plot_clusters.py (Figure 3).
"""
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from . import data, embeddings, losses, metrics, models, oversampling, training, undersampling
from .training import take

UNDERSAMPLER_NAMES = {"kmeans": "K-means clustering", "spectral": "Spectral clustering"}
OVERSAMPLER_NAMES = {
    "none": "Without oversampling",
    "paraphrase": "With context-aware T5-based paraphrase oversampling",
    "smote": "With SMOTE oversampling",
}


def classifier_name(stage):
    loss = "DAF loss" if stage["loss"] == "daf" else "FL"
    return f"{loss}-based {'BERT-CNN' if stage['model'] == 'bert_cnn' else 'BERT'}"


def run_settings(cfg, smoke=False):
    """Model/training sizes; --smoke swaps in a tiny BERT and short sequences."""
    settings = dict(bert_name=cfg.BERT_NAME, tokenizer_name=cfg.BERT_NAME, max_len=cfg.MAX_LEN,
                    epochs=cfg.EPOCHS, batch_size=cfg.BATCH_SIZE)
    if smoke:
        settings.update(cfg.SMOKE)
    return settings


def write_json(path, obj):
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        return str(o)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=default), encoding="utf-8")


# ---------------------------------------------------------------- data

def load_data(cfg, update_from_year, smoke=False, log=print):
    """
    Prepared records split into development and temporal-update sets, plus the GloVe vectors of
    the development records (row-aligned). GloVe vectors are computed once for every record.
    """
    prepared = data.load_prepared(cfg.PREPARED_PATH)
    X_all = embeddings.glove_vectors(prepared, cfg.GLOVE_CACHE, cfg.GLOVE_MODEL, cfg.EMB_DIM, log)
    prepared["_row"] = np.arange(len(prepared))
    dev, update = data.split_by_year(prepared, update_from_year)
    if smoke and len(dev) > cfg.SMOKE_RECORDS:
        dev, _ = train_test_split(dev, train_size=cfg.SMOKE_RECORDS, stratify=dev["label"],
                                  random_state=cfg.BASE_SEED)
        dev = dev.sort_values("record_id").reset_index(drop=True)
        update = update.sample(n=min(100, len(update)), random_state=cfg.BASE_SEED).reset_index(drop=True)
    X_dev = X_all[dev["_row"].to_numpy()]
    return dev.drop(columns="_row"), update.drop(columns="_row"), X_dev


def load_paraphrases(cfg, required, smoke=False, log=print):
    """Reviewed paraphrases (rows with keep = 1); title/abstract edits made in the file are used."""
    path = Path(cfg.PARAPHRASE_PATH)
    if not path.exists():
        if required and not smoke:
            raise FileNotFoundError(f"{path} not found - run 02_generate_paraphrases.py first.")
        return None
    para = pd.read_excel(path)
    if "keep" not in para.columns:
        para["keep"] = 1
    para["keep"] = pd.to_numeric(para["keep"], errors="coerce").fillna(1).astype(int)
    para["combined"] = [data.combine(data.clean_text(t), data.clean_text(a))
                        for t, a in zip(para["title"], para["abstract"])]
    kept = para[(para["keep"] == 1) & (para["combined"] != "")]
    log(f"Paraphrases: using {len(kept)} of {len(para)} rows in {path.name}")
    return kept.reset_index(drop=True)


def split_indices(labels, train_frac, seed):
    """Stratified train / held-out split of the original records."""
    idx = np.arange(len(labels))
    tr, te = train_test_split(idx, train_size=train_frac, stratify=labels, random_state=seed)
    return np.sort(tr), np.sort(te)


# ---------------------------------------------------------------- resampling

def planned_positive_count(n_pos, oversampler, cfg, n_paraphrases=None):
    """Included records in the training set after oversampling (sets the "auto" Excluded budget)."""
    if oversampler == "paraphrase":
        return n_pos + (n_pos * cfg.N_PARAPHRASES if n_paraphrases is None else n_paraphrases)
    if oversampler == "smote":
        return n_pos * (1 + cfg.SMOTE_PER_POSITIVE)
    if oversampler == "none":
        return n_pos
    raise ValueError(f"Unknown oversampler '{oversampler}' (use 'none', 'paraphrase' or 'smote')")


@dataclass
class TrainingUndersample:
    pos_v: np.ndarray          # Included training rows with a GloVe vector
    neg_v: np.ndarray          # Excluded training rows with a GloVe vector
    clusters: np.ndarray       # cluster id of each neg_v row
    result: undersampling.UndersampleResult
    keep_n: int


def undersample_training(train_df, X_train, method, n_pos_final, cfg, seed, log=print):
    y = train_df["label"].to_numpy()
    has_vec = ~np.isnan(X_train).any(axis=1)
    pos_v = np.where((y == 1) & has_vec)[0]
    neg_v = np.where((y == 0) & has_vec)[0]
    no_vec = int(((y == 0) & ~has_vec).sum())
    if no_vec:
        log(f"    {no_vec} Excluded training records have no GloVe vector and are left out")
    if len(pos_v) == 0:
        raise ValueError("No Included training record has a GloVe vector.")

    if cfg.KEEP_RATIO == "auto":
        keep_n = int(round(cfg.TARGET_NEG_PER_POS * n_pos_final))
    else:
        keep_n = int(len(neg_v) * float(cfg.KEEP_RATIO))
    keep_n = max(1, min(len(neg_v), keep_n))

    clusters = undersampling.cluster(X_train[neg_v], method, cfg.N_CLUSTERS, seed)
    result = undersampling.undersample(
        X_train[neg_v], X_train[pos_v], clusters, keep_n,
        dist_percentile=cfg.DIST_PERCENTILE, base_min_keep_frac=cfg.BASE_MIN_KEEP_FRAC,
        rare_q=cfg.RARE_Q, rare_min_frac=cfg.RARE_MIN_FRAC, big_q=cfg.BIG_Q,
        cap_biggest_frac=cfg.CAP_BIGGEST_FRAC, cap_other_big_frac=cfg.CAP_OTHER_BIG_FRAC,
        close_frac=cfg.CLOSE_FRAC, min_keep=cfg.MIN_KEEP_PER_CLUSTER, seed=seed,
    )
    return TrainingUndersample(pos_v, neg_v, clusters, result, keep_n)


def cluster_weights(us, cfg):
    n_clusters = int(us.clusters.max()) + 1
    if cfg.DAF_CLUSTER_WEIGHTS == "auto":
        return undersampling.daf_cluster_weights(us.result.distance, us.clusters, n_clusters, cfg.DAF_MAX_WEIGHT)
    weights = np.asarray(cfg.DAF_CLUSTER_WEIGHTS, dtype=np.float32)
    if len(weights) != n_clusters:
        raise ValueError(f"DAF_CLUSTER_WEIGHTS has {len(weights)} values but there are {n_clusters} clusters")
    return weights


def build_training_set(train_df, X_train, tokenized, stage, cfg, seed, settings, tokenizer, paraphrases,
                       device, log=print):
    """Resampled training set (TensorDataset), the loss for this stage, and a summary dict."""
    y = train_df["label"].to_numpy()
    pos = np.where(y == 1)[0]
    ids, mask = tokenized
    over = stage["oversampler"]

    para = None
    if over == "paraphrase":
        pos_records = set(train_df["record_id"].iloc[pos])
        if paraphrases is None:
            log("    no paraphrase file: using copies of the Included records (smoke test only)")
            para = train_df.iloc[np.repeat(pos, cfg.N_PARAPHRASES)][["record_id", "combined"]]
        else:
            para = paraphrases[paraphrases["record_id"].isin(pos_records)]
            missing = len(pos_records - set(para["record_id"]))
            if missing:
                log(f"    warning: {missing} of {len(pos_records)} Included training records have no paraphrase")
    n_pos_final = planned_positive_count(len(pos), over, cfg, None if para is None else len(para))

    us = undersample_training(train_df, X_train, stage["undersampler"], n_pos_final, cfg, seed, log)
    kept = us.neg_v[us.result.keep]

    blocks = []

    def add(i, m, label, clusters=None, i_b=None, m_b=None, lam=None):
        n = len(i)
        blocks.append(dict(
            ids=i, mask=m,
            ids_b=i if i_b is None else i_b, mask_b=m if m_b is None else m_b,
            lam=np.zeros(n, np.float32) if lam is None else lam,
            label=np.full(n, label, np.float32),
            cluster=np.zeros(n, np.int64) if clusters is None else clusters.astype(np.int64),
        ))

    add(take(ids, pos), take(mask, pos), 1)
    add(take(ids, kept), take(mask, kept), 0, clusters=us.clusters[us.result.keep])
    if over == "paraphrase" and len(para):
        add(*training.tokenize(tokenizer, para["combined"], settings["max_len"]), 1)
    elif over == "smote" and len(pos) >= 2:
        pos_ids, pos_mask = take(ids, pos), take(mask, pos)
        feats = oversampling.bert_mean_embeddings(pos_ids, pos_mask, settings["bert_name"], device)
        a, b, lam = oversampling.smote_pairs(feats, cfg.SMOTE_K, cfg.SMOTE_PER_POSITIVE, seed)
        add(take(pos_ids, a), take(pos_mask, a), 1, i_b=take(pos_ids, b), m_b=take(pos_mask, b), lam=lam)

    def cat(key):
        parts = [blk[key] for blk in blocks]
        return torch.cat(parts) if torch.is_tensor(parts[0]) else np.concatenate(parts)

    labels = cat("label")
    dataset = training.make_dataset(cat("ids"), cat("mask"), labels, cat("cluster"),
                                    cat("ids_b"), cat("mask_b"), cat("lam"))

    alpha = losses.class_alpha(labels)
    weights = None
    if stage["loss"] == "daf":
        weights = cluster_weights(us, cfg)
        loss_fn = losses.DAFLoss(alpha, weights, gamma=cfg.FOCAL_GAMMA)
    elif stage["loss"] == "focal":
        loss_fn = losses.FocalLoss(alpha, gamma=cfg.FOCAL_GAMMA)
    else:
        raise ValueError(f"Unknown loss '{stage['loss']}' (use 'focal' or 'daf')")

    n_extra = int((labels == 1).sum()) - len(pos)
    info = dict(
        train_included=len(pos), train_excluded=int((y == 0).sum()),
        excluded_budget=us.keep_n, excluded_kept=len(kept), included_added=n_extra,
        training_size=len(labels), cluster_sizes=us.result.cluster_sizes,
        kept_per_cluster=us.result.kept_per_cluster, alpha=alpha,
        daf_cluster_weights=None if weights is None else [round(float(w), 3) for w in weights],
    )
    log(f"    train: {len(pos)} Included (+{n_extra} {over}) | {info['train_excluded']} Excluded -> "
        f"kept {len(kept)} {us.result.kept_per_cluster}"
        + (f" | DAF weights {info['daf_cluster_weights']}" if weights is not None else ""))
    return dataset, loss_fn, info


# ---------------------------------------------------------------- train / evaluate

def train_stage(train_df, X_train, tokenized, stage, cfg, seed, settings, tokenizer, paraphrases, device,
                log=print):
    training.seed_everything(seed)
    dataset, loss_fn, info = build_training_set(train_df, X_train, tokenized, stage, cfg, seed, settings,
                                                tokenizer, paraphrases, device, log)
    training.seed_everything(seed)
    model = models.build_model(stage["model"], bert_name=settings["bert_name"], dropout=cfg.DROPOUT)
    start = time.time()
    info["train_loss"] = training.train(model, dataset, loss_fn, epochs=settings["epochs"],
                                        batch_size=settings["batch_size"], lr=cfg.LR, device=device,
                                        seed=seed, log=log)
    info["train_minutes"] = round((time.time() - start) / 60, 2)
    return model, info


def evaluate(model, test_df, tokenized, cfg, device):
    logits = training.predict_logits(model, *tokenized, device)
    y = test_df["label"].to_numpy()
    prob = 1.0 / (1.0 + np.exp(-logits))
    pred = (prob >= cfg.PROB_THRESHOLD).astype(int)
    disp = metrics.dispositions(logits, cfg.INCLUDE_LOGIT, cfg.EXCLUDE_LOGIT)
    m = metrics.screening_metrics(y, pred)
    m["hitl"] = metrics.hitl_summary(y, disp)
    preds = test_df[["record_id", "title", "year", "label"]].copy()
    preds["logit"] = logits
    preds["probability"] = prob
    preds["predicted"] = pred
    preds["disposition"] = disp
    return m, preds


def run_split(dev, X, tokenized_dev, stage, cfg, seed, settings, tokenizer, paraphrases, device, out_dir,
              log=print):
    """Train on the seed's 55% split, evaluate on its 45% held-out set, write metrics + predictions."""
    tr, te = split_indices(dev["label"].to_numpy(), cfg.TRAIN_FRAC, seed)
    ids, mask = tokenized_dev
    train_df = dev.iloc[tr].reset_index(drop=True)
    model, info = train_stage(train_df, X[tr], (take(ids, tr), take(mask, tr)), stage, cfg, seed, settings,
                              tokenizer, paraphrases, device, log)
    m, preds = evaluate(model, dev.iloc[te], (take(ids, te), take(mask, te)), cfg, device)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out_dir / "predictions.csv", index=False)
    write_json(out_dir / "metrics.json", dict(stage=stage, seed=seed, settings=settings, metrics=m, training=info))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return m


def summarize(results_dir, stages):
    """Holdout summary: mean ± SD over the split seeds of every stage that has results."""
    rows = []
    for num, stage in stages.items():
        runs = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(Path(results_dir, f"stage{num}").glob("seed*/metrics.json"))]
        if not runs:
            continue

        def stat(key, scale=1.0):
            v = np.array([r["metrics"][key] for r in runs], dtype=float) * scale
            sd = np.nanstd(v, ddof=1) if len(v) > 1 else 0.0
            return f"{np.nanmean(v):.1f} ± {sd:.1f}"

        rows.append({
            "Stage": stage["name"],
            "Classifier model": classifier_name(stage),
            "Undersampling technique": UNDERSAMPLER_NAMES[stage["undersampler"]],
            "Oversampling technique": OVERSAMPLER_NAMES[stage["oversampler"]],
            "Recall on Included (%)": stat("recall_included", 100),
            "Recall on Excluded (%)": stat("recall_excluded", 100),
            "FN": stat("FN"),
            "FP": stat("FP"),
            "Seeds": len(runs),
        })
    return pd.DataFrame(rows)


def markdown_table(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def save_app_model(model, tokenizer, stage, cfg, settings, out_dir, trained_on):
    """Everything the screening app needs: weights, tokenizer, BERT config and decision thresholds."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / "model.pth")
    tokenizer.save_pretrained(str(out_dir / "tokenizer"))
    model.bert.config.save_pretrained(str(out_dir / "bert"))
    write_json(out_dir / "model_config.json", dict(
        arch=stage["model"], stage=stage["name"], dropout=cfg.DROPOUT, max_len=settings["max_len"],
        include_logit=cfg.INCLUDE_LOGIT, exclude_logit=cfg.EXCLUDE_LOGIT,
        bert_name=settings["bert_name"], trained_on=trained_on, created=time.strftime("%Y-%m-%d %H:%M"),
    ))
