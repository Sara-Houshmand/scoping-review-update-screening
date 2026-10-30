"""
One training run = split -> undersample Excluded -> oversample Included -> train -> evaluate,
with every imbalance hyperparameter derived from the data (undersampling.py, adaptive.py).

Protocol (paper Section 2.6): the stratified holdout split happens first; an inner validation
split is carved from the training partition (original records only); all resampling is
restricted to what remains; the held-out set contains only original records and is used
for nothing but the final evaluation.
"""
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from . import adaptive, data, embeddings, losses, metrics, models, oversampling, training, undersampling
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
    settings = dict(bert_name=cfg.BERT_NAME, tokenizer_name=cfg.BERT_NAME, max_len="auto",
                    epochs=cfg.MAX_EPOCHS, patience=cfg.PATIENCE, batch_size=cfg.BATCH_SIZE)
    if smoke:
        settings.update(cfg.SMOKE)
    return settings


def resolve_max_len(settings, tokenizer, texts, override=None, log=print):
    if override:
        settings["max_len"] = override
    elif settings["max_len"] == "auto":
        settings["max_len"] = adaptive.max_len(tokenizer, texts)
        log(f"Sequence length (covers 99% of texts): {settings['max_len']} tokens")
    return settings["max_len"]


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


def validation_split(labels, idx, cfg, seed, log=print):
    """
    (fit, validation) indices carved from `idx`: VAL_FRAC of the Excluded records and VAL_FRAC of
    the Included ones, but at least MIN_VAL_INCLUDED Included and at most a third of them.
    None for validation when `idx` has fewer than 3 x MIN_VAL_INCLUDED Included records; the
    fallback schedule and thresholds then apply.
    """
    labels = np.asarray(labels)
    idx = np.asarray(idx)
    pos, neg = idx[labels[idx] == 1], idx[labels[idx] == 0]
    if len(pos) < 3 * cfg.MIN_VAL_INCLUDED:
        log(f"    only {len(pos)} Included training records: no validation split, "
            f"{cfg.FALLBACK_EPOCHS} epochs and the fixed thresholds")
        return np.sort(idx), None
    rng = np.random.RandomState(seed)
    n_val_pos = max(int(round(cfg.VAL_FRAC * len(pos))), cfg.MIN_VAL_INCLUDED)
    val = np.concatenate([rng.choice(pos, n_val_pos, replace=False),
                          rng.choice(neg, int(round(cfg.VAL_FRAC * len(neg))), replace=False)])
    return np.sort(np.setdiff1d(idx, val)), np.sort(val)


# ---------------------------------------------------------------- resampling

def planned_positive_count(n_pos, oversampler, cfg, n_paraphrases=None):
    """Included records in the training set after oversampling (sets the balance floor of the budget)."""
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
    cluster_info: dict         # how K and the graph were chosen
    result: undersampling.UndersampleResult


def undersample_training(train_df, X_train, method, n_pos_final, cfg, seed, log=print, selection="adaptive"):
    y = train_df["label"].to_numpy()
    has_vec = ~np.isnan(X_train).any(axis=1)
    pos_v = np.where((y == 1) & has_vec)[0]
    neg_v = np.where((y == 0) & has_vec)[0]
    no_vec = int(((y == 0) & ~has_vec).sum())
    if no_vec:
        log(f"    {no_vec} Excluded training records have no GloVe vector and are left out")
    if len(pos_v) == 0:
        raise ValueError("No Included training record has a GloVe vector.")

    clusters, info = undersampling.cluster(X_train[neg_v], method, cfg.K_RANGE, seed)
    result = undersampling.undersample(X_train[neg_v], X_train[pos_v], clusters, n_pos_final, seed, selection)
    return TrainingUndersample(pos_v, neg_v, clusters, info, result)


def cluster_weights(us):
    n_clusters = int(us.clusters.max()) + 1
    return adaptive.daf_cluster_weights(us.result.near, us.clusters, us.result.keep, n_clusters)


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

    us = undersample_training(train_df, X_train, stage["undersampler"], n_pos_final, cfg, seed, log,
                              selection=stage.get("undersampling", "adaptive"))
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
    k_smote = None
    if over == "paraphrase" and len(para):
        add(*training.tokenize(tokenizer, para["combined"], settings["max_len"]), 1)
    elif over == "smote" and len(pos) >= 2:
        pos_ids, pos_mask = take(ids, pos), take(mask, pos)
        feats = oversampling.bert_mean_embeddings(pos_ids, pos_mask, settings["bert_name"], device)
        k_smote = adaptive.smote_k(len(pos))
        a, b, lam = oversampling.smote_pairs(feats, k_smote, cfg.SMOTE_PER_POSITIVE, seed)
        add(take(pos_ids, a), take(pos_mask, a), 1, i_b=take(pos_ids, b), m_b=take(pos_mask, b), lam=lam)

    def cat(key):
        parts = [blk[key] for blk in blocks]
        return torch.cat(parts) if torch.is_tensor(parts[0]) else np.concatenate(parts)

    labels = cat("label")
    dataset = training.make_dataset(cat("ids"), cat("mask"), labels, cat("cluster"),
                                    cat("ids_b"), cat("mask_b"), cat("lam"))

    alpha = losses.class_alpha(labels)
    gamma = adaptive.focal_gamma(labels)
    weights = None
    if stage["loss"] == "daf":
        weights = cluster_weights(us)
        loss_fn = losses.DAFLoss(alpha, weights, gamma=gamma)
    elif stage["loss"] == "focal":
        loss_fn = losses.FocalLoss(alpha, gamma=gamma)
    else:
        raise ValueError(f"Unknown loss '{stage['loss']}' (use 'focal' or 'daf')")

    res = us.result
    n_extra = int((labels == 1).sum()) - len(pos)
    info = dict(
        train_included=len(pos), train_excluded=int((y == 0).sum()), included_added=n_extra,
        excluded_kept=len(kept), training_size=len(labels),
        hyperparameters=dict(
            clustering=us.cluster_info, tau=round(res.tau, 4), excluded_near=int(res.near.sum()),
            excluded_budget=res.budget, cluster_sizes=res.cluster_sizes, near_per_cluster=res.near_per_cluster,
            kept_per_cluster=res.kept_per_cluster, alpha=[round(a, 4) for a in alpha], gamma=round(gamma, 4),
            daf_cluster_weights=None if weights is None else [round(float(w), 3) for w in weights],
            smote_k=k_smote, max_len=settings["max_len"],
        ),
    )
    log(f"    K={us.cluster_info['n_clusters']} | tau={res.tau:.3f}: {int(res.near.sum())} of {len(res.near)} "
        f"Excluded inside the Included region | budget {res.budget}")
    log(f"    train: {len(pos)} Included (+{n_extra} {over}) | {info['train_excluded']} Excluded -> "
        f"kept {len(kept)} {res.kept_per_cluster} | gamma={gamma:.3f}"
        + (f" | DAF weights {info['hyperparameters']['daf_cluster_weights']}" if weights is not None else ""))
    return dataset, loss_fn, info


# ---------------------------------------------------------------- train / evaluate

def train_stage(train_df, X_train, tokenized, stage, cfg, seed, settings, tokenizer, paraphrases, device,
                val=None, log=print):
    """
    Train one configuration. `val` = (tokenized, labels) of the validation split picks the epoch and
    the screening thresholds; without it the fixed schedule and thresholds are used.
    """
    training.seed_everything(seed)
    dataset, loss_fn, info = build_training_set(train_df, X_train, tokenized, stage, cfg, seed, settings,
                                                tokenizer, paraphrases, device, log)
    training.seed_everything(seed)
    model = models.build_model(stage["model"], bert_name=settings["bert_name"], dropout=cfg.DROPOUT)

    validate, criterion = None, "fixed schedule"
    if val is not None:
        val_tok, val_labels = val
        alpha, gamma = loss_fn.alpha.tolist(), loss_fn.gamma
        if int(np.sum(val_labels)) >= cfg.NONPARAMETRIC_MIN_INCLUDED:
            criterion = f"Excluded recall at {cfg.TARGET_RECALL:.0%} Included recall"

            def validate(m):
                logits = training.predict_logits(m, *val_tok, device)
                return adaptive.specificity_at_recall(logits, val_labels, cfg.TARGET_RECALL)
        else:
            criterion = "validation focal loss"

            def validate(m):
                logits = training.predict_logits(m, *val_tok, device)
                return -adaptive.focal_loss(logits, val_labels, alpha, gamma)
        log(f"    validation: {len(val_labels)} records ({int(np.sum(val_labels))} Included); epoch chosen by {criterion}")
    info["hyperparameters"]["epoch_criterion"] = criterion

    start = time.time()
    history = training.train(
        model, dataset, loss_fn, epochs=settings["epochs"] if val is not None else cfg.FALLBACK_EPOCHS,
        batch_size=settings["batch_size"], lr=cfg.LR, device=device, seed=seed,
        validate=validate, patience=settings["patience"], log=log,
    )
    info["train_minutes"] = round((time.time() - start) / 60, 2)
    info["train_loss"] = history["train_loss"]
    info["validation_score"] = history["val_score"]
    info["hyperparameters"]["epochs_kept"] = history["best_epoch"]

    if val is not None:
        val_logits = training.predict_logits(model, *val[0], device)
        thresholds = adaptive.screening_thresholds(val_logits, val[1], cfg.TARGET_RECALL, cfg.TARGET_PRECISION,
                                                   cfg.NONPARAMETRIC_MIN_INCLUDED)
        n_val_pos = int(np.sum(val[1]))
        info["validation_size"] = dict(n=len(val[1]), included=n_val_pos)
        method = "empirical quantile" if n_val_pos >= cfg.NONPARAMETRIC_MIN_INCLUDED else "normal approximation"
    else:
        thresholds, method = dict(cfg.FALLBACK_THRESHOLDS), "fixed values"
    info["hyperparameters"]["thresholds"] = {k: round(v, 4) for k, v in thresholds.items()}
    info["hyperparameters"]["threshold_method"] = method
    log(f"    thresholds (logit): auto-exclude <= {thresholds['exclude_at']:.3f} | "
        f"auto-include >= {thresholds['include_at']:.3f} | binary decision >= {thresholds['decision']:.3f}")
    return model, info, thresholds


def evaluate(model, test_df, tokenized, thresholds, device):
    logits = training.predict_logits(model, *tokenized, device)
    y = test_df["label"].to_numpy()
    prob = 1.0 / (1.0 + np.exp(-logits))
    pred = (logits >= thresholds["decision"]).astype(int)
    disp = metrics.dispositions(logits, thresholds["include_at"], thresholds["exclude_at"])
    m = metrics.screening_metrics(y, pred)
    m["hitl"] = metrics.hitl_summary(y, disp)
    m["at_probability_0.5"] = metrics.screening_metrics(y, (prob >= 0.5).astype(int))
    preds = test_df[["record_id", "title", "year", "label"]].copy()
    preds["logit"] = logits
    preds["probability"] = prob
    preds["predicted"] = pred
    preds["disposition"] = disp
    return m, preds


def run_split(dev, X, tokenized_dev, stage, cfg, seed, settings, tokenizer, paraphrases, device, out_dir,
              log=print):
    """Train on the seed's training split (minus validation), evaluate on its held-out set, save."""
    labels = dev["label"].to_numpy()
    tr, te = split_indices(labels, cfg.TRAIN_FRAC, seed)
    fit, val = validation_split(labels, tr, cfg, seed, log)
    ids, mask = tokenized_dev
    val_arg = None if val is None else ((take(ids, val), take(mask, val)), labels[val])
    model, info, thresholds = train_stage(
        dev.iloc[fit].reset_index(drop=True), X[fit], (take(ids, fit), take(mask, fit)), stage, cfg, seed,
        settings, tokenizer, paraphrases, device, val=val_arg, log=log,
    )
    m, preds = evaluate(model, dev.iloc[te], (take(ids, te), take(mask, te)), thresholds, device)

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

        def stat(values, scale=1.0, digits=1):
            v = np.array(values, dtype=float) * scale
            sd = np.nanstd(v, ddof=1) if len(v) > 1 else 0.0
            return f"{np.nanmean(v):.{digits}f} ± {sd:.{digits}f}"

        hp = [r["training"]["hyperparameters"] for r in runs]
        rows.append({
            "Stage": stage["name"],
            "Classifier model": classifier_name(stage),
            "Undersampling technique": UNDERSAMPLER_NAMES[stage["undersampler"]],
            "Oversampling technique": OVERSAMPLER_NAMES[stage["oversampler"]],
            "Recall on Included (%)": stat([r["metrics"]["recall_included"] for r in runs], 100),
            "Recall on Excluded (%)": stat([r["metrics"]["recall_excluded"] for r in runs], 100),
            "FN": stat([r["metrics"]["FN"] for r in runs]),
            "FP": stat([r["metrics"]["FP"] for r in runs]),
            "K": stat([h["clustering"]["n_clusters"] for h in hp]),
            "gamma": stat([h["gamma"] for h in hp], digits=2),
            "Epoch kept": stat([h["epochs_kept"] for h in hp]),
            "Seeds": len(runs),
        })
    return pd.DataFrame(rows)


def markdown_table(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def save_app_model(model, tokenizer, stage, cfg, settings, thresholds, out_dir, trained_on, hyperparameters):
    """Everything the screening app needs: weights, tokenizer, BERT config and the adapted thresholds."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / "model.pth")
    tokenizer.save_pretrained(str(out_dir / "tokenizer"))
    model.bert.config.save_pretrained(str(out_dir / "bert"))
    write_json(out_dir / "model_config.json", dict(
        arch=stage["model"], stage=stage["name"], dropout=cfg.DROPOUT, max_len=settings["max_len"],
        include_logit=thresholds["include_at"], exclude_logit=thresholds["exclude_at"],
        decision_logit=thresholds["decision"], bert_name=settings["bert_name"], trained_on=trained_on,
        hyperparameters=hyperparameters, created=time.strftime("%Y-%m-%d %H:%M"),
    ))
