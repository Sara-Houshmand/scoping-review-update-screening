"""Tokenisation, training loop and inference."""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def take(tensor, idx):
    return tensor[torch.as_tensor(np.asarray(idx), dtype=torch.long)]


def tokenize(tokenizer, texts, max_len):
    enc = tokenizer(list(texts), padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def make_dataset(ids, mask, labels, clusters, ids_b=None, mask_b=None, lam=None):
    """
    Every example carries a second record (ids_b, mask_b) and a mixing weight lam:
    lam = 0 is an ordinary record, lam > 0 a SMOTE sample between two Included records.
    """
    return TensorDataset(
        ids, mask,
        ids if ids_b is None else ids_b,
        mask if mask_b is None else mask_b,
        torch.zeros(len(ids)) if lam is None else torch.as_tensor(lam, dtype=torch.float32),
        torch.as_tensor(labels, dtype=torch.float32),
        torch.as_tensor(clusters, dtype=torch.long),
    )


def _logits(model, batch, device):
    ids, mask, ids_b, mask_b, lam = (t.to(device) for t in batch[:5])
    if bool((lam > 0).any()):
        return model(ids, mask, input_ids_b=ids_b, attention_mask_b=mask_b, lam=lam)
    return model(ids, mask)


def train(model, dataset, loss_fn, *, epochs, batch_size, lr, device, seed, log=print):
    """Fixed number of epochs with AdamW, as in the paper (no early stopping). Returns per-epoch loss."""
    model.to(device)
    loss_fn.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        pbar = tqdm(loader, desc=f"epoch {epoch + 1}/{epochs}", leave=False)
        for batch in pbar:
            optimizer.zero_grad()
            loss = loss_fn(_logits(model, batch, device), batch[5].to(device), batch[6].to(device))
            loss.backward()
            optimizer.step()
            total += loss.item()
            pbar.set_postfix_str(f"loss={loss.item():.4f}")
        history.append(total / len(loader))
        log(f"    epoch {epoch + 1}/{epochs}: train_loss={history[-1]:.4f}")
    return history


@torch.no_grad()
def predict_logits(model, ids, mask, device, batch_size=16):
    model.to(device).eval()
    out = []
    for start in tqdm(range(0, len(ids), batch_size), desc="predict", leave=False):
        logits = model(ids[start:start + batch_size].to(device), mask[start:start + batch_size].to(device))
        out.append(logits.float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, dtype=np.float32)
