"""
Included-class oversampling (paper Section 2.2): T5 paraphrases or SMOTE.

  * Paraphrasing: the title and each abstract sentence are paraphrased separately (a T5-base
    paraphraser only handles sentence-length input), with diverse beam search
    (10 beams, 5 groups, diversity penalty 3.0). Paraphrase k of a record joins the k-th
    output of every sentence.
  * SMOTE: k = 3 nearest Included neighbours are found on mean-pooled BERT embeddings; each
    synthetic sample interpolates the BERT input word embeddings of a record and one of its
    neighbours, so it can be fed straight into the fine-tuned BERT (models.py).
"""
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from .embeddings import ensure_nltk


def split_sentences(text):
    from nltk.tokenize import sent_tokenize

    ensure_nltk()
    return [s for s in sent_tokenize(text) if s.strip()]


class Paraphraser:
    def __init__(self, model_name, device, *, prefix, num_beams, num_beam_groups, diversity_penalty,
                 max_length, batch_size=16):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device).eval()
        self.device = device
        self.prefix = prefix
        self.num_beams = num_beams
        self.num_beam_groups = num_beam_groups
        self.diversity_penalty = diversity_penalty
        self.max_length = max_length
        self.batch_size = batch_size

    @torch.no_grad()
    def paraphrase_sentences(self, sentences, n):
        """n paraphrases for every sentence: a list (one per sentence) of lists of n strings."""
        out = []
        for start in range(0, len(sentences), self.batch_size):
            chunk = sentences[start:start + self.batch_size]
            enc = self.tokenizer(
                [self.prefix + s for s in chunk], return_tensors="pt", padding=True,
                truncation=True, max_length=self.max_length,
            ).to(self.device)
            generated = self.model.generate(
                **enc,
                do_sample=False,
                num_beams=self.num_beams,
                num_beam_groups=self.num_beam_groups,
                diversity_penalty=self.diversity_penalty,
                num_return_sequences=n,
                max_new_tokens=self.max_length,
            )
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            out.extend(decoded[i * n:(i + 1) * n] for i in range(len(chunk)))
        return out

    def paraphrase_record(self, title, abstract, n):
        """n (title, abstract) paraphrases of one record."""
        sentences = [title] + (split_sentences(abstract) if abstract else [])
        paraphrases = self.paraphrase_sentences(sentences, n)
        return [
            (paraphrases[0][k].strip(), " ".join(p[k].strip() for p in paraphrases[1:]))
            for k in range(n)
        ]


@torch.no_grad()
def bert_mean_embeddings(input_ids, attention_mask, bert_name, device, batch_size=16):
    """Mean-pooled last-layer embeddings from the pretrained (not fine-tuned) BERT."""
    from transformers import BertModel

    bert = BertModel.from_pretrained(bert_name).to(device).eval()
    feats = []
    for start in range(0, len(input_ids), batch_size):
        ids = input_ids[start:start + batch_size].to(device)
        mask = attention_mask[start:start + batch_size].to(device)
        hidden = bert(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        feats.append(((hidden * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
    del bert
    return torch.cat(feats).numpy()


def smote_pairs(features, k, per_sample, seed):
    """
    SMOTE plan: for every minority sample i, `per_sample` synthetic points between i and one of
    its k nearest minority neighbours. Returns (a, b, lam): synthetic = a + lam * (b - a).
    """
    n = len(features)
    if n < 2:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    k = min(k, n - 1)
    _, neighbours = NearestNeighbors(n_neighbors=k + 1).fit(features).kneighbors(features)
    rng = np.random.RandomState(seed)
    a, b, lam = [], [], []
    for i in range(n):
        candidates = [j for j in neighbours[i] if j != i][:k]
        for _ in range(per_sample):
            a.append(i)
            b.append(rng.choice(candidates))
            lam.append(rng.uniform(0.0, 1.0))
    return np.array(a), np.array(b), np.array(lam, dtype=np.float32)
