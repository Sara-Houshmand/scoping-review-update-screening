"""
Classifiers (paper Section 2.4): a stand-alone BERT ("FL-based BERT") and the hybrid BERT-CNN.

Both models
accept an optional second record + mixing weight so SMOTE samples can be interpolated in BERT's
input word-embedding space.
"""
import torch
import torch.nn as nn
from transformers import BertModel


class _BertBase(nn.Module):
    def __init__(self, bert_name=None, bert_config=None):
        super().__init__()
        # bert_config builds an untrained BERT whose weights come from a saved state dict (the app)
        self.bert = BertModel(bert_config) if bert_config is not None else BertModel.from_pretrained(bert_name)

    def encode(self, input_ids, attention_mask, input_ids_b=None, attention_mask_b=None, lam=None):
        if lam is None:
            return self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # SMOTE: interpolate the word embeddings of two records; lam = 0 leaves a record unchanged
        embed = self.bert.embeddings.word_embeddings
        e_a, e_b = embed(input_ids), embed(input_ids_b)
        lam = lam.view(-1, 1, 1).to(e_a.dtype)
        mask = torch.maximum(attention_mask, attention_mask_b)
        return self.bert(inputs_embeds=e_a + lam * (e_b - e_a), attention_mask=mask)


class BertClassifier(_BertBase):
    """Pooled [CLS] output -> dropout -> one logit."""

    def __init__(self, bert_name=None, bert_config=None, dropout=0.5):
        super().__init__(bert_name, bert_config)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask, **smote):
        out = self.encode(input_ids, attention_mask, **smote)
        return self.fc(self.dropout(out.pooler_output)).squeeze(-1)


class BertCNN(_BertBase):
    """BERT token embeddings -> Conv1d(768->256, k=3) -> global max-pool -> dropout -> one logit."""

    def __init__(self, bert_name=None, bert_config=None, dropout=0.5, n_filters=256, kernel_size=3):
        super().__init__(bert_name, bert_config)
        self.cnn = nn.Conv1d(self.bert.config.hidden_size, n_filters, kernel_size)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters, 1)

    def forward(self, input_ids, attention_mask, **smote):
        out = self.encode(input_ids, attention_mask, **smote)
        features = out.last_hidden_state.transpose(1, 2)     # [B, hidden, L] for Conv1d
        pooled, _ = self.cnn(features).max(dim=2)             # global max-pool over the sequence
        return self.fc(self.dropout(pooled)).squeeze(-1)


ARCHITECTURES = {"bert": BertClassifier, "bert_cnn": BertCNN}


def build_model(arch, bert_name=None, bert_config=None, dropout=0.5):
    if arch not in ARCHITECTURES:
        raise ValueError(f"Unknown model '{arch}' (use one of {sorted(ARCHITECTURES)})")
    return ARCHITECTURES[arch](bert_name=bert_name, bert_config=bert_config, dropout=dropout)
