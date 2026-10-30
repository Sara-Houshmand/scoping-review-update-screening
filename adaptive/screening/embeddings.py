"""GloVe document vectors used for clustering and undersampling (paper Section 2.1)."""
import hashlib
from pathlib import Path

import nltk
import numpy as np

EXCLUDE_TOKENS = {
    ",", ".", ":", "(", ")", "%", ";", "@", "'", "-", "_", "=", "*", "&", "$", "#",
    "``", "'s", "!", "wa", "ha",
}

_NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
    "stopwords": "corpora/stopwords",
}


def ensure_nltk():
    for package, resource in _NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)


class TextPreprocessor:
    """Tokenise, lemmatise and drop stop words/punctuation."""

    def __init__(self):
        ensure_nltk()
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

    def __call__(self, text):
        if not isinstance(text, str) or not text:
            return []
        # lower-cased because the GloVe vocabulary is lower-case
        lemmas = [self.lemmatizer.lemmatize(tok) for tok in nltk.word_tokenize(text.lower())]
        return [w for w in lemmas if w not in EXCLUDE_TOKENS and w not in self.stop_words]


def load_glove(name):
    import gensim.downloader as api

    return api.load(name)


def document_vectors(token_lists, glove, emb_dim):
    """Mean GloVe vector per document; documents with no in-vocabulary token get a NaN row."""
    X = np.full((len(token_lists), emb_dim), np.nan, dtype=np.float32)
    for i, tokens in enumerate(token_lists):
        in_vocab = [w for w in tokens if w in glove.key_to_index]
        if in_vocab:
            X[i] = np.mean(glove[in_vocab], axis=0)
    return X


def glove_vectors(df, cache_path, glove_name, emb_dim, log=print):
    """GloVe vectors aligned with df's rows, cached on disk and recomputed when the texts change."""
    texts = df["combined"].tolist()
    key = hashlib.sha1(
        "\n".join(f"{i}\t{t}" for i, t in zip(df["record_id"], texts)).encode("utf-8")
    ).hexdigest()
    cache_path = Path(cache_path)
    if cache_path.exists():
        with np.load(cache_path) as cached:
            if str(cached["key"]) == key:
                return cached["X"]

    log(f"Computing GloVe document vectors ({glove_name}) for {len(texts)} records ...")
    preprocess = TextPreprocessor()
    glove = load_glove(glove_name)
    X = document_vectors([preprocess(t) for t in texts], glove, emb_dim)
    log(f"  {int(np.isnan(X).any(axis=1).sum())} records have no in-vocabulary token")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X=X, key=np.array(key))
    return X
