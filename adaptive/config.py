"""
Settings for the data-adaptive screening framework.

The imbalance-related hyperparameters (number of clusters, kNN graph size, undersampling
budget, DAF cluster weights, focusing parameter, number of epochs, screening thresholds,
sequence length, SMOTE k) are derived from the data by the rules in screening/undersampling.py
and screening/adaptive.py. This file holds the data locations, the evaluation protocol, the
review team's screening requirements, and the model/optimiser settings.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# =============================
# DATA
# =============================
DATA_PATH = ROOT / "data" / "screening_data.xlsx"
SHEET_NAME = 0

# Column names are matched ignoring case and extra whitespace.
TITLE_COL = "Title"
ABSTRACT_COL = "Abstract"
YEAR_COL = "Publication Year"
TITLE_SCREEN_COL = "Screening Title"
ABSTRACT_SCREEN_COL = "Screening Abstract"

# Which decision defines the Included (positive) class:
#   "abstract": passed title AND abstract screening (Screening Abstract == Yes)
#   "title":    passed title screening only (Screening Title == Yes)
LABEL_STAGE = "abstract"
POSITIVE_VALUES = {"yes", "y", "include", "included", "1"}

# Abstract cells with these values count as missing.
ABSTRACT_PLACEHOLDERS = {"", "www", "nan", "none", "n/a", "na", "-", "no abstract available", "[no abstract available]"}

# Records without an abstract are removed. True keeps them and classifies on the title alone.
ALLOW_TITLE_ONLY = False

# =============================
# OUTPUT LOCATIONS
# =============================
# The SCREENING_OUTPUTS environment variable selects another output folder; relative paths
# are taken from this folder.
OUTPUT_DIR = Path(os.environ.get("SCREENING_OUTPUTS", "outputs"))
if not OUTPUT_DIR.is_absolute():
    OUTPUT_DIR = ROOT / OUTPUT_DIR
PREPARED_PATH = OUTPUT_DIR / "prepared.xlsx"
GLOVE_CACHE = OUTPUT_DIR / "glove_vectors.npz"
PARAPHRASE_PATH = OUTPUT_DIR / "paraphrases.xlsx"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"
APP_MODEL_DIR = ROOT / "app" / "model"

# =============================
# EVALUATION PROTOCOL (paper Section 2.6)
# =============================
TRAIN_FRAC = 0.50          # stratified 50% train / 50% held-out, before any resampling
N_SEEDS = 5                # independent stratified draws
BASE_SEED = 42             # draws use seeds 42, 43, ...

# Temporal update test (paper Section 2.7): records published in or after this year are set
# aside as the new literature the app screens. None = no temporal split.
UPDATE_FROM_YEAR = None

# Inner validation split, carved from each training partition (original records only) before
# any resampling. It picks the training epoch and the screening thresholds:
#   >= NONPARAMETRIC_MIN_INCLUDED Included in validation: epoch = best Excluded recall at
#        TARGET_RECALL; thresholds from empirical quantiles of the validation logits
#   MIN_VAL_INCLUDED .. NONPARAMETRIC_MIN_INCLUDED - 1: epoch = lowest validation focal loss;
#        auto-exclude threshold from a normal approximation of the Included logits
#   training partition with fewer than 3 x MIN_VAL_INCLUDED Included: no validation split,
#        FALLBACK_* values are used
# Validation takes VAL_FRAC of the records, but at least MIN_VAL_INCLUDED Included and never
# more than a third of the training partition's Included records.
VAL_FRAC = 0.15
MIN_VAL_INCLUDED = 3
NONPARAMETRIC_MIN_INCLUDED = 10

# =============================
# SCREENING REQUIREMENTS (set by the review team)
# =============================
TARGET_RECALL = 0.95       # share of Included records that must escape automatic exclusion
TARGET_PRECISION = 0.95    # precision required before a record is auto-included

# used only when the validation split is too small
FALLBACK_EPOCHS = 4
FALLBACK_THRESHOLDS = dict(decision=0.0, exclude_at=-0.5, include_at=0.5)  # p = 0.5 and logit +-0.5

# =============================
# GLOVE + CLUSTERING (paper Section 2.1)
# =============================
GLOVE_MODEL = "glove-wiki-gigaword-100"
EMB_DIM = 100
K_RANGE = (2, 10)          # K is chosen inside this range (eigengap / silhouette)

# =============================
# INCLUDED-CLASS OVERSAMPLING (paper Section 2.2) - generation settings
# =============================
N_PARAPHRASES = 2
PARAPHRASE_MODEL = "humarin/chatgpt_paraphraser_on_T5_base"
PARAPHRASE_PREFIX = "paraphrase: "
PARAPHRASE_NUM_BEAMS = 10
PARAPHRASE_BEAM_GROUPS = 5
PARAPHRASE_DIVERSITY_PENALTY = 3.0
PARAPHRASE_MAX_LEN = 256   # tokens per sentence; the title and each abstract sentence are paraphrased separately
PARAPHRASE_BATCH_SIZE = 4  # sentences per generate call (10 beams each)

SMOTE_PER_POSITIVE = 2     # synthetic samples per Included record, matching the two paraphrases

# =============================
# CLASSIFIER (paper Section 2.4) - fine-tuning settings
# =============================
BERT_NAME = "bert-base-uncased"
MAX_LEN_CAP = 512          # BERT's limit; the length used is chosen from the data
BATCH_SIZE = 2
LR = 1e-5
DROPOUT = 0.5
MAX_EPOCHS = 6             # the best epoch on the validation split is kept...
PATIENCE = 2               # ...and training stops after 2 epochs without improvement

# =============================
# EXPERIMENT STAGES
# =============================
STAGES = {
    1: dict(name="1-Baseline", model="bert", undersampler="kmeans", oversampler="none", loss="focal"),
    2: dict(name="2-Oversampling screen", model="bert", undersampler="kmeans", oversampler="paraphrase", loss="focal"),
    3: dict(name="3-Alternative undersampler", model="bert", undersampler="spectral", oversampler="paraphrase", loss="focal"),
    4: dict(name="4-Without DAF (focal loss)", model="bert_cnn", undersampler="spectral", oversampler="paraphrase", loss="focal"),
    5: dict(name="5-Alternative oversampler", model="bert_cnn", undersampler="spectral", oversampler="smote", loss="focal"),
    6: dict(name="6-Full configuration", model="bert_cnn", undersampler="spectral", oversampler="paraphrase", loss="daf"),
}
FINAL_STAGE = 6            # configuration used for the app model and the temporal update test

# =============================
# ABLATIONS (paper Section 2.10): stage 6 with exactly one component changed (stage 4 = without DAF)
#   undersampling: "adaptive" | "random" (same number of Excluded records, chosen at random)
#                  | "none" (keep every Excluded training record)
# =============================
_FULL = dict(model="bert_cnn", undersampler="spectral", oversampler="paraphrase", loss="daf")
ABLATIONS = {
    7: dict(_FULL, name="A1-random undersampling (same budget)", undersampling="random"),
    8: dict(_FULL, name="A2-without oversampling", oversampler="none"),
    9: dict(_FULL, name="A3-without CNN (BERT only)", model="bert"),
    10: dict(_FULL, name="A4-without undersampling (keep all Excluded)", undersampling="none"),
}
ALL_STAGES = {**STAGES, **ABLATIONS}

# =============================
# SMOKE TEST (--smoke): runs the whole pipeline in minutes on a CPU with a tiny BERT
# =============================
SMOKE = dict(bert_name="prajjwal1/bert-tiny", tokenizer_name="bert-base-uncased", max_len=64, epochs=2,
             patience=1, batch_size=8)
SMOKE_RECORDS = 300
SMOKE_DIR = OUTPUT_DIR / "smoke"
