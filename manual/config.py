"""
Settings for the manually configured version of the screening framework (fixed
hyperparameters). The code in screening/ and the numbered scripts read their settings from
this file; experiments/run.py points the data and output locations at each dataset.
"""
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
OUTPUT_DIR = ROOT / "outputs"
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
# aside as the new literature the app screens; everything earlier is the development data.
# None = no temporal split.
UPDATE_FROM_YEAR = None

# =============================
# GLOVE + CLUSTERING (paper Section 2.1)
# =============================
GLOVE_MODEL = "glove-wiki-gigaword-100"
EMB_DIM = 100
N_CLUSTERS = 5

# =============================
# EXCLUDED-CLASS UNDERSAMPLING (paper Section 2.6)
# =============================
# KEEP_RATIO: fraction of the Excluded training records retained. "auto" instead keeps
# TARGET_NEG_PER_POS Excluded records per Included record (counted after oversampling).
KEEP_RATIO = 0.20
TARGET_NEG_PER_POS = 1.0
DIST_PERCENTILE = 20       # "near Included" = within the 20th percentile of nearest-Included distances
BASE_MIN_KEEP_FRAC = 0.30  # floor for clusters that are not rare
RARE_Q = 0.25              # clusters in the smallest 25% by size are "rare"...
RARE_MIN_FRAC = 0.30       # ...and keep at least 30% of their records
BIG_Q = 0.75               # clusters in the largest 25% by size are "big"
CAP_BIGGEST_FRAC = 0.05    # largest cluster capped at 5% of itself
CAP_OTHER_BIG_FRAC = 0.20  # other big clusters capped at 20%
CLOSE_FRAC = 0.90          # within a cluster: 90% closest to Included, 10% random
MIN_KEEP_PER_CLUSTER = 1

# =============================
# INCLUDED-CLASS OVERSAMPLING (paper Section 2.2)
# =============================
N_PARAPHRASES = 2
PARAPHRASE_MODEL = "humarin/chatgpt_paraphraser_on_T5_base"
PARAPHRASE_PREFIX = "paraphrase: "
PARAPHRASE_NUM_BEAMS = 10
PARAPHRASE_BEAM_GROUPS = 5
PARAPHRASE_DIVERSITY_PENALTY = 3.0
PARAPHRASE_MAX_LEN = 256   # tokens per sentence; the title and each abstract sentence are paraphrased separately

SMOTE_K = 3
SMOTE_PER_POSITIVE = 2     # synthetic samples per Included record, matching the two paraphrases

# =============================
# CLASSIFIER + LOSS (paper Sections 2.3-2.4)
# =============================
BERT_NAME = "bert-base-uncased"
MAX_LEN = 512
BATCH_SIZE = 2
EPOCHS = 4
LR = 1e-5
DROPOUT = 0.5
FOCAL_GAMMA = 1.8
# DAF weights for Excluded samples, one per cluster. "auto" scales them linearly from 1.0
# (cluster farthest from the Included records) to DAF_MAX_WEIGHT (closest), or a list with one
# weight per cluster.
DAF_CLUSTER_WEIGHTS = "auto"
DAF_MAX_WEIGHT = 3.4
PROB_THRESHOLD = 0.5       # binary Included/Excluded decision

# Human-in-the-loop dispositions shown by the app (paper Section 2.8), applied to the logit
INCLUDE_LOGIT = 0.5        # logit >= 0.5  -> Included
EXCLUDE_LOGIT = -0.5       # logit <= -0.5 -> Excluded; in between -> Manual Screening Required

# =============================
# EXPERIMENT STAGES
# =============================
STAGES = {
    1: dict(name="1-Baseline", model="bert", undersampler="kmeans", oversampler="none", loss="focal"),
    2: dict(name="2-Oversampling screen", model="bert", undersampler="kmeans", oversampler="paraphrase", loss="focal"),
    3: dict(name="3-Alternative undersampler", model="bert", undersampler="spectral", oversampler="paraphrase", loss="focal"),
    4: dict(name="4-Enhanced architecture", model="bert_cnn", undersampler="spectral", oversampler="paraphrase", loss="focal"),
    5: dict(name="5-Alternative oversampler", model="bert_cnn", undersampler="spectral", oversampler="smote", loss="focal"),
    6: dict(name="6-Best-performing configuration", model="bert_cnn", undersampler="spectral", oversampler="paraphrase", loss="daf"),
}
FINAL_STAGE = 6            # configuration used for the app model and the temporal update test

# =============================
# SMOKE TEST (--smoke): runs the whole pipeline in minutes on a CPU with a tiny BERT
# =============================
SMOKE = dict(bert_name="prajjwal1/bert-tiny", tokenizer_name="bert-base-uncased", max_len=64, epochs=1, batch_size=8)
SMOKE_RECORDS = 300
SMOKE_DIR = OUTPUT_DIR / "smoke"
