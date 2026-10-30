# Automating Title–Abstract Screening for Scoping Review Updates Under Extreme Class Imbalance

Code accompanying the paper *Automating Title–Abstract Screening for Scoping Review Updates Under
Extreme Class Imbalance: Semantic Sampling and Distribution-Aware Focal Learning* (Houshmand,
Mahmoodi, Ghulam, Whiting, Dutta, Rouhani).

The framework combines a hybrid BERT–CNN classifier, semantic clustering-based undersampling of
the Excluded class and a Distribution-Aware Focal (DAF) loss. The number of clusters, the
neighbourhood graph, the undersampling budget, the DAF cluster weights and focusing parameter,
the training length and the screening thresholds are derived from each dataset. A graphical
application converts the classifier output into three screening dispositions: Included,
Excluded, or Manual Screening Required.

## Repository layout

| Folder | Contents |
|---|---|
| `adaptive/` | The data-adaptive framework (paper Sections 2.1–2.8) and the screening application |
| `manual/` | The same pipeline with manually configured hyperparameters (K = 5, ten-neighbour graph, 20% retention, γ = 1.8, four epochs, fixed thresholds), used for the comparison in Section 3.4 |
| `experiments/` | Dataset preparation, temporal and holdout evaluations, ablations, the TF-IDF + logistic regression baseline, statistics, figures and tables |

### `adaptive/`

| File | Purpose |
|---|---|
| `config.py` | Data locations, evaluation protocol, screening requirements (95% recall / 95% precision), model and optimiser settings, experiment stages and ablations |
| `screening/data.py` | Loading, cleaning and labelling of a screening export |
| `screening/embeddings.py` | GloVe document embeddings (NLTK tokenisation, WordNet lemmatisation, stop-word removal) |
| `screening/undersampling.py` | Spectral clustering (connected kNN graph, eigengap) and Excluded-class undersampling (Included-region radius τ, hard negatives, square-root top-up) |
| `screening/adaptive.py` | Focusing parameter γ = ln(1 + IR), DAF cluster weights, input length, validation-based screening thresholds |
| `screening/losses.py` | Focal loss and DAF loss |
| `screening/oversampling.py` | T5 paraphrase generation and SMOTE |
| `screening/models.py` | BERT and hybrid BERT–CNN classifiers |
| `screening/training.py` | Tokenisation, training loop with validation-based epoch selection, inference |
| `screening/pipeline.py` | One complete run: split, validation split, undersampling, oversampling, training, thresholds, evaluation |
| `screening/metrics.py` | Screening metrics and human-in-the-loop dispositions |
| `01_prepare_data.py` … `05_plot_clusters.py` | Step-by-step scripts (prepare, paraphrase, holdout runs, final model and temporal test, cluster figure) |
| `app/screening_app.py` | PyQt5 screening application (Figure 4) |

### Experiment stages and ablations (`adaptive/config.py`)

| Stage | Configuration |
|---|---|
| 6 | Full configuration: spectral undersampling, T5 paraphrases, BERT–CNN, DAF loss |
| 4 | DAF loss replaced by focal loss |
| 7 | Random undersampling with the same retention budget |
| 8 | Without oversampling |
| 9 | Without CNN (BERT only) |
| 10 | Without undersampling (all Excluded training records retained) |

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # GPU build; omit the index for CPU
pip install -r requirements.txt
```

GloVe vectors (`glove-wiki-gigaword-100`), `bert-base-uncased` and the T5 paraphraser
(`humarin/chatgpt_paraphraser_on_T5_base`) are downloaded automatically on first use.

## Data

The datasets are not included in this repository. Place them as follows (or pass the paths to
`prepare_datasets.py` with `--park-historical`, `--park-update` and `--cochrane-dir`):

| Path | Contents |
|---|---|
| `experiments/data/raw/park_historical.xlsx` | National-park accessibility review: Title, Abstract, Date, `Label- relate to park accessibility` (1 = Included) |
| `experiments/data/raw/park_update_2025.xlsx` | 2025 update records, sheet `unsorted `: Title, Abstract, `Actual Label` (Included / Likely Included = Included) |
| `experiments/data/raw/cochrane/*.csv` | Cochrane reviews: `Title_Abstract` ("[TIT] … [ABS] …"), `Publication Year`, `included` |

The Cochrane screening data are described in reference [33] of the paper.

## Reproducing the results

All commands are run from `experiments/`.

```bash
cd experiments
python prepare_datasets.py      # data/park.xlsx, data/cochrane/*.csv, data/summary.csv (Table 1)
python run_queue.py             # every experiment, in order; safe to stop and restart
```

`run_queue.py` runs three phases (`--phase A B C`, `--only <dataset>` for a subset):

| Phase | Experiments | Paper |
|---|---|---|
| A | Park: temporal 80/20 test (adaptive, focal loss, manual configuration), 2025 update set, ablations (stages 7–10) | Tables 2 and 5, Sections 3.2 and 3.4 |
| B | 22 Cochrane reviews: temporal 80/20 test (adaptive and focal loss); manual configuration on CD013042 | Tables 3–5 |
| C | Holdout 50/50: park (seeds 42–46), Cochrane reviews (seed 42) | Section 3.2, Table A2 |

Single runs use `run.py`, for example:

```bash
python run.py --version adaptive --dataset park --experiment time80 04_train_final_model.py
python run.py --version adaptive --dataset park --experiment time80_s8 04_train_final_model.py --stage 8
python run.py --version adaptive --dataset park 03_run_experiments.py --stages 6 --seeds 5
python run.py --version manual --dataset park --experiment time80 04_train_final_model.py
```

Results are written to `experiments/runs/<dataset>/<version>/<experiment>/`. The temporal cutoff
year of each dataset (Section 2.7, Table A1) is stored in `runs/<dataset>/time80_split.json`.

### Analyses, tables and figures

```bash
python summarize.py             # results_summary.md and results_*.csv (incl. the park ablation, Table 2)
python analyze.py               # TF-IDF + LR baseline (Section 2.9), pooled results with cluster-bootstrap CIs,
                                # Wilcoxon signed-rank tests, AUC, average precision, WSS (Tables 3, 4, A2, A3)
python workload.py              # screening workload by decision category (Table 6)
python make_workload_docx.py    # Table 6 as workload.docx
python make_results_docx.py     # all result tables as results.docx
python plot_park_clusters.py time80   # Figure 3: park clusters before and after undersampling
python park_cluster_check.py    # Excluded-class rejection per semantic cluster (Section 3.3)
```

## Screening application

Train a model and export it for the application, then start the application:

```bash
cd adaptive
python 01_prepare_data.py
python 02_generate_paraphrases.py
python 04_train_final_model.py --update-from-year 0     # train on every record
python app/screening_app.py
```

Set `DATA_PATH` in `adaptive/config.py` to the screening export (columns Title, Abstract,
Publication Year, Screening Title, Screening Abstract). The application reads an Excel or CSV file
with Title and Abstract columns and assigns each record Included, Excluded or Manual Screening
Required (Section 2.8); the results can be saved to Excel.

## Reproducibility

Random seeds are fixed at 42 (holdout seeds 42–46). Results were produced with Python 3.11,
PyTorch 2.8 (CUDA 12.6), transformers 4.55, scikit-learn 1.5 and gensim 4.3 on a single NVIDIA
GPU. GPU non-determinism can cause small differences between runs.

## Citation

If you use this code, please cite the paper (citation details to be added on publication).
