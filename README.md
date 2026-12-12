# WebSim: An Interactive Simulation Platform for Recommender Systems

![What is WebSim](Method.png "WebSim Platform")

`WebSim` is a Flask-based local recommender-system simulation platform that provides two interaction pages:

- Grid page (`/`): four columns and two rows (8 cards per page) supporting clicks and pagination; it primarily simulates browser-based web browsing.
- Swipe page (`/swipe`): vertical swiping (including keyboard up/down keys) to browse recommendations; the Like button records a positive interaction and updates the feed.

The service currently supports 3 datasets and 7 recommender models, records per-session exposure/click statistics, and displays ratings and popularity in real time.

## Update Log

- 2026.04.24 — Added a comment bar under each item; each comment can be liked.

## Current Datasets and Models

- Datasets:
  - `ml1m` (MovieLens-1M)
  - `amazon_all_beauty`
  - `amazon_magazine_subscriptions`
- Recommender models:
  - `sasrec`
  - `lightgcn`
  - `multvae`
  - `poprec`
  - `bprmf`
  - `gru4rec`
  - `bert4rec`
- Core backend endpoints:
  - `GET /health`
  - `GET /api/init`
  - `POST /api/select`
  - `POST /api/next`
  - `POST /api/session/end`
  - `GET /poster/<dataset_key>/<item_id>`

## Directory Structure

- `app.py`: Flask entry point and API
- `recommender.py`: dataset-directory resolution, model-engine wrappers, card generation
- `dataset_utils.py`: training-data loading (MovieLens/Amazon)
- `train_*.py`: training scripts for the 7 models
- `templates/` + `static/`: frontend pages and scripts
- `scripts/`: launch, stop, batch-training, and maintenance scripts
- `artifacts/`: model weights and training logs
- `docs/`: system diagrams and UML documents

## Getting Started: Environment Setup

```bash
git clone https://github.com/franz-chang/Web_simulation.git
cd Web_simulation
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Current dependencies in `requirements.txt`:

- `flask==3.0.2`
- `torch>=2.6.0`
- `pandas>=2.2.0`
- `numpy>=1.26.0`

## Data Preparation

By default, the service automatically searches the following directories (each can be overridden via environment variables):

- `../WebSim_Dataset/MM-ML-1M-main`
- `../WebSim_Dataset/Amazon_MM_2018/All_Beauty`
- `../WebSim_Dataset/Amazon_MM_2018/Magazine_Subscriptions`

The datasets are not stored in this Git repository. For the deployed MovieLens
models, provide `MM-ML-1M-main` with `ratings.dat`, `movies_details_clean.csv`,
and `posters/`; set `ML1M_DATASET_DIR` if it is elsewhere. The seven active
MovieLens model weights are versioned under `artifacts/`.

## Quick Start

### 1) Launch Flask Directly

```bash
ML1M_DATASET_DIR=/path/to/MM-ML-1M-main PORT=19001 python3 app.py
```

Then visit:

- Grid page: `http://127.0.0.1:19001/`
- Swipe page: `http://127.0.0.1:19001/swipe`
- Health check: `http://127.0.0.1:19001/health`

### 2) Launch the Swipe Page via Script (Recommended)

```bash
./scripts/run_swipe_page.sh
./scripts/stop_swipe_page.sh
```

Default addresses:

- `http://127.0.0.1:19003/swipe`
- `http://127.0.0.1:19003/health`

Optional environment variables:

```bash
HOST=127.0.0.1 PORT=19003 LOG_FILE=web.log OPEN_BROWSER=1 ./scripts/run_swipe_page.sh
PORT=19003 ./scripts/stop_swipe_page.sh
```

Notes:

- `OPEN_BROWSER=0/false/no` disables automatically opening the browser
- If `LOG_FILE` is a relative path, it is resolved relative to the project root

## API Overview

### `GET /health`

Returns the service status, the list of available models for each dataset, and the default model.

### `GET /api/init?dataset_key=...&model_name=...`

Initializes a session and returns the first screen of 8 random cards.

### `POST /api/select`

Updates the interaction history with the clicked item and returns the first page of recommendations. Example request body:

```json
{
  "movie_id": "296",
  "dataset_key": "ml1m",
  "model_name": "sasrec"
}
```

### `POST /api/next`

Advances to the next page of recommendations. Example request body:

```json
{
  "dataset_key": "ml1m"
}
```

### `POST /api/session/end`

Cleans up the current session's statistics and history state.

## Training Models

For MovieLens, training treats ratings of 4 or 5 as positive interactions. Ratings
of 1–3 are excluded before building user sequences. Model weights trained with
older versions of `dataset_utils.py` must be retrained to use this rule.

The MovieLens deployment in this directory uses `bert4rec` as its default
personalized recommender and `poprec` as a popularity baseline. The
initial screen is sampled from items present in at least one loaded model vocabulary;
recommendations begin after the first click.
Its data directory is `../WebSim_Dataset/MM-ML-1M-main`, including
`movies_details_clean.csv` and `posters/`. The web catalog excludes entries
without a poster, description, or rating count; model training still uses the
full positive-interaction sequences.

The seven MovieLens weights were retrained on this dataset on 2026-12-12
(6,034 users, 3,533 trained items). Their next-item test results use the same
chronological holdout and are offline metrics, not webpage click rates.
The results below were produced with Python 3.10 and PyTorch 2.5.1 on a GPU
server. The committed artifacts also load in the local macOS Python 3.12
environment used for deployment.

| Model | Epochs | Best epoch | HR@10 | NDCG@10 | HR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PopRec | n/a | n/a | 0.0400 | 0.0188 | 0.0723 |
| BPR-MF | 250 | 248 | 0.0318 | 0.0139 | 0.0655 |
| GRU4Rec | 120 | 34 | 0.1528 | 0.0800 | 0.2284 |
| BERT4Rec | 250 | 233 | 0.1704 | 0.0885 | 0.2610 |
| SASRec | 120 | 98 | 0.0421 | 0.0200 | 0.0746 |
| LightGCN | 120 | 109 | 0.0396 | 0.0186 | 0.0731 |
| Mult-VAE | 150 | 133 | 0.0631 | 0.0308 | 0.1197 |

PopRec has no trainable epochs. The listed epoch-based models were trained
longer after the initial 2026-12-12 run, and each artifact stores the checkpoint
with the best validation HR@10. Extra epochs did not improve test HR@10 for
every model.

### Training a Single Model

```bash
python train_bert4rec.py \
  --dataset-dir /path/to/MM-ML-1M-main \
  --output-model artifacts/bert4rec_ml1m_long250_20261212.pt \
  --epochs 250 --eval-ks 10,20
```

Other training scripts:

- `train_poprec.py`
- `train_bprmf.py`
- `train_gru4rec.py`
- `train_bert4rec.py`
- `train_sasrec.py`
- `train_lightgcn.py`
- `train_multvae.py`

### One-Click Training of All Seven Models on Amazon_MM_2018

```bash
./scripts/train_amazon_all_beauty_all.sh ~/WebSim_Dataset/Amazon_MM_2018/All_Beauty
./scripts/train_amazon_magazine_subscriptions_all.sh ~/WebSim_Dataset/Amazon_MM_2018/Magazine_Subscriptions
```

Or use the generic script:

```bash
./scripts/train_amazon_mm2018_all.sh <dataset_dir> <model_suffix>
```

For example:

```bash
./scripts/train_amazon_mm2018_all.sh ~/WebSim_Dataset/Amazon_MM_2018/All_Beauty amazon_all_beauty
```

Trained models are saved to `artifacts/*.pt`.

The number of training epochs for each model can be overridden via environment variables:

- `SASREC_EPOCHS`
- `LIGHTGCN_EPOCHS`
- `MULTVAE_EPOCHS`
- `BPRMF_EPOCHS`
- `GRU4REC_EPOCHS`
- `BERT4REC_EPOCHS`

## Environment Variables (Server)

### Data Directories

- `ML1M_DATASET_DIR`
- `AMAZON_ALL_BEAUTY_DATASET_DIR`
- `AMAZON_MAGAZINE_SUBSCRIPTIONS_DATASET_DIR`
- `DEFAULT_DATASET_KEY` (default: `ml1m`)

### Service

- `PORT` (default `19001` when running `app.py` directly; scripts use `19003`)
- `FLASK_SECRET_KEY`
- `WEBSIM_PYTHON_BIN` (optional service interpreter override; on this server the scripts use `../.venvs/crs-break-moviebot/bin/python`)
- `WEBSIM_INIT_RANDOM_SEED` (random seed for the initial sampling; default `42`)

### Model Weight Paths

- ML1M supports:
  - `SASREC_ML1M_MODEL_PATH` (or `SASREC_MODEL_PATH`)
  - `LIGHTGCN_ML1M_MODEL_PATH` (or `LIGHTGCN_MODEL_PATH`)
  - `MULTVAE_ML1M_MODEL_PATH` (or `MULTVAE_MODEL_PATH`)
  - `POPREC_ML1M_MODEL_PATH` (or `POPREC_MODEL_PATH`)
  - `BPRMF_ML1M_MODEL_PATH` (or `BPRMF_MODEL_PATH`)
  - `GRU4REC_ML1M_MODEL_PATH` (or `GRU4REC_MODEL_PATH`)
  - `BERT4REC_ML1M_MODEL_PATH` (or `BERT4REC_MODEL_PATH`)
- Amazon datasets use the corresponding prefixed variables, e.g.:
  - `SASREC_AMAZON_ALL_BEAUTY_MODEL_PATH`
  - `LIGHTGCN_AMAZON_MAGAZINE_SUBSCRIPTIONS_MODEL_PATH`

## scripts Overview

- `scripts/run_service.sh`: launch the Flask service in the foreground (default port `19003`)
- `scripts/run_swipe_page.sh`: launch the service in the background, with health checks and optional auto-open browser
- `scripts/stop_swipe_page.sh`: stop the service on a given port
- `scripts/quit_service.sh`: alias of `stop_swipe_page.sh`
- `scripts/train_amazon_mm2018_all.sh`: generic seven-model training for Amazon_MM_2018
- `scripts/train_amazon_all_beauty_all.sh`: entry point for seven-model training on All_Beauty
- `scripts/train_amazon_magazine_subscriptions_all.sh`: entry point for seven-model training on Magazine_Subscriptions
- `scripts/train_amazon_mi_all.sh`: legacy three-model training script for Amazon Musical Instruments
- `scripts/train_amazon_cds_all.sh`: legacy three-model training script for Amazon CDs (falls back to MI when CDs is not found)
- `scripts/monitor_train_progress.sh`: output training-progress logs every 5 minutes
- `scripts/commit.sh`: `git add -A` + `commit` + `pull --rebase` + `push`

The project root also provides compatibility entry points:

- `run_service.sh` (forwards to `scripts/run_service.sh`)

## docs

The `docs/` directory provides UML and system-diagram documents, including:

- `websim_system_uml.pdf`
- `software_engineering_diagrams.md`
- `UML_web_sim.pdf`

## FAQ

### 1) `available_models` is empty for some dataset in `/health`

The corresponding weight file does not exist or its path is incorrect. Check `artifacts/*.pt` or the model-path environment variables.

### 2) Dataset path not found

First verify that the default directory structure exists; if your paths differ, specify them explicitly via the data-directory environment variables.

### 3) Recommendations look random

When the selected model is unavailable, the backend falls back to random samples; the current model availability is reflected in the frontend state.

## Notes

- `task.yaml` is reserved for upper-level batch simulation/scheduling pipelines; the web service itself does not depend on this file to start.
- `artifacts/` contains weights and logs from multiple batches, which can be distinguished by the dataset and experiment-batch suffixes in their filenames.
