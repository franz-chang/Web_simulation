# WebSim: An Interactive Simulation Platform for Recommender Systems

![What is WebSim](Method.png "WebSim Platform")

`WebSim` is a Flask-based local recommender-system simulation platform that provides two interaction pages:

- Grid page (`/`): an M x N card layout supporting clicks and pagination; it primarily simulates browser-based web browsing.
- Swipe page (`/swipe`): vertical swiping (including keyboard up/down keys) to browse recommendations; it primarily simulates short-video browsing on mobile devices.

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
cd ~/WebSim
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

More dataset matchings are being added continuously.

## Quick Start

### 1) Launch Flask Directly

```bash
cd ~/WebSim
PORT=19001 python3 app.py
```

Then visit:

- Grid page: `http://127.0.0.1:19001/`
- Swipe page: `http://127.0.0.1:19001/swipe`
- Health check: `http://127.0.0.1:19001/health`

### 2) Launch the Swipe Page via Script (Recommended)

```bash
cd ./WebSim
./scripts/run_swipe_page.sh
./scripts/stop_swipe_page.sh
```

Default addresses:

- `http://127.0.0.1:19002/swipe`
- `http://127.0.0.1:19002/health`

Optional environment variables:

```bash
HOST=127.0.0.1 PORT=19002 LOG_FILE=web.log OPEN_BROWSER=1 ./scripts/run_swipe_page.sh
PORT=19002 ./scripts/stop_swipe_page.sh
```

Notes:

- `OPEN_BROWSER=0/false/no` disables automatically opening the browser
- If `LOG_FILE` is a relative path, it is resolved relative to the project root

## API Overview

### `GET /health`

Returns the service status, the list of available models for each dataset, and the default model.

### `GET /api/init?dataset_key=...&model_name=...`

Initializes a session and returns the first screen of random cards (4 by default).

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

### Training a Single Model

```bash
cd ~/WebSim
python3 train_sasrec.py   --dataset-dir ~/WebSim_Dataset/MM-ML-1M-main --output-model artifacts/sasrec_ml1m.pt   --epochs 10 --eval-ks 10,20
python3 train_lightgcn.py --dataset-dir ~/WebSim_Dataset/MM-ML-1M-main --output-model artifacts/lightgcn_ml1m.pt --epochs 30 --eval-ks 10,20
python3 train_multvae.py  --dataset-dir ~/WebSim_Dataset/MM-ML-1M-main --output-model artifacts/multvae_ml1m.pt  --epochs 30 --eval-ks 10,20
```

Other training scripts:

- `train_poprec.py`
- `train_bprmf.py`
- `train_gru4rec.py`
- `train_bert4rec.py`

### One-Click Training of All Seven Models on Amazon_MM_2018

```bash
cd ~/WebSim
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

- `PORT` (default `19001`; scripts typically use `19002`)
- `FLASK_SECRET_KEY`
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

- `scripts/run_service.sh`: launch the Flask service in the foreground (default port `19002`)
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
