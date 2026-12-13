# WebSim

**WebSim** is a local recommendation demo built with Flask and PyTorch. It shows illustrated movie or product cards, records simulated browsing actions, and lets you compare seven recommendation models in the same interface.

![WebSim system overview](Method.png)

## What you can do

- Browse the **grid page** at `/`: eight cards per page, arranged in four columns and two rows on desktop. Click a card to update the recommendation history, then page through the resulting list.
- Browse the **swipe page** at `/swipe`: move vertically through cards and use **Like** as positive feedback.
- Switch between **PopRec, BPR-MF, GRU4Rec, BERT4Rec, SASRec, LightGCN, and Mult-VAE**. BERT4Rec is the default when its weights are available.
- Switch among `ml1m`, `amazon_all_beauty`, and `amazon_magazine_subscriptions` when their data and model files are installed.
- See item ratings, a session heat indicator, comments, and comment likes. The heat indicator combines a historical baseline with simulated page impressions and clicks; it is not a recommendation score.

The first grid page is a random set of eight eligible items. **Model recommendations begin after you click an item**. Switching models or datasets resets that session's recommendation history. `/api/next` pages through the current ranked list; it cannot advance the initial random page.

## Quick start with MovieLens

### 1. Install dependencies

Use Python 3.10 or newer. PyTorch installation may depend on your operating system and accelerator.

```bash
git clone https://github.com/franz-chang/Web_simulation.git
cd Web_simulation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Provide the data

The MovieLens dataset and poster images are **not included** in this repository. Set `ML1M_DATASET_DIR` to a directory containing:

```text
MM-ML-1M-main/
├── ratings.dat
├── movies_details_clean.csv
└── posters/
```

`ratings.dat` supplies user interactions. `movies_details_clean.csv` and `posters/` supply the illustrated catalog used by the web pages. The catalog hides entries without a poster, description, or rating count. A plain MovieLens-1M download without these enriched files will not reproduce the illustrated page.

The seven active MovieLens checkpoints are included under `artifacts/`; `artifacts/*_ml1m.pt` are links to the selected checkpoint files. You do **not** need to train them to try the MovieLens demo. Keep the linked checkpoint files in place when copying the project.

### 3. Start and check the service

```bash
ML1M_DATASET_DIR=/absolute/path/to/MM-ML-1M-main PORT=19001 python app.py
```

Open [the grid page](http://127.0.0.1:19001/) or [the swipe page](http://127.0.0.1:19001/swipe). Check [health](http://127.0.0.1:19001/health) if the page is empty. For `ml1m`, `available_models` should list the installed models and the response should have no dataset `error`. A top-level `"status": "ok"` only means the Flask service responded; inspect the per-dataset entry too.

The app also looks for `../WebSim_Dataset/MM-ML-1M-main` relative to the repository. An explicit `ML1M_DATASET_DIR` is recommended for other layouts.

### Background launch

The launcher uses port `19003` by default and opens `/swipe` in a browser. Point it at the virtual environment created above:

```bash
ML1M_DATASET_DIR=/absolute/path/to/MM-ML-1M-main \
WEBSIM_PYTHON_BIN="$PWD/.venv/bin/python" \
OPEN_BROWSER=1 ./scripts/run_swipe_page.sh

PORT=19003 ./scripts/stop_swipe_page.sh
```

Set `OPEN_BROWSER=0` for a headless host. `scripts/run_service.sh` runs the same service in the foreground on port `19003`. `HOST`, `PORT`, and `LOG_FILE` configure the background launcher; `WEBSIM_PYTHON_BIN` selects its interpreter.

## Datasets and model files

| Dataset key | Data directory variable | Default location relative to repository | Model weights |
| --- | --- | --- | --- |
| `ml1m` | `ML1M_DATASET_DIR` | `../WebSim_Dataset/MM-ML-1M-main` | Seven selected checkpoints committed in `artifacts/` |
| `amazon_all_beauty` | `AMAZON_ALL_BEAUTY_DATASET_DIR` | `../WebSim_Dataset/Amazon_MM_2018/All_Beauty` | Supply or train separately |
| `amazon_magazine_subscriptions` | `AMAZON_MAGAZINE_SUBSCRIPTIONS_DATASET_DIR` | `../WebSim_Dataset/Amazon_MM_2018/Magazine_Subscriptions` | Supply or train separately |

Amazon data and active checkpoint files are not bundled. Historical checkpoints exist under `artifacts/backups/`, but the app does not load them automatically. The dataset options appear in the interface, but they only become usable when their directories and compatible weights are present. `/health` reports `available_models` separately for each dataset.

To override an active checkpoint, set `<MODEL>_ML1M_MODEL_PATH` (for example, `BERT4REC_ML1M_MODEL_PATH`). MovieLens also accepts `<MODEL>_MODEL_PATH`. Amazon variants use dataset-specific names such as `SASREC_AMAZON_ALL_BEAUTY_MODEL_PATH`. See `DATASET_CONFIGS` in `app.py` for the full mapping.

Other configuration:

| Variable | Purpose |
| --- | --- |
| `DEFAULT_DATASET_KEY` | Initial dataset; defaults to `ml1m` |
| `PORT` | Flask port; defaults to `19001` with `app.py`, `19003` with the scripts |
| `FLASK_SECRET_KEY` | Stable Flask session signing key across restarts |
| `WEBSIM_INIT_RANDOM_SEED` | Initial catalog sampling seed; defaults to `42` |

## How recommendations work

1. `/api/init` samples eight eligible cards and starts a fresh browsing session.
2. Clicking a card calls `/api/select`. The chosen item is appended to the session history, capped at the most recent 20 items.
3. The selected model ranks candidates. The backend removes items that cannot be shown in the catalog, removes duplicates, and keeps up to 200 IDs for pagination.
4. `/api/next` returns the next eight cards from that list.

If a requested model is unavailable, the backend selects its available default. If no model can produce usable catalog items, the recommender falls back to a random catalog sample. Check `/health` and the `model_name` or `mode` returned by the API when investigating unexpected results.

The interaction counters describe activity in this simulation. They do not measure how real users would react to the recommendations.

## API example

The API uses a Flask session cookie. Keep the same cookie jar across requests:

```bash
BASE=http://127.0.0.1:19001
curl -sS "$BASE/health"
curl -sS -c /tmp/websim-cookie.txt \
  "$BASE/api/init?dataset_key=ml1m&model_name=bert4rec"
curl -sS -b /tmp/websim-cookie.txt -c /tmp/websim-cookie.txt \
  -H 'Content-Type: application/json' \
  -d '{"dataset_key":"ml1m","model_name":"bert4rec","movie_id":"296"}' \
  "$BASE/api/select"
curl -sS -b /tmp/websim-cookie.txt -c /tmp/websim-cookie.txt \
  -H 'Content-Type: application/json' -d '{"dataset_key":"ml1m"}' \
  "$BASE/api/next"
```

Use an item ID returned by `/api/init` in place of `296` if that movie is not in your catalog. Other routes include `POST /api/session/end`, `GET /poster/<dataset_key>/<item_id>`, and the comment endpoints in `app.py`.

## Training and offline results

For MovieLens training, only ratings **4 or 5** count as positive interactions. Events are ordered by timestamp within each user. The reported next-item evaluation uses a chronological holdout: the last event for test and the preceding event for validation. Checkpoints were chosen using validation HR@10, then evaluated on test data. These are offline ranking metrics, **not** webpage click-through or online recommendation performance.

The selected MovieLens runs were trained on 2026-12-12 using 6,034 users and 3,533 trained items. Epoch counts below are the configured maximum; “best epoch” is the checkpoint selected on validation data.

| Model | Epochs | Best epoch | Test HR@10 | Test NDCG@10 | Test HR@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PopRec | — | — | 0.0400 | 0.0188 | 0.0723 |
| BPR-MF | 250 | 248 | 0.0318 | 0.0139 | 0.0655 |
| GRU4Rec | 120 | 34 | 0.1528 | 0.0800 | 0.2284 |
| BERT4Rec | 250 | 233 | **0.1704** | **0.0885** | **0.2610** |
| SASRec | 120 | 98 | 0.0421 | 0.0200 | 0.0746 |
| LightGCN | 120 | 109 | 0.0396 | 0.0186 | 0.0731 |
| Mult-VAE | 150 | 133 | 0.0631 | 0.0308 | 0.1197 |

PopRec is a nonparametric popularity baseline. The model with the most epochs is not necessarily the best checkpoint. The web catalog can be smaller than the training vocabulary because the page requires usable metadata and posters.

To train a new BERT4Rec checkpoint:

```bash
python train_bert4rec.py \
  --dataset-dir /absolute/path/to/MM-ML-1M-main \
  --output-model artifacts/bert4rec_ml1m_new.pt \
  --epochs 250 --eval-ks 10,20

BERT4REC_ML1M_MODEL_PATH="$PWD/artifacts/bert4rec_ml1m_new.pt" \
ML1M_DATASET_DIR=/absolute/path/to/MM-ML-1M-main python app.py
```

The other entry points are `train_poprec.py`, `train_bprmf.py`, `train_gru4rec.py`, `train_sasrec.py`, `train_lightgcn.py`, and `train_multvae.py`. For Amazon data, `scripts/train_amazon_mm2018_all.sh <dataset_dir> <model_suffix>` trains all seven; `scripts/train_amazon_all_beauty_all.sh` and `scripts/train_amazon_magazine_subscriptions_all.sh` provide dataset-specific wrappers. Their epoch counts can be set with `BPRMF_EPOCHS`, `GRU4REC_EPOCHS`, `BERT4REC_EPOCHS`, `SASREC_EPOCHS`, `LIGHTGCN_EPOCHS`, and `MULTVAE_EPOCHS`.

## Repository map

| Path | Contents |
| --- | --- |
| `app.py` | Flask pages, session state, API, comments, and impression counters |
| `recommender.py` | Catalog loading, model integration, and recommendation filtering |
| `dataset_utils.py` | MovieLens and Amazon interaction loading |
| `train_*.py` | Model training entry points |
| `templates/`, `static/` | Grid and swipe interfaces |
| `artifacts/` | Selected MovieLens weights and run artifacts |
| `scripts/` | Service lifecycle and batch training helpers |
| `tests/` | Backend regression tests |
| `docs/` | System diagrams and UML documents |

Run the backend tests with `python -m unittest discover -s tests -v`. The raw datasets are separate from this repository.
