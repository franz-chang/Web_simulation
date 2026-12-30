# WebSim

**WebSim** is a local recommendation demo built with Flask and PyTorch. It shows illustrated movie or product cards, records simulated browsing actions, and lets you compare seven recommendation models in the same interface.

![WebSim system overview](Method.png)

## What you can do

- Browse the **grid page** at `/`: eight cards per page, arranged in four columns and two rows on desktop. Click a card to update the recommendation history, then page through the resulting list.
- Browse the **swipe page** at `/swipe`. Swipe up on the poster for the next item, swipe down to go back, or use the arrow keys. **Like** starts a new ranking. **Dislike** records negative feedback and hides the item for the rest of this session.
- Click or slide the sun and moon switch in the header to change the theme without restarting the feed. Grid and Swipe share the choice in this browser on the same site. The first visit uses dark mode.
- Switch between **PopRec, BPR-MF, GRU4Rec, BERT4Rec, SASRec, LightGCN, and Mult-VAE**. BERT4Rec is the default when its weights are available.
- Switch among `ml1m`, `amazon_all_beauty`, and `amazon_magazine_subscriptions` when their data and model files are installed.
- Compare decisions on precomputed pages at `/replay` when a panel is configured.
- Select the speech bubble beside a title to see the full synopsis, post a comment or switch between comments from this session and all sessions. Opening details leaves your recommendations in place.

The default grid starts with eight eligible items. **Personalized recommendations begin after the first selection.** Switching datasets or models starts a new session.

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
├── movies.dat
├── ratings.dat
├── movies_details_clean.csv
└── posters/
```

`ratings.dat` supplies user interactions. `movies_details_clean.csv` and `posters/` supply the illustrated catalog used by the web pages. The catalog hides entries without a poster, description, or rating count. A plain MovieLens-1M download without these enriched files will not reproduce the illustrated page.

Each of the seven MovieLens models has one ready-to-use checkpoint at `artifacts/<model>_ml1m.pt`. You can run the demo without training.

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
| `WEBSIM_INIT_RANDOM_SEED` | Optional cold-start seed. A query seed overrides this value. By default each session draws a fresh seed. |
| `WEBSIM_TRACE_DB` | SQLite trace path, default `instance/traces.sqlite3` |
| `WEBSIM_COOKIE` | Set a different cookie name for each parallel service on one hostname |
| `FAIR_PANEL` | Optional path to a frozen MovieLens replay panel |

## Measurement and replay

### Live browsing

The initial pool contains displayable items that the requested model can encode. Cold start is reported as `actual_model=random` and `mode=cold_start`. The configured model is in `model_name`. After a click or swipe like, WebSim ranks from the last 20 selections, filters unavailable and previously selected items, and keeps the first 200 in model order. The UI pages through that list without adding clicks. A swipe like advances to the first item of the new list. Moving back within a list creates a new page occurrence. Pagination does not reset session counters.

Explicitly requesting an unknown model returns an error. Inference errors and insufficient candidates fail the action without advancing the history. The interactive API uses the selected engine directly. The lower-level legacy `recommend_ids` function can still use defaults unless called with `strict=True`. Use strict mode in evaluation code.

The MovieLens grid uses titles, years and genres from `movies.dat`. A film qualifies for enriched details when the release year matches and the normalized title matches a full title or an explicit alternate name. This handles both `Rainmaker, The` and `Seven (Se7en)`. A year mismatch still excludes the film from live recommendations.

For MM-ML-1M, store posters as `posters/<MovieID>_<Title>.jpg` (JPEG and PNG extensions also work). WebSim checks the ID and normalized title on disk against the film details. This prevents a misplaced CSV path from assigning the artwork for #3814 to #3813 and rejects the wrong title on #900. The known soundtrack cover for #37 is excluded by its file hash. A corrected poster with the expected ID and title can be picked up after restart. Direct requests for unverified or unavailable posters return an SVG placeholder. Matching names and years alone cannot verify every image visually.

### Fixed replay

Set `FAIR_PANEL` before launching Flask. Open `/replay?model_name=sasrec&user_index=0&seed=13` with a valid panel assignment. The interface shows four ordered options and the recent history. Click one or explicitly skip. All four must have been exposed. A decision advances to the next recorded prefix. It does not modify the next candidate list. There is no pagination, random filling, extra popularity information, comment stream or target insertion. Use separate browser contexts or cookie jars per participant.

The panel directory contains `manifest.json`, `public/inputs.jsonl` and `public/catalog.json`. Only mount these files for the service. Keep labels and future interactions away from the decision maker. The server reads the panel once per process. Restart with a new database when changing panels. Hashes check file consistency, not the authenticity of a supplied manifest.

- The manifest gives `users`, `steps`, `models`, `seeds`, `provenance[model].sha256` and a `files` mapping from public paths to SHA-256.
- Each input contains `backbone`, zero-based `user_index`, one-based `step`, `history` (20 IDs), `cards` (4 distinct IDs), `skip_allowed` (true) and `key`. The key is SHA-256 of the UTF-8 Python `json.dumps(row_without_key, sort_keys=True)` result. The catalog maps IDs to `title` and `groups`. A synthetic example is in `tests/test_protocol.py`.
- Use a trusted assignment runner. The local demo does not authenticate participants or prevent someone from opening a different assignment. Keep the server on loopback. Compare methods on identical keys and seeds. Report incomplete sessions separately. A later rating outside the slate is not an observed skip.

### Visibility and actions

The grid uses the card body and the swipe view uses its single displayed card. The client requires at least 50% intersection with the viewport for 500 continuous milliseconds in a visible document. The timer resets on a threshold crossing or tab hide. A qualifying card counts once per issued page, including when only part of a grid is viewed. Scroll to expose additional rows. This measures browser visibility, not eye movement. The server checks page age, reported duration and ratio. A programmatic client must supply honest telemetry.

Keep the Flask session cookie across requests. Older clients that posted only an item ID must adopt the page and exposure protocol. `GET /api/init?dataset_key=ml1m&model_name=lightgcn&view=grid&seed=15` issues a fresh page. For replay, also set `mode=fixed` and `user_index`, and choose a panel seed. Every decision POST needs the current `page_id` and a unique `request_id`. Retry a lost response with the exact same payload and endpoint. Reusing that ID for another action, acting on a stale page or choosing an unexposed item is rejected.

| POST endpoint | Additional fields and behavior |
| --- | --- |
| `/api/exposure` | `items` is a list of objects with string `id`, integer `ms` and fractional `ratio` |
| `/api/select`, `/api/like` | `movie_id` on the current grid or swipe card, respectively |
| `/api/dislike` | `movie_id` of the exposed live swipe card. Records a negative and moves to the next available card. |
| `/api/next`, `/api/previous` | Move through the live ranking. Previous is available in swipe mode. |
| `/api/skip` | Record an explicit skip in fixed replay |
| `/api/session/end` | Close the session and retain the event history |

### Private trace export

The SQLite transaction covers the state change, ordered events and cached response. Session reset and completion retain prior events. A client crash may leave an open session. Export and verify the page chain with a fresh destination file.

```bash
umask 077
python trace_export.py instance/traces.sqlite3 session-audit.jsonl
```

Each event records the session, UTC, dataset, view, seed, configured and actual backend, weight fingerprint, panel and page identity, prior history, ordered candidates and exposed IDs. Decision times include browsing and are unsuitable for measuring model inference latency. For a page click rate, divide pages with a click by eligible decision pages. For a card click rate, divide clicks by exposed cards. Separate cold start, personalized navigation, swipe feedback and fixed decisions. Keep rejections, resets and partial sessions in the audit trail. Never commit traces or labels.

For explicit preference data, select exported rows with `event` equal to `like` or `dislike`. The `item` field identifies the movie and `feedback` is +1 or −1 respectively. The `action` field retains the zero-based card position. Navigation and rejected requests carry no preference label. Swipe totals count likes and dislikes separately. Only positive choices enter the model history. Negative items are skipped in both directions and filtered out of later rankings until reset. Original rank numbers are preserved. Disliking the last card returns to the previous available one, or ends the session when the list is exhausted.

For multiple processes on the same host, set the same stable `FLASK_SECRET_KEY` and a local SQLite path. Use a unique database and cookie for separate experiments. Social features are disabled in fixed replay. These logs describe user interactions and should be access-controlled.

### Verification

```bash
python -m unittest discover -s tests -v
# Optional with real MovieLens data, matching weights and a 500-user panel
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tests/real_backends.py
# Optional with playwright-core, an isolated test database, a running test server and Chrome
CHROME_PATH=/path/to/chrome node tests/browser.cjs http://127.0.0.1:19001
```

The browser test writes test activity. Do not point it at a study database.


## Training and offline results

MovieLens training uses ratings of 4 or 5 from 6,034 users across 3,533 items. In each chronological sequence the last positive is the test target and the preceding one is the validation target. Both evaluations use training history only. We select the highest validation HR@10 across the starting checkpoint and all new epochs, breaking ties by validation NDCG@10.

| Model | Extra epochs | Best epoch | Prior test HR@10 | Test HR@10 | Test NDCG@10 | Test HR@20 | Catalog HR@8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PopRec | — | — | 0.0400 | 0.0400 | 0.0188 | 0.0723 | 0.0340 |
| BPR-MF | 750 | 997 | 0.0318 | 0.0567 | 0.0272 | 0.1029 | 0.0567 |
| GRU4Rec | 100 | 44 | 0.1528 | 0.1530 | 0.0805 | 0.2290 | 0.1345 |
| BERT4Rec | 100 | 323 | 0.1704 | 0.1745 | 0.0905 | 0.2648 | 0.1534 |
| SASRec | 200 | 244 | 0.0421 | 0.1664 | 0.0870 | 0.2496 | 0.1481 |
| LightGCN | 200 | 109 | 0.0396 | 0.0396 | 0.0186 | 0.0731 | 0.0324 |
| Mult-VAE | 100 | 218 | 0.0631 | 0.0641 | 0.0308 | 0.1210 | 0.0630 |

Catalog HR@8 is an offline simulation of eight personalized slots. Each engine receives up to 20 recent training positives from the 2,666 visible films. We keep only eligible recommendations and count hits among 5,065 users with visible history and a visible test target. This differs from the random opening page and does not measure live clicks.

PopRec counts were recomputed and unchanged. LightGCN kept its original epoch 109. Each training phase starts from the preceding winner with a fresh Adam optimizer. The selected epoch counts the updates along that path. SASRec used sampled loss for 100 more epochs, then full-catalog cross entropy (temperature 2) for 100 epochs starting at epoch 152. BPR-MF ran two phases of 250 and 500 epochs. See [metrics and file hashes](docs/ml1m_continuation.json).

To repeat the continuation on CUDA, extract the starting bundles from revision `7a8012b` and use a fresh output directory. Only load trusted PyTorch files.

```bash
data=/absolute/path/to/MM-ML-1M-main
run=$(mktemp -d)
git archive 7a8012b artifacts | tar -x -C "$run"
python continue_ml1m.py "$data" "$run/first" --source "$run/artifacts"
python continue_ml1m.py "$data" "$run/second" --source "$run/first" --models sasrec --sas-full
python continue_ml1m.py "$data" "$run/second" --source "$run/first" --models bprmf --epochs 500
```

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
