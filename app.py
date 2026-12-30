from __future__ import annotations
import html
import json
import experiment as ex
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_file, session

from recommender import MovieRecommender


BASE_DIR = Path(__file__).resolve().parent


def first_existing_path(candidates: list[Path]) -> Path:
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def first_env_or_default(env_names: list[str], default: str) -> str:
    for name in env_names:
        value = os.getenv(name)
        if value:
            return value
    return default


def int_env_or_default(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default


DEFAULT_ML1M_DIR = first_existing_path(
    [
        BASE_DIR.parent / "WebSim_Dataset" / "MM-ML-1M-main",
        BASE_DIR / "Dataset" / "MM-ML-1M-main",
        Path.home() / "ml1m_sasrec_web/Dataset/MM-ML-1M-main",
    ]
)
DEFAULT_AMAZON_MM_2018_ROOT = first_existing_path(
    [
        BASE_DIR.parent / "WebSim_Dataset" / "Amazon_MM_2018",
        BASE_DIR / "Dataset" / "Amazon_MM_2018",
    ]
)
DEFAULT_AMAZON_ALL_BEAUTY_DIR = first_existing_path(
    [
        DEFAULT_AMAZON_MM_2018_ROOT / "All_Beauty",
        BASE_DIR.parent / "WebSim_Dataset" / "All_Beauty",
        BASE_DIR / "Dataset" / "All_Beauty",
    ]
)
DEFAULT_AMAZON_MAGAZINE_SUBSCRIPTIONS_DIR = first_existing_path(
    [
        DEFAULT_AMAZON_MM_2018_ROOT / "Magazine_Subscriptions",
        BASE_DIR.parent / "WebSim_Dataset" / "Magazine_Subscriptions",
        BASE_DIR / "Dataset" / "Magazine_Subscriptions",
    ]
)


DATASET_CONFIGS = {
    "ml1m": {
        "label": "MovieLens-1M",
        "dataset_dir": os.getenv("ML1M_DATASET_DIR", str(DEFAULT_ML1M_DIR)),
        "models": {
            "sasrec": first_env_or_default(
                ["SASREC_ML1M_MODEL_PATH", "SASREC_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "sasrec_ml1m.pt"),
            ),
            "lightgcn": first_env_or_default(
                ["LIGHTGCN_ML1M_MODEL_PATH", "LIGHTGCN_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "lightgcn_ml1m.pt"),
            ),
            "multvae": first_env_or_default(
                ["MULTVAE_ML1M_MODEL_PATH", "MULTVAE_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "multvae_ml1m.pt"),
            ),
            "poprec": first_env_or_default(
                ["POPREC_ML1M_MODEL_PATH", "POPREC_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "poprec_ml1m.pt"),
            ),
            "bprmf": first_env_or_default(
                ["BPRMF_ML1M_MODEL_PATH", "BPRMF_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "bprmf_ml1m.pt"),
            ),
            "gru4rec": first_env_or_default(
                ["GRU4REC_ML1M_MODEL_PATH", "GRU4REC_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "gru4rec_ml1m.pt"),
            ),
            "bert4rec": first_env_or_default(
                ["BERT4REC_ML1M_MODEL_PATH", "BERT4REC_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "bert4rec_ml1m.pt"),
            ),
        },
    },
    "amazon_all_beauty": {
        "label": "Amazon All Beauty",
        "dataset_dir": os.getenv(
            "AMAZON_ALL_BEAUTY_DATASET_DIR", str(DEFAULT_AMAZON_ALL_BEAUTY_DIR)
        ),
        "models": {
            "sasrec": first_env_or_default(
                ["SASREC_AMAZON_ALL_BEAUTY_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "sasrec_amazon_all_beauty.pt"),
            ),
            "lightgcn": first_env_or_default(
                ["LIGHTGCN_AMAZON_ALL_BEAUTY_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "lightgcn_amazon_all_beauty.pt"),
            ),
            "multvae": first_env_or_default(
                ["MULTVAE_AMAZON_ALL_BEAUTY_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "multvae_amazon_all_beauty.pt"),
            ),
            "poprec": first_env_or_default(
                ["POPREC_AMAZON_ALL_BEAUTY_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "poprec_amazon_all_beauty.pt"),
            ),
            "bprmf": first_env_or_default(
                ["BPRMF_AMAZON_ALL_BEAUTY_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "bprmf_amazon_all_beauty.pt"),
            ),
            "gru4rec": first_env_or_default(
                ["GRU4REC_AMAZON_ALL_BEAUTY_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "gru4rec_amazon_all_beauty.pt"),
            ),
            "bert4rec": first_env_or_default(
                ["BERT4REC_AMAZON_ALL_BEAUTY_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "bert4rec_amazon_all_beauty.pt"),
            ),
        },
    },
    "amazon_magazine_subscriptions": {
        "label": "Amazon Magazine Subscriptions",
        "dataset_dir": os.getenv(
            "AMAZON_MAGAZINE_SUBSCRIPTIONS_DATASET_DIR",
            str(DEFAULT_AMAZON_MAGAZINE_SUBSCRIPTIONS_DIR),
        ),
        "models": {
            "sasrec": first_env_or_default(
                ["SASREC_AMAZON_MAGAZINE_SUBSCRIPTIONS_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "sasrec_amazon_magazine_subscriptions.pt"),
            ),
            "lightgcn": first_env_or_default(
                ["LIGHTGCN_AMAZON_MAGAZINE_SUBSCRIPTIONS_MODEL_PATH"],
                str(
                    BASE_DIR / "artifacts" / "lightgcn_amazon_magazine_subscriptions.pt"
                ),
            ),
            "multvae": first_env_or_default(
                ["MULTVAE_AMAZON_MAGAZINE_SUBSCRIPTIONS_MODEL_PATH"],
                str(
                    BASE_DIR / "artifacts" / "multvae_amazon_magazine_subscriptions.pt"
                ),
            ),
            "poprec": first_env_or_default(
                ["POPREC_AMAZON_MAGAZINE_SUBSCRIPTIONS_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "poprec_amazon_magazine_subscriptions.pt"),
            ),
            "bprmf": first_env_or_default(
                ["BPRMF_AMAZON_MAGAZINE_SUBSCRIPTIONS_MODEL_PATH"],
                str(BASE_DIR / "artifacts" / "bprmf_amazon_magazine_subscriptions.pt"),
            ),
            "gru4rec": first_env_or_default(
                ["GRU4REC_AMAZON_MAGAZINE_SUBSCRIPTIONS_MODEL_PATH"],
                str(
                    BASE_DIR / "artifacts" / "gru4rec_amazon_magazine_subscriptions.pt"
                ),
            ),
            "bert4rec": first_env_or_default(
                ["BERT4REC_AMAZON_MAGAZINE_SUBSCRIPTIONS_MODEL_PATH"],
                str(
                    BASE_DIR / "artifacts" / "bert4rec_amazon_magazine_subscriptions.pt"
                ),
            ),
        },
    },
}

DEFAULT_DATASET_KEY = os.getenv("DEFAULT_DATASET_KEY", "ml1m")
DEFAULT_INIT_RANDOM_SEED = int_env_or_default("WEBSIM_INIT_RANDOM_SEED", 42)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = os.getenv("FLASK_SECRET_KEY", secrets.token_hex(16))

recommenders: dict[str, MovieRecommender] = {}

simulation_comment_likes_store: dict[str, dict[str, int]] = {}

COMMENTS_STORE_PATH = BASE_DIR / "artifacts" / "item_comments.json"
comment_records: list[dict[str, str]] = []
comment_records_by_id: dict[str, dict[str, str]] = {}


def parse_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on", "show"}:
        return True
    if text in {"0", "false", "no", "n", "off", "hide"}:
        return False
    return default


def normalize_comment_text(value) -> str:
    text = " ".join(str(value or "").strip().split())
    return text[:500]


def _load_comment_records() -> list[dict[str, str]]:
    if not COMMENTS_STORE_PATH.exists():
        return []

    try:
        raw = json.loads(COMMENTS_STORE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []

    if isinstance(raw, dict):
        data = raw.get("comments", [])
    else:
        data = raw
    if not isinstance(data, list):
        return []

    records: list[dict[str, str]] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        comment_id = str(row.get("id", "")).strip()
        raw_dataset_key = str(row.get("dataset_key", "")).strip().lower()
        if raw_dataset_key in DATASET_CONFIGS:
            dataset_key = raw_dataset_key
        else:
            dataset_key = (
                DEFAULT_DATASET_KEY
                if DEFAULT_DATASET_KEY in DATASET_CONFIGS
                else "ml1m"
            )
        item_id = str(row.get("item_id", "")).strip()
        text = normalize_comment_text(row.get("text", ""))
        created_at = (
            str(row.get("created_at", "")).strip()
            or datetime.now(timezone.utc).isoformat()
        )
        simulation_id = str(row.get("simulation_id", "")).strip()
        if not comment_id or not item_id or not text:
            continue
        records.append(
            {
                "id": comment_id,
                "dataset_key": dataset_key,
                "item_id": item_id,
                "text": text,
                "created_at": created_at,
                "simulation_id": simulation_id,
            }
        )
    return records


def _save_comment_records() -> None:
    COMMENTS_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "comments": comment_records}
    COMMENTS_STORE_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _index_comment_records(records: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {str(row["id"]): row for row in records if row.get("id")}


def _fresh_comment_likes() -> dict[str, int]:
    return {}


comment_records = _load_comment_records()
comment_records_by_id = _index_comment_records(comment_records)


def normalize_dataset_key(dataset_key: str | None) -> str:
    if not dataset_key:
        return DEFAULT_DATASET_KEY if DEFAULT_DATASET_KEY in DATASET_CONFIGS else "ml1m"
    key = str(dataset_key).strip().lower()
    if key in DATASET_CONFIGS:
        return key
    return DEFAULT_DATASET_KEY if DEFAULT_DATASET_KEY in DATASET_CONFIGS else "ml1m"


def available_datasets() -> list[dict[str, str | bool]]:
    items = []
    for key, cfg in DATASET_CONFIGS.items():
        dataset_dir = Path(cfg["dataset_dir"])
        items.append(
            {
                "key": key,
                "label": cfg["label"],
                "enabled": dataset_dir.exists(),
            }
        )
    return items


def get_recommender(dataset_key: str) -> MovieRecommender:
    key = normalize_dataset_key(dataset_key)
    if key in recommenders:
        return recommenders[key]

    cfg = DATASET_CONFIGS[key]
    dataset_dir = Path(cfg["dataset_dir"])
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset dir not found: {dataset_dir}")

    models = cfg["models"]
    recommender = MovieRecommender(
        dataset_key=key,
        dataset_dir=str(dataset_dir),
        random_seed=DEFAULT_INIT_RANDOM_SEED,
        sasrec_artifact_path=models.get("sasrec"),
        lightgcn_artifact_path=models.get("lightgcn"),
        multvae_artifact_path=models.get("multvae"),
        poprec_artifact_path=models.get("poprec"),
        bprmf_artifact_path=models.get("bprmf"),
        gru4rec_artifact_path=models.get("gru4rec"),
        bert4rec_artifact_path=models.get("bert4rec"),
    )
    recommender.model_digests = {
        name: ex.sha(models[name]) for name in recommender.engines
    }
    recommenders[key] = recommender
    return recommender


def unique_keep_order(item_ids: list[str]) -> list[str]:
    seen = set()
    unique_ids = []
    for item_id in item_ids:
        item_id = str(item_id)
        if item_id in seen:
            continue
        seen.add(item_id)
        unique_ids.append(item_id)
    return unique_ids


def _pop_comment_likes(simulation_id: str | None) -> None:
    if simulation_id:
        simulation_comment_likes_store.pop(str(simulation_id), None)


def get_comment_likes(create: bool = False) -> dict[str, int]:
    simulation_id = str(session.get("simulation_id", "") or "")
    if not simulation_id:
        return _fresh_comment_likes()
    return simulation_comment_likes_store.setdefault(
        simulation_id, _fresh_comment_likes()
    )


def _serialize_comment_record(
    row: dict[str, str], *, like_counts: dict[str, int], simulation_id: str
) -> dict[str, str | int | bool]:
    comment_id = str(row.get("id", ""))
    return {
        "id": comment_id,
        "dataset_key": str(row.get("dataset_key", "")),
        "item_id": str(row.get("item_id", "")),
        "text": str(row.get("text", "")),
        "created_at": str(row.get("created_at", "")),
        "like_count": int(like_counts.get(comment_id, 0)),
        "is_current_simulation": bool(
            simulation_id and str(row.get("simulation_id", "")) == simulation_id
        ),
    }


def list_comments_for_items(
    *,
    dataset_key: str,
    item_ids: list[str],
    include_history_comments: bool,
) -> dict[str, list[dict[str, str | int | bool]]]:
    clean_dataset_key = normalize_dataset_key(dataset_key)
    clean_item_ids = unique_keep_order(
        [str(x).strip() for x in item_ids if str(x).strip()]
    )
    out: dict[str, list[dict[str, str | int | bool]]] = {
        item_id: [] for item_id in clean_item_ids
    }
    if not clean_item_ids:
        return out

    simulation_id = str(session.get("simulation_id", "") or "")
    like_counts = get_comment_likes(create=False)
    target_item_ids = set(clean_item_ids)

    for row in comment_records:
        row_dataset_key = str(row.get("dataset_key", ""))
        row_item_id = str(row.get("item_id", ""))
        if row_dataset_key != clean_dataset_key or row_item_id not in target_item_ids:
            continue
        if (
            not include_history_comments
            and str(row.get("simulation_id", "")) != simulation_id
        ):
            continue
        out.setdefault(row_item_id, []).append(
            _serialize_comment_record(
                row, like_counts=like_counts, simulation_id=simulation_id
            )
        )

    for item_id in clean_item_ids:
        out[item_id].sort(key=lambda x: str(x.get("created_at", "")))
    return out


def attach_comments_to_cards(
    cards: list[dict], *, dataset_key: str, include_history_comments: bool
) -> list[dict]:
    item_ids = [str(card.get("id", "")).strip() for card in cards]
    comments_by_item = list_comments_for_items(
        dataset_key=dataset_key,
        item_ids=item_ids,
        include_history_comments=include_history_comments,
    )
    out = [dict(card) for card in cards]
    for card in out:
        item_id = str(card.get("id", "")).strip()
        card["comments"] = comments_by_item.get(item_id, [])
    return out


@app.route("/")
def index():
    return render_template("measured_grid.html")


@app.route("/swipe")
def swipe():
    return render_template("measured_swipe.html")


@app.route("/health")
def health():
    status = {}
    for key in DATASET_CONFIGS:
        try:
            rec = get_recommender(key)
            status[key] = {
                "dataset_dir": DATASET_CONFIGS[key]["dataset_dir"],
                "available_models": rec.available_models(),
                "default_model": rec.default_model(),
            }
        except Exception as err:
            status[key] = {
                "dataset_dir": DATASET_CONFIGS[key]["dataset_dir"],
                "error": str(err),
                "available_models": [],
            }

    return jsonify(
        {
            "status": "ok",
            "service": "multidataset-multimodel-web",
            "datasets": status,
            "default_dataset": normalize_dataset_key(DEFAULT_DATASET_KEY),
        }
    )


app.config.update(
    TRACE_DB=os.environ.get(
        "WEBSIM_TRACE_DB", str(BASE_DIR / "instance" / "traces.sqlite3")
    ),
    PANEL_ROOT=os.environ.get("FAIR_PANEL", ""),
)
app.config["SESSION_COOKIE_NAME"] = os.getenv("WEBSIM_COOKIE", "websim_v2")


@app.get("/replay")
def replay_ui():
    return render_template("measured_grid.html")


@app.errorhandler(ex.Invalid)
def invalid(err):
    return jsonify(error=err.reason), err.code


@app.after_request
def uncached(response):
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def number(value):
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ex.Invalid("Invalid assignment", 400)
    ex.check(0 <= n < 2**53, "Invalid assignment", 400)
    return n


def make_page(s):
    fixed = s["mode"] == "fixed"
    if fixed:
        m, catalog, _, _ = ex.panel(app.config["PANEL_ROOT"])
        cards = [
            dict(
                id=k,
                title=catalog[k]["title"],
                description=", ".join(catalog[k]["groups"]),
                metadata="movielens_only",
                image=None,
            )
            for k in s["ids"]
        ]
        models = m["models"]
        history_meta = {k: catalog[k] for k in s["history"]}
    else:
        rec = get_recommender(s["dataset"])
        models = rec.available_models()
        history_meta = {}
        cards = [rec.movie_card(k) for k in s["ids"]]
        if s["dataset"] == "ml1m":
            cards = [ex.canonical(c, rec.dataset_dir) for c in cards]
        cards = attach_comments_to_cards(
            cards, dataset_key=s["dataset"], include_history_comments=s["comments"]
        )
        for c in cards:
            if c.get("rating_value") is not None:
                c["rating_label"] = f"{c['rating_value']:.1f}"
                c["rating_percent"] = min(100, max(0, 20 * c["rating_value"]))
    return dict(
        cards=cards,
        mode=s["source"],
        protocol=s["mode"],
        view=s["view"],
        dataset_key=s["dataset"],
        dataset_label=DATASET_CONFIGS[s["dataset"]]["label"],
        available_datasets=available_datasets(),
        model_name=s["model"],
        actual_model=s["actual"],
        available_models=models,
        page_id=s["page_id"],
        page=s["position"] // (1 if s["view"] == "swipe" else ex.PAGE_SIZE) + 1,
        step=s["step"],
        seed=s["seed"],
        key=s.get("key"),
        weight_sha=s["weight_sha"],
        has_next=ex.adjacent(s, 1) is not None,
        has_previous=ex.adjacent(s, -1) is not None,
        history=s["history"],
        history_meta=history_meta,
        include_history_comments=s["comments"],
        totals=s["totals"],
        threshold_ms=ex.DWELL,
        threshold_ratio=ex.RATIO,
    )


@app.get("/api/init")
def api_init():
    p = request.args
    mode = p.get("mode", "live")
    view = p.get("view", "grid")
    dataset = p.get("dataset_key", DEFAULT_DATASET_KEY)
    ex.check(
        mode in ("fixed", "live")
        and view in ("grid", "swipe")
        and dataset in DATASET_CONFIGS,
        "Invalid configuration",
        400,
    )
    model = p.get("model_name")
    s = dict(
        sid=ex.newid(),
        mode=mode,
        view=view,
        dataset=dataset,
        model=model,
        step=1,
        comments=mode == "live"
        and parse_bool(p.get("include_history_comments"), False),
        seed=number(
            p.get("seed", os.getenv("WEBSIM_INIT_RANDOM_SEED", secrets.randbits(48)))
        ),
        totals=dict(impressions=0, clicks=0, likes=0, skips=0),
    )
    if view == "swipe":
        s["totals"]["dislikes"] = 0
    if mode == "fixed":
        ex.check(
            view == "grid" and dataset == "ml1m" and "seed" in p,
            "Fixed replay requires grid, ml1m and seed",
            400,
        )
        s.update(
            user_index=number(p.get("user_index")),
            panel_sha=ex.panel(app.config["PANEL_ROOT"])[3],
        )
        ex.fixed(s, app.config["PANEL_ROOT"])
    else:
        try:
            rec = get_recommender(dataset)
        except Exception as exc:
            raise ex.Invalid("Dataset or recommender unavailable", 503) from exc
        if model is None:
            model = s["model"] = rec.default_model()
        ex.check(model in rec.engines, "Requested model unavailable", 422)
        s["weight_sha"] = rec.model_digests[model]
        ex.init_live(s, rec)
    with ex.transaction(app.config["TRACE_DB"]) as db:
        old = session.get("simulation_id")
        if old and db.execute("SELECT 1 FROM sessions WHERE sid=?", (old,)).fetchone():
            ex.close(db, ex.load(db, old), "reset")
        ex.issue(db, s)
        ex.save(db, s)
    _pop_comment_likes(old)
    session.clear()
    session.update(simulation_id=s["sid"], dataset_key=dataset, protocol=mode)
    return jsonify(make_page(s))


def advance(db, s, kind, p):
    if kind == "end":
        ex.close(db, s, "client_end")
        return dict(done=True, totals=s["totals"])
    if kind == "exposure":
        return ex.expose(db, s, p)
    k = ex.validate_action(s, kind, p)
    old = dict(s)
    if kind in ("click", "skip", "like", "dislike"):
        count = kind + "s"
        s["totals"][count] = s["totals"].get(count, 0) + 1
    action = s["ids"].index(k) if k is not None else (4 if kind == "skip" else None)
    old["decision_ms"] = max(0, round((ex.time.time() - s["issued_at"]) * 1000))
    s["step"] += 1
    if s["mode"] == "fixed":
        if s["step"] > ex.panel(app.config["PANEL_ROOT"])[0]["steps"]:
            s["step"] -= 1
            ex.event(db, old, kind, item=k, action=action, next_page_id=None)
            ex.close(db, s, "completed")
            return dict(done=True, totals=s["totals"])
        ex.fixed(s, app.config["PANEL_ROOT"])
    elif kind in ("click", "like"):
        rec = get_recommender(s["dataset"])
        ex.check(
            rec.model_digests.get(s["model"]) == s["weight_sha"],
            "Model version changed",
        )
        ex.live_rank(s, rec, k)
    elif kind == "dislike":
        s.setdefault("disliked", []).append(k)
        target = ex.adjacent(s, 1)
        if target is None:
            target = ex.adjacent(s, -1)
        if target is None:
            ex.event(db, old, kind, item=k, action=action, next_page_id=None)
            ex.close(db, s, "exhausted")
            return dict(done=True, totals=s["totals"])
        s["position"] = target
        ex.show(s)
    else:
        target = ex.adjacent(s, 1 if kind == "next" else -1)
        ex.check(target is not None, "No next page" if kind == "next" else "No previous card", 422)
        s["position"] = target
        ex.show(s)
    if s["mode"] == "live":
        s["comments"] = parse_bool(p.get("include_history_comments"), s["comments"])
    s.update(page_id=ex.newid(), visible=[], issued_at=ex.time.time())
    ex.event(db, old, kind, item=k, action=action, next_page_id=s["page_id"])
    ex.event(db, s, "page", min_visible_ms=ex.DWELL, min_visible_ratio=ex.RATIO)
    return make_page(s)


@app.post("/api/select", defaults={"kind": "click"})
@app.post("/api/like", defaults={"kind": "like"})
@app.post("/api/dislike", defaults={"kind": "dislike"})
@app.post("/api/next", defaults={"kind": "next"})
@app.post("/api/previous", defaults={"kind": "previous"})
@app.post("/api/skip", defaults={"kind": "skip"})
@app.post("/api/exposure", defaults={"kind": "exposure"})
@app.post("/api/session/end", defaults={"kind": "end"})
def handle(kind):
    p = request.get_json(silent=True)
    ex.check(isinstance(p, dict), "JSON object required", 400)
    sid = session.get("simulation_id")
    op = p.get("request_id")
    ex.check(isinstance(op, str) and 1 <= len(op) <= 128, "request_id required", 400)
    ex.check(isinstance(p.get("page_id"), str), "page_id required", 400)
    try:
        fingerprint = ex.encode([kind, p])
    except ValueError as exc:
        raise ex.Invalid("Invalid JSON number", 400) from exc
    with ex.transaction(app.config["TRACE_DB"]) as db:
        s = ex.load(db, sid)
        prior = db.execute(
            "SELECT fingerprint,response FROM requests WHERE sid=? AND op=?", (sid, op)
        ).fetchone()
        if prior:
            ex.check(fingerprint == prior[0], "Request ID conflict")
            return jsonify(json.loads(prior[1]))
        try:
            ex.check(
                not s.get("closed") and p["page_id"] == s["page_id"],
                "Stale page or closed session",
            )
            for key, field in [
                ("dataset_key", "dataset"),
                ("model_name", "model"),
                ("view", "view"),
            ]:
                ex.check(
                    p.get(key, s[field]) == s[field],
                    "Cannot switch configuration during an action",
                )
            result = advance(db, s, kind, p)
        except ex.Invalid as err:
            ex.event(
                db, ex.load(db, sid), "rejected", operation=kind, reason=err.reason
            )
            return jsonify(error=err.reason), err.code
        ex.save(db, s)
        db.execute(
            "INSERT INTO requests VALUES (?,?,?,?)",
            (sid, op, fingerprint, ex.encode(result)),
        )
    if s.get("closed"):
        _pop_comment_likes(sid)
    return jsonify(result)


@app.before_request
def restrict_social():
    if request.path in ("/api/comments", "/api/comment", "/api/comment/like"):
        ex.check(session.get("protocol") == "live", "Social features disabled", 403)
        with ex.transaction(app.config["TRACE_DB"]) as db:
            s = ex.load(db, session.get("simulation_id"))
            ex.check(not s.get("closed"), "Closed session")
            payload = request.get_json(silent=True) or {}
            ex.check(isinstance(payload, dict), "Invalid social action", 400)
            ex.check(
                payload.get(
                    "dataset_key", request.args.get("dataset_key", s["dataset"])
                )
                == s["dataset"],
                "Wrong dataset",
            )
            if request.method == "POST":
                row = comment_records_by_id.get(str(payload.get("comment_id", "")), {})
                item = (
                    row.get("item_id")
                    if request.path.endswith("/like")
                    else payload.get("item_id")
                )
                ex.check(
                    payload.get("page_id") == s["page_id"]
                    and item in s["visible"]
                    and row.get("dataset_key", s["dataset"]) == s["dataset"],
                    "Unconfirmed comment target",
                    422,
                )


@app.route("/api/comments", methods=["GET"])
def api_comments():
    dataset_key = normalize_dataset_key(
        request.args.get("dataset_key") or session.get("dataset_key")
    )
    include_history_comments = parse_bool(
        request.args.get("include_history_comments"), True
    )
    item_ids_raw = str(request.args.get("item_ids", "") or "")
    item_ids = unique_keep_order(
        [x.strip() for x in item_ids_raw.split(",") if str(x).strip()]
    )
    comments_by_item = list_comments_for_items(
        dataset_key=dataset_key,
        item_ids=item_ids,
        include_history_comments=include_history_comments,
    )
    return jsonify(
        {
            "dataset_key": dataset_key,
            "item_ids": item_ids,
            "include_history_comments": include_history_comments,
            "comments_by_item": comments_by_item,
        }
    )


@app.route("/api/comment", methods=["POST"])
def api_comment():
    payload = request.get_json(silent=True) or {}
    dataset_key = normalize_dataset_key(
        payload.get("dataset_key") or session.get("dataset_key")
    )
    include_history_comments = parse_bool(payload.get("include_history_comments"), True)
    item_id = str(payload.get("item_id", "")).strip()
    comment_text = normalize_comment_text(payload.get("text", ""))

    if not item_id:
        return jsonify({"error": "item_id is required"}), 400
    if not comment_text:
        return jsonify({"error": "comment text is required"}), 400

    try:
        recommender = get_recommender(dataset_key)
    except Exception as err:
        return (
            jsonify({"error": str(err), "available_datasets": available_datasets()}),
            400,
        )

    simulation_id = str(session.get("simulation_id", "") or "")
    ex.check(simulation_id, "Missing session")

    record = {
        "id": secrets.token_hex(8),
        "dataset_key": dataset_key,
        "item_id": item_id,
        "text": comment_text,
        "created_at": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "simulation_id": simulation_id,
    }
    comment_records.append(record)
    comment_records_by_id[record["id"]] = record
    _save_comment_records()

    comments = list_comments_for_items(
        dataset_key=dataset_key,
        item_ids=[item_id],
        include_history_comments=include_history_comments,
    ).get(item_id, [])
    return jsonify(
        {
            "ok": True,
            "dataset_key": dataset_key,
            "item_id": item_id,
            "include_history_comments": include_history_comments,
            "comments": comments,
        }
    )


@app.route("/api/comment/like", methods=["POST"])
def api_comment_like():
    payload = request.get_json(silent=True) or {}
    include_history_comments = parse_bool(payload.get("include_history_comments"), True)
    comment_id = str(payload.get("comment_id", "")).strip()
    if not comment_id:
        return jsonify({"error": "comment_id is required"}), 400

    row = comment_records_by_id.get(comment_id)
    if row is None:
        return jsonify({"error": "Comment not found"}), 404

    like_counts = get_comment_likes(create=True)
    like_counts[comment_id] = int(like_counts.get(comment_id, 0)) + 1

    dataset_key = normalize_dataset_key(row.get("dataset_key"))
    item_id = str(row.get("item_id", "")).strip()
    comments = list_comments_for_items(
        dataset_key=dataset_key,
        item_ids=[item_id],
        include_history_comments=include_history_comments,
    ).get(item_id, [])
    return jsonify(
        {
            "ok": True,
            "dataset_key": dataset_key,
            "item_id": item_id,
            "include_history_comments": include_history_comments,
            "comments": comments,
        }
    )


@app.route("/poster/<dataset_key>/<path:item_id>")
def poster(dataset_key: str, item_id: str):
    try:
        recommender = get_recommender(dataset_key)
    except Exception:
        recommender = None

    if recommender is not None:
        if dataset_key == "ml1m":
            title, _, ok = ex.movies(recommender.dataset_dir).get(
                item_id, ("Unknown film", "", False)
            )
            poster_path = recommender.poster_path(item_id) if ok else None
        else:
            title = recommender.movie_card(item_id)["title"]
            poster_path = recommender.poster_path(item_id)
        if poster_path is not None:
            return send_file(poster_path)

    else:
        title = f"Item {item_id}"

    safe_title = html.escape(title[:28])
    svg = f"""<svg xmlns='http://www.w3.org/2000/svg' width='300' height='450'>
<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>
<stop offset='0%' stop-color='#1f2937'/><stop offset='100%' stop-color='#374151'/></linearGradient></defs>
<rect width='300' height='450' fill='url(#g)'/>
<text x='150' y='220' fill='#f3f4f6' text-anchor='middle' font-size='18' font-family='Arial'>{safe_title}</text>
<text x='150' y='250' fill='#d1d5db' text-anchor='middle' font-size='14' font-family='Arial'>No Poster</text>
</svg>"""
    return Response(svg, mimetype="image/svg+xml")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "19001"))
    app.run(host="127.0.0.1", port=port, debug=False)
