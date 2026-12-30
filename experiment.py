"""Transactional WebSim sessions and the read-only input side of fixed replay."""

import hashlib
import json
import os
import random
import re
import secrets
import sqlite3
import time
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from functools import lru_cache

PAGE_SIZE = 8
TOPK = 200
DWELL = 500
RATIO = 0.5


class Invalid(Exception):
    def __init__(self, reason, code=409):
        self.reason, self.code = reason, code
        super().__init__(reason)


def check(condition, reason, code=409):
    if not condition:
        raise Invalid(reason, code)


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def newid():
    return secrets.token_hex(16)


@contextmanager
def transaction(path):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30, isolation_level=None)
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS sessions (sid TEXT PRIMARY KEY, state TEXT NOT NULL)"
        )
        db.execute(
            """CREATE TABLE IF NOT EXISTS events (
            seq INTEGER PRIMARY KEY, sid TEXT NOT NULL, utc TEXT NOT NULL,
            kind TEXT NOT NULL, payload TEXT NOT NULL)"""
        )
        db.execute("CREATE INDEX IF NOT EXISTS by_session ON events (sid,seq)")
        db.execute(
            """CREATE TABLE IF NOT EXISTS requests (
            sid TEXT, op TEXT, fingerprint TEXT, response TEXT,
            PRIMARY KEY(sid,op))"""
        )
        db.execute("BEGIN IMMEDIATE")
        yield db
        db.commit()
    finally:
        db.close()


def save(db, s):
    db.execute("INSERT OR REPLACE INTO sessions VALUES (?,?)", (s["sid"], encode(s)))


def load(db, sid):
    row = db.execute("SELECT state FROM sessions WHERE sid=?", (sid,)).fetchone()
    check(row, "Session missing or expired")
    return json.loads(row[0])


def event(db, s, kind, **extra):
    fields = (
        "mode",
        "view",
        "dataset",
        "model",
        "actual",
        "weight_sha",
        "seed",
        "panel_sha",
        "user_index",
        "step",
        "page_id",
        "key",
        "history",
        "ids",
        "visible",
        "source",
        "position",
        "decision_ms",
        "comments",
    )
    data = {k: s.get(k) for k in fields}
    data["mapped_history_count"] = (
        len(s.get("history", [])) if s.get("mode") == "live" else None
    )
    data.update(extra)
    if kind in ("like", "dislike"):
        # "action" is the card index. Keep the label separate from that index.
        data["feedback"] = 1 if kind == "like" else -1
    db.execute(
        "INSERT INTO events(sid,utc,kind,payload) VALUES (?,?,?,?)",
        (s["sid"], datetime.now(timezone.utc).isoformat(), kind, encode(data)),
    )


def close(db, s, reason):
    if not s.get("closed"):
        s["closed"] = True
        event(db, s, "end", reason=reason, totals=s["totals"])
        save(db, s)


def panel_read(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    inputs = {}
    for f in ("public/inputs.jsonl", "public/catalog.json"):
        check(
            sha(root / f) == manifest["files"][f], "Frozen input digest mismatch", 503
        )
    catalog = json.loads((root / "public/catalog.json").read_text())
    with (root / "public/inputs.jsonl").open() as f:
        for line in f:
            x = json.loads(line)
            key = x.pop("key")
            check(
                hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
                == key,
                "Invalid page digest",
                503,
            )
            pos = (x["backbone"], x["user_index"], x["step"])
            check(
                x["backbone"] in manifest["models"]
                and 0 <= x["user_index"] < manifest["users"]
                and 1 <= x["step"] <= manifest["steps"]
                and pos not in inputs
                and len(set(x["cards"])) == len(x["cards"]) == 4
                and len(x["history"]) == 20
                and not set(x["cards"]).intersection(x["history"])
                and x["skip_allowed"]
                and all(k in catalog for k in x["history"] + x["cards"]),
                "Invalid frozen page",
                503,
            )
            inputs[pos] = dict(x, key=key)
    check(
        len(inputs) == manifest["users"] * manifest["steps"] * len(manifest["models"]),
        "Incomplete panel",
        503,
    )
    return manifest, catalog, inputs, sha(root / "manifest.json")


@lru_cache(maxsize=2)
def panel(root):
    check(
        root and Path(root, "manifest.json").is_file(), "Fixed replay unavailable", 503
    )
    return panel_read(root)


def fixed(s, root):
    m, _, pages, h = panel(root)
    check(s["panel_sha"] == h, "Panel has changed")
    check(s["seed"] in m["seeds"], "Invalid replay seed", 400)
    row = pages.get((s["model"], s["user_index"], s["step"]))
    check(row, "Unknown replay assignment", 400)
    s.update(
        ids=row["cards"],
        history=row["history"],
        key=row["key"],
        source="frozen",
        actual=s["model"],
        position=0,
        weight_sha=m["provenance"][s["model"]]["sha256"],
    )


def issue(db, s):
    s.update(page_id=newid(), visible=[], issued_at=time.time())
    event(db, s, "page", min_visible_ms=DWELL, min_visible_ratio=RATIO)


def init_live(s, rec):
    engine = rec.engines[s["model"]]
    pool = sorted(
        k for k in rec.catalog.movie_ids if engine._to_item_index(k) is not None
    )
    check(pool, "No displayable items in this model", 422)
    random.Random(s["seed"]).shuffle(pool)
    # A random, per-session cold start is explicit. Never used after model failure.
    s.update(
        source="cold_start",
        actual="random",
        history=[],
        ranking=pool[:TOPK],
        position=0,
    )
    show(s)


def show(s):
    width = 1 if s["view"] == "swipe" else PAGE_SIZE
    i = s["position"]
    s["ids"] = s["ranking"][i : i + width]
    check(s["ids"], "No more items", 422)


def adjacent(s, direction):
    """Keep the model's original ranks while skipping explicit negatives."""
    if s["mode"] != "live" or (direction < 0 and s["view"] != "swipe"):
        return None
    hidden = set(s.get("disliked", ()))
    i = s["position"] + (len(s["ids"]) if direction > 0 else -1)
    while 0 <= i < len(s["ranking"]):
        if s["ranking"][i] not in hidden:
            return i
        i += direction
    return None


def live_rank(s, rec, item):
    engine = rec.engines.get(s["model"])
    check(engine is not None, "Backend unavailable", 503)
    history = (s["history"] + [item])[-20:]
    excluded = set(history).union(s.get("disliked", ()))
    check(
        all(engine._to_item_index(k) is not None for k in history),
        "Unknown history item",
        422,
    )
    try:
        # The multi-model catalog is a union. Its size is not a bound on the
        # number of missing items in a particular backend's candidate set.
        # Preserve backend order, with no default model or random fill.
        count = min(TOPK + len(excluded) + 100, len(engine.item2idx))
        while True:
            candidates = engine.recommend(history, topk=count)
            ranked = [
                k for k in candidates if rec.catalog.has_movie(k) and k not in excluded
            ][:TOPK]
            if len(ranked) == TOPK or count >= len(engine.item2idx) or not candidates:
                break
            count = min(len(engine.item2idx), count * 2)
    except (ValueError, RuntimeError, KeyError) as exc:
        raise Invalid("Recommendation failed or insufficient candidates", 503) from exc
    check(
        len(set(ranked)) == len(ranked) == TOPK
        and not set(ranked).intersection(excluded),
        "Invalid or repeated recommendations",
        503,
    )
    s.update(
        source="personalized",
        actual=s["model"],
        history=history,
        ranking=ranked,
        position=0,
    )
    show(s)


def metadata_index(root):
    import csv

    root = Path(root)
    details = {}
    if (root / "movies_details_clean.csv").is_file():
        with (root / "movies_details_clean.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                details[r["Id"]] = (r["Title"], r["Release Date"])

    def norm(title):
        # MovieLens puts leading articles after a comma ("Rainmaker, The").
        # The enriched catalog uses the natural order ("The Rainmaker").
        article = re.fullmatch(
            r"(.+),\s+(The|An|A|La|Le|Les|Il|Das|Die|Der|El|Los|Un|Une)",
            title.strip(), re.IGNORECASE,
        )
        if article:
            title = f"{article[2]} {article[1]}"
        return "".join(
            c for c in unicodedata.normalize("NFKC", title).casefold() if c.isalnum()
        )

    def title_matches(source, enriched):
        # MovieLens sometimes includes an alternate title, e.g. Seven (Se7en).
        # Only accept an entire name, never an arbitrary substring.
        key = norm(enriched)
        if not key:
            return False
        if key == norm(source):
            return True
        alias = re.fullmatch(r"(.+?)\s+\(([^()]+)\)", source)
        return bool(alias and key in (norm(alias[1]), norm(alias[2])))

    out = {}
    with (root / "movies.dat").open(encoding="latin-1") as f:
        for line in f:
            k, title, genre = line.rstrip().split("::")
            item, release = details.get(k, ("", ""))
            match = re.fullmatch(r"(.+) \((\d{4})\)", title)
            year = re.search(r"(?:18|19|20)\d{2}", release)
            consistent = bool(
                match and year and year[0] == match[2] and title_matches(match[1], item)
            )
            out[k] = (title, genre.replace("|", ", "), consistent)
    return out


@lru_cache(maxsize=2)
def movies(root):
    return metadata_index(root)


def canonical(card, root):
    title, genre, ok = movies(root).get(
        card["id"], ("Movie " + card["id"], "Unverified metadata", False)
    )
    card.update(title=title, metadata="title_year_match" if ok else "movielens_only")
    if ok:
        card["genres"] = genre.split(", ")
    if not ok:
        card.update(description=genre, rating_value=None, rating_count=None)
    return card


def expose(db, s, p):
    age_ms = (time.time() - s["issued_at"]) * 1000
    check(age_ms >= DWELL, "Page too new for an exposure", 422)
    entries = p.get("items")
    check(
        isinstance(entries, list) and 0 < len(entries) <= len(s["ids"]),
        "Invalid exposures",
        400,
    )
    fresh = []
    for entry in entries:
        check(isinstance(entry, dict), "Invalid exposure", 400)
        k = entry.get("id")
        ms = entry.get("ms")
        ratio = entry.get("ratio")
        check(k in s["ids"], "Item outside this page")
        check(
            type(ms) is int
            and DWELL <= ms <= age_ms + 100
            and type(ratio) in (float, int)
            and RATIO <= ratio <= 1,
            "Visibility threshold not met",
            422,
        )
        if k not in s["visible"]:
            s["visible"].append(k)
            fresh.append(
                dict(
                    id=k, ms=ms, ratio=ratio, rank=s["position"] + s["ids"].index(k) + 1
                )
            )
    if fresh:
        s["totals"]["impressions"] += len(fresh)
        event(db, s, "exposure", items=fresh)
    return dict(visible=s["visible"], page_id=s["page_id"], totals=s["totals"])


def validate_action(s, kind, p):
    k = p.get("movie_id")
    if kind in ("click", "like", "dislike"):
        check(
            k in s["ids"] and k in s["visible"],
            "Only an exposed item on this page can be chosen",
            422,
        )
        check((kind != "click") == (s["view"] == "swipe"), "Wrong action for view", 422)
    else:
        check(k is None, "Unexpected item", 422)
    if s["mode"] == "fixed":
        check(kind in ("click", "skip"), "Navigation is disabled in replay", 422)
        check(
            set(s["visible"]) == set(s["ids"]),
            "View all replay candidates before deciding",
            422,
        )
    else:
        check(kind != "skip", "Skip is reserved for fixed replay", 422)
        check(s["visible"], "View the current page before moving", 422)
    return k
