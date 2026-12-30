"""Validate page/action chains and export a read-only snapshot as private JSONL."""

import argparse
import json
import sqlite3
from pathlib import Path
from collections import Counter


def export(db_path, out):
    counts = Counter()
    pages = {}
    closed = set()
    pending = {}
    db = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)

    def require(ok, seq):
        if not ok:
            raise ValueError(f"Inconsistent trace at event {seq}")

    try:
        for seq, sid, utc, kind, payload in db.execute(
            "SELECT seq,sid,utc,kind,payload FROM events ORDER BY seq"
        ):
            v = json.loads(payload)
            page = v["page_id"]
            counts[kind] += 1
            if kind == "page":
                require(
                    sid not in closed
                    and (sid not in pages or pending.pop(sid, None) == page),
                    seq,
                )
                require(not v["visible"] and len(set(v["ids"])) == len(v["ids"]), seq)
                pages[sid] = (page, set(), v["ids"])
            elif kind != "rejected":
                require(sid in pages and sid not in closed, seq)
                prev, seen, ids = pages[sid]
                require(prev == page and ids == v["ids"] and sid not in pending, seq)
                if kind == "exposure":
                    for item in v["items"]:
                        k = item["id"]
                        require(k in ids and k not in seen, seq)
                        seen.add(k)
                        counts["exposed_cards"] += 1
                require(set(v["visible"]) == seen, seq)
                if kind == "end":
                    closed.add(sid)
                    counts["end_" + v["reason"]] += 1
                elif kind != "exposure":
                    if kind in ("click", "like", "dislike"):
                        require(
                            v["item"] in seen and v["action"] == ids.index(v["item"]),
                            seq,
                        )
                    if kind in ("like", "dislike"):
                        # Legacy likes predate the signed feedback field.
                        label = 1 if kind == "like" else -1
                        require(v["view"] == "swipe" and v["mode"] == "live", seq)
                        require(v.get("feedback", 1) == label, seq)
                        v["feedback"] = label
                    if v["mode"] == "fixed":
                        require(kind in ("click", "skip") and set(ids) == seen, seq)
                        if kind == "skip":
                            require(v["action"] == 4, seq)
                    if v["next_page_id"] is not None:
                        pending[sid] = v["next_page_id"]
            out.write(
                json.dumps(
                    dict(seq=seq, session=sid, utc=utc, event=kind, **v),
                    ensure_ascii=False,
                )
                + "\n"
            )
        if pending:
            raise ValueError("Missing successor page")
    finally:
        db.close()
    counts["open_sessions"] = len(pages) - len(closed)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as f:
        try:
            stats = export(args.database, f)
        except Exception:
            args.output.unlink()
            raise
    print(json.dumps(stats, sort_keys=True))
