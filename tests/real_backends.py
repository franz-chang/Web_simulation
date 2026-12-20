"""Optional MovieLens integration tests. Run with PYTHONPATH=. and a private FAIR_PANEL."""

import collections, sqlite3, json, os, tempfile
from pathlib import Path
from unittest.mock import patch
import app, experiment as ex


def main():
    rec = app.get_recommender("ml1m")
    result = {}
    for m, engine in rec.engines.items():
        c = app.app.test_client()
        page = c.get("/api/init", query_string=dict(seed=15, model_name=m)).get_json()
        assert page["actual_model"] == "random"

        def post(route, **params):
            nonlocal page
            r = c.post(
                "/api/" + route,
                json=dict(page_id=page["page_id"], request_id=ex.newid(), **params),
            )
            assert r.status_code == 200, (m, r.status_code, r.get_json())
            if route != "exposure":
                page = r.get_json()

        def exposed():
            # Advance a mock server clock. Never use these synthetic observations in a study.
            with patch("experiment.time") as clock:
                clock.time.return_value = page_time + 1
                post(
                    "exposure",
                    items=[
                        dict(id=card["id"], ms=550, ratio=0.8) for card in page["cards"]
                    ],
                )

        def issued():
            with c.session_transaction() as session:
                sid = session["simulation_id"]
            with ex.transaction(app.app.config["TRACE_DB"]) as db:
                return ex.load(db, sid)["issued_at"]

        page_time = issued()
        exposed()
        item = page["cards"][0]["id"]
        post("select", movie_id=item)
        assert page["history"] == [item] and page["actual_model"] == m
        all_ids = []
        for i in range(25):
            all_ids.extend(k["id"] for k in page["cards"])
            assert page["page"] == i + 1
            page_time = issued()
            exposed()
            if i < 24:
                post("next")
        assert len(set(all_ids)) == len(all_ids) == 200 and item not in all_ids
        post("session/end")
        assert page["totals"] == dict(clicks=1, likes=0, skips=0, impressions=208)
        result[m] = len(all_ids)
    meta = ex.movies(rec.dataset_dir)
    print("Top-200 positions served per backend", result)
    print(
        "Canonical text without enriched fields",
        sum(not meta[k][2] for k in rec.catalog.movie_ids),
        len(rec.catalog.movie_ids),
    )
    root = app.app.config["PANEL_ROOT"]
    manifest, cat, rows, sha = ex.panel(root)
    assert len(rows) == 10000
    for name in manifest["models"]:
        assert rec.model_digests[name] == manifest["provenance"][name]["sha256"]
    for r in rows.values():
        assert all(cat[k]["title"] == meta[k][0] for k in r["cards"] + r["history"])
        s = dict(
            mode="fixed",
            model=r["backbone"],
            step=r["step"],
            panel_sha=sha,
            seed=13,
            user_index=r["user_index"],
        )
        ex.fixed(s, root)
        assert (
            s["key"] == r["key"]
            and s["ids"] == r["cards"]
            and s["history"] == r["history"]
        )
    print("Verified fixed pages", len(rows), "titles", len(cat), sha)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        app.app.config.update(TESTING=True, TRACE_DB=str(Path(d) / "temp.sqlite3"))
        main()
