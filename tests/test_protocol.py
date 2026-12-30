"""Test with a synthetic directory and the Flask test client. No weights required."""

import tempfile, json, sqlite3, unittest, hashlib
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import app
import io, trace_export
import experiment as ex


class Rec:
    item2idx = {str(i): i for i in range(1, 301)}
    model_digests = {"sasrec": "test-weight"}

    def __init__(self, root):
        self.dataset_dir = root
        self.catalog = SimpleNamespace(
            movie_ids=list(map(str, range(1, 302))), has_movie=lambda k: k != "301"
        )
        self.engines = {"sasrec": self}

    def available_models(self):
        return ["sasrec"]

    def _to_item_index(self, k):
        return int(k) if 0 < int(k) <= 300 else None

    def recommend(self, h, topk):
        return [str(i) for i in range(1, 301) if str(i) not in h][:topk]

    def movie_card(self, k):
        return dict(
            id=k, title="Wrong", description="Wrong", rating_value=4, rating_count=20
        )

    def poster_path(self, k):
        raise AssertionError("Wrong image served")


def sample_panel(root):
    (root / "public").mkdir()
    pages = []
    for i in range(10):
        r = dict(
            backbone="sasrec",
            step=i + 1,
            user_index=0,
            history=list(map(str, range(i + 1, i + 21))),
            cards=["41", "42", "43", "44"],
            skip_allowed=True,
        )
        r["key"] = hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()
        pages.append(json.dumps(r))
    (root / "public/inputs.jsonl").write_text("\n".join(pages))
    (root / "public/catalog.json").write_text(
        json.dumps({str(i): dict(title=str(i), groups=["genre"]) for i in range(1, 45)})
    )
    m = dict(
        users=1,
        steps=10,
        models=["sasrec"],
        seeds=[13],
        provenance={"sasrec": dict(sha256="frozen")},
        files={
            str(p.relative_to(root)): ex.sha(p) for p in (root / "public").iterdir()
        },
    )
    (root / "manifest.json").write_text(json.dumps(m))


class Protocol(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        (root / "movies.dat").write_text(
            "44::Mortal Kombat (1995)::Action|Thriller\n1::Toy Story (1995)::Animation\n"
        )
        (root / "movies_details_clean.csv").write_text(
            "Id,Title,Release Date\n44,Mortal Kombat,2021-01-01\n1,Toy Story,1995-06-06\n"
        )
        sample_panel(root)
        self.db = root / "test.sqlite3"
        self.r = Rec(root)
        for p in [
            patch.dict(
                app.app.config,
                TRACE_DB=str(self.db),
                PANEL_ROOT=str(root),
                TESTING=True,
            ),
            patch.object(app, "get_recommender", return_value=self.r),
            patch("experiment.time", self),
        ]:
            p.start()
            self.addCleanup(p.stop)
        self.clock = 0
        self.client = app.app.test_client()
        self.page = self.init()

    def time(self):
        return self.clock

    def init(self, extra=""):
        r = self.client.get("/api/init?model_name=sasrec&seed=13" + extra)
        self.assertEqual(r.status_code, 200, r.get_json())
        return r.get_json()

    def post(self, route, page=None, status=200, **payload):
        p = dict(page_id=(page or self.page)["page_id"], request_id=ex.newid())
        p.update(payload)
        res = self.client.post("/api/" + route, json=p)
        self.assertEqual(res.status_code, status, res.get_json())
        return res.get_json()

    def expose(self, page=None):
        page = page or self.page
        self.clock += 1
        return self.post(
            "exposure",
            page,
            items=[dict(id=c["id"], ratio=0.51, ms=510) for c in page["cards"]],
        )

    def events(self):
        with sqlite3.connect(self.db) as db:
            return [
                (kind, json.loads(data))
                for kind, data in db.execute(
                    "SELECT kind,payload FROM events ORDER BY seq"
                )
            ]

    def test_visibility(self):
        self.assertEqual(self.page["totals"]["impressions"], 0)
        k = self.page["cards"][0]["id"]
        self.post("select", movie_id=k, status=422)
        self.post("exposure", items=[dict(id=k, ratio=1, ms=500)], status=422)
        self.clock += 1
        for ms, ratio in [(499, 1), (510, 0.49), (8000, 1)]:
            self.post("exposure", items=[dict(id=k, ratio=ratio, ms=ms)], status=422)
        self.post(
            "exposure",
            items=[dict(id=k, ratio=1, ms=510), dict(id="999", ratio=1, ms=510)],
            status=409,
        )
        self.assertEqual(self.expose()["totals"]["impressions"], 8)
        self.assertEqual(self.expose()["totals"]["impressions"], 8)
        self.assertEqual(sum(1 for kind, v in self.events() if kind == "exposure"), 1)

    def test_conflicts(self):
        self.expose()
        k = self.page["cards"][0]["id"]
        self.post("select", movie_id="999", status=422)
        self.post("select", movie_id=k, model_name="wrong", status=409)
        self.post("like", movie_id=k, status=422)
        self.post("dislike", movie_id=k, status=422)
        response = self.post("select", movie_id=k, request_id="same")
        self.assertEqual(response["history"], [k])
        self.assertEqual(self.post("select", movie_id=k, request_id="same"), response)
        self.post("next", request_id="same", status=409)
        self.post("select", movie_id=k, status=409)
        self.assertEqual(sum(1 for kind, v in self.events() if kind == "click"), 1)

    def test_no_fallback(self):
        self.assertEqual(
            self.client.get("/api/init?model_name=missing").status_code, 422
        )
        self.assertEqual(self.page["actual_model"], "random")
        self.assertNotIn("301", [c["id"] for c in self.page["cards"]])
        self.expose()
        movie = self.page["cards"][0]["id"]
        with patch.object(self.r, "recommend", return_value=[]):
            self.post("select", movie_id=movie, status=503)
        with patch.object(self.r, "_to_item_index", return_value=None):
            self.post("select", movie_id=movie, status=422)
        r = self.post("select", movie_id=movie)
        self.assertEqual(r["actual_model"], "sasrec")
        self.assertEqual(r["totals"]["clicks"], 1)

    def test_swipe_and_reset(self):
        a = self.init("&view=swipe")
        self.assertEqual(len(a["cards"]), 1)
        self.expose(a)
        b = self.post("next", a)
        self.expose(b)
        back = self.post("previous", b)
        self.assertEqual(back["cards"], a["cards"])
        self.expose(back)
        after = self.post("like", back, movie_id=back["cards"][0]["id"])
        self.assertEqual(
            after["totals"], dict(impressions=3, clicks=0, likes=1, dislikes=0, skips=0)
        )
        self.post("session/end", after)
        self.post("next", after, status=409)
        self.assertEqual(
            [e["reason"] for k, e in self.events() if k == "end"],
            ["reset", "client_end"],
        )

    def test_swipe_negative_feedback(self):
        first = self.init("&view=swipe")
        self.expose(first)
        second = self.post("next", first)
        k = second["cards"][0]["id"]
        self.post("dislike", second, movie_id=k, status=422)
        self.expose(second)
        self.post("dislike", second, movie_id=first["cards"][0]["id"], status=422)
        third = self.post("dislike", second, movie_id=k, request_id="feedback")
        self.assertEqual(third, self.post("dislike", second, movie_id=k, request_id="feedback"))
        self.post("like", second, movie_id=k, request_id="feedback", status=409)
        self.assertEqual(third["history"], [])
        self.assertEqual(third["page"], 3)
        self.assertEqual(third["totals"]["dislikes"], 1)
        self.assertEqual(third["totals"]["likes"], 0)
        self.expose(third)
        back = self.post("previous", third)
        self.assertEqual(back["cards"], first["cards"])
        self.expose(back)
        self.assertEqual(self.post("next", back)["cards"], third["cards"])
        self.assertEqual(len([v for kind, v in self.events() if kind == "dislike"]), 1)
        output = io.StringIO()
        counts = trace_export.export(self.db, output)
        self.assertEqual(counts["dislike"], 1)
        rows = list(map(json.loads, output.getvalue().splitlines()))
        negative = next(r for r in rows if r["event"] == "dislike")
        self.assertEqual((negative["item"], negative["feedback"]), (k, -1))
        self.assertTrue(all("feedback" not in r for r in rows if r["event"] == "next"))

    def test_swipe_negative_after_like(self):
        a = self.init("&view=swipe")
        self.expose(a)
        chosen = a["cards"][0]["id"]
        b = self.post("like", a, movie_id=chosen)
        self.expose(b)
        hidden = b["cards"][0]["id"]
        c = self.post("dislike", b, movie_id=hidden)
        self.assertEqual(c["history"], [chosen])
        self.assertFalse(c["has_previous"])
        self.expose(c)
        self.post("previous", c, status=422)
        liked = c["cards"][0]["id"]
        d = self.post("like", c, movie_id=liked)
        self.assertEqual(d["history"], [chosen, liked])
        with self.client.session_transaction() as session:
            sid = session["simulation_id"]
        with ex.transaction(self.db) as db:
            self.assertNotIn(hidden, ex.load(db, sid)["ranking"])
        self.assertEqual([v["feedback"] for kind,v in self.events() if kind == "like"], [1, 1])

    def test_dislike_last_card(self):
        with patch.object(self.r.catalog, "movie_ids", ["1", "2"]):
            a = self.init("&view=swipe")
        self.expose(a)
        b = self.post("next", a)
        self.expose(b)
        c = self.post("dislike", b, movie_id=b["cards"][0]["id"])
        self.assertEqual(c["cards"], a["cards"])
        self.assertFalse(c["has_next"])
        self.expose(c)
        d = self.post("dislike", c, movie_id=c["cards"][0]["id"])
        self.assertTrue(d["done"])
        self.assertEqual(d["totals"]["dislikes"], 2)
        self.assertEqual(trace_export.export(self.db, io.StringIO())["end_exhausted"], 1)

    def test_replay(self):
        a = self.init("&mode=fixed&user_index=0")
        self.assertEqual(a["weight_sha"], "frozen")
        self.assertNotIn("target", a)
        self.assertFalse(a["has_next"])
        self.post("skip", a, status=422)
        self.post("next", a, status=422)
        self.assertEqual(self.client.get("/api/comments").status_code, 403)
        for i in range(10):
            self.assertEqual(a["history"][0], str(i + 1))
            self.assertEqual([k["id"] for k in a["cards"]], ["41", "42", "43", "44"])
            self.expose(a)
            a = self.post("skip", a) if i % 2 else self.post("select", a, movie_id="42")
        self.assertTrue(a["done"])
        self.assertEqual(a["totals"], dict(clicks=5, skips=5, likes=0, impressions=40))
        self.assertEqual(
            [e["action"] for k, e in self.events() if k in ("click", "skip")],
            [1, 4] * 5,
        )

    def test_export_and_restart(self):
        self.expose()
        self.post("session/end")
        with patch.dict(app.app.config, TESTING=True):
            summary = trace_export.export(self.db, io.StringIO())
        self.assertEqual(summary["exposed_cards"], 8)
        self.assertEqual(summary["open_sessions"], 0)
        self.assertEqual(summary["end_client_end"], 1)

    def test_metadata(self):
        card = ex.canonical(self.r.movie_card("44"), self.r.dataset_dir)
        self.assertEqual(card["title"], "Mortal Kombat (1995)")
        self.assertEqual(card["description"], "Action, Thriller")
        self.assertIsNone(card["rating_value"])
        self.assertTrue(ex.movies(self.r.dataset_dir)["1"][2])
        r = self.client.get("/poster/ml1m/44")
        self.assertIn(b"Mortal Kombat (1995)", r.data)
        self.assertIn(b"No Poster", r.data)

    def test_tamper(self):
        p = self.db.parent / "public/catalog.json"
        p.write_text("{}")
        self.assertEqual(
            self.client.get(
                "/api/init?mode=fixed&seed=13&user_index=0&model_name=sasrec"
            ).status_code,
            503,
        )

    def test_all_pages(self):
        self.expose()
        k = self.page["cards"][0]["id"]
        page = self.post("select", movie_id=k)
        found = []
        for i in range(25):
            self.assertEqual(page["page"], i + 1)
            found.extend(c["id"] for c in page["cards"])
            self.expose(page)
            if i < 24:
                page = self.post("next", page)
        self.assertEqual(found, self.r.recommend([k], 200))
        self.post("next", page, status=422)
