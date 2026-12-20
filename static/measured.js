// Only the current server-issued slate can be observed or acted on.
const measured = (() => {
  let page = null,
    observer,
    busy = false,
    visible = new Set();
  const timers = new Map();
  const replay = location.pathname === "/replay";
  const swipe = location.pathname === "/swipe";
  const uid = () =>
    Array.from(crypto.getRandomValues(new Uint32Array(4))).join("-");
  const message = (text) =>
    (document.getElementById("statusText").textContent = text);
  function stop() {
    if (observer) observer.disconnect();
    for (const timer of timers.values()) clearTimeout(timer);
    timers.clear();
  }
  async function send(path, body) {
    let res;
    const opts = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    };
    try {
      res = await fetch("/api/" + path, opts);
    } catch {
      res = await fetch("/api/" + path, opts);
    } // same id if a response was lost
    const data = await res.json();
    if (!res.ok) throw Error(data.error || "Request failed");
    return data;
  }
  function controls() {
    for (const id of [
      "datasetSelect",
      "algoSelect",
      "resetBtn",
      "nextBtn",
      "upBtn",
      "downBtn",
      "likeBtn",
    ]) {
      const el = document.getElementById(id);
      if (!el) continue;
      let disabled =
        busy || (replay && ["datasetSelect", "algoSelect"].includes(id));
      if (id === "nextBtn")
        disabled ||=
          !page ||
          (replay ? visible.size !== 4 : !page.has_next || !visible.size);
      if (id === "upBtn") disabled ||= !page?.has_previous || !visible.size;
      if (id === "downBtn") disabled ||= !page?.has_next || !visible.size;
      if (id === "likeBtn") disabled ||= !visible.size;
      el.disabled = disabled;
    }
  }
  function observe() {
    stop();
    if (!page || document.hidden) return;
    const active = page;
    const io = new IntersectionObserver(
      (entries) => {
        if (page !== active || observer !== io || document.hidden) return;
        for (const entry of entries) {
          const el = entry.target,
            id = el.dataset.movieId;
          clearTimeout(timers.get(el));
          timers.delete(el);
          if (
            visible.has(id) ||
            entry.intersectionRatio < active.threshold_ratio
          )
            continue;
          const start = performance.now();
          timers.set(
            el,
            setTimeout(async () => {
              if (
                page !== active ||
                observer !== io ||
                document.hidden ||
                !el.isConnected
              )
                return;
              const rect = el.getBoundingClientRect();
              const w = Math.max(
                0,
                Math.min(innerWidth, rect.right) - Math.max(0, rect.left),
              );
              const h = Math.max(
                0,
                Math.min(innerHeight, rect.bottom) - Math.max(0, rect.top),
              );
              const ratio = Math.min(1, (w * h) / (rect.width * rect.height));
              if (!(ratio >= active.threshold_ratio)) return;
              try {
                const reply = await send("exposure", {
                  request_id: uid(),
                  page_id: active.page_id,
                  items: [
                    { id, ms: Math.floor(performance.now() - start), ratio },
                  ],
                });
                if (page !== active) return;
                reply.visible.forEach((k) => visible.add(k));
                el.dataset.exposed = "true";
                controls();
                if (replay && visible.size === 4)
                  message(
                    "Step " + page.step + " of 10 · Choose a movie or skip.",
                  );
              } catch (e) {
                if (page === active) message(e.message);
              }
            }, active.threshold_ms + 20),
          );
        }
      },
      { threshold: [active.threshold_ratio] },
    );
    observer = io;
    document
      .querySelectorAll(swipe ? "#swipeCard" : ".card-main")
      .forEach((el) => io.observe(el));
  }
  async function run(action, k) {
    if (busy) return;
    if (
      action !== "init" &&
      (!page || (k && !visible.has(k)) || (replay && visible.size < 4))
    ) {
      message(
        replay
          ? "View all four cards for half a second first."
          : "Keep this card in view for half a second first.",
      );
      return;
    }
    busy = true;
    controls();
    try {
      let data;
      if (action === "init") {
        const q = new URLSearchParams(location.search);
        const params = new URLSearchParams({
          view: swipe ? "swipe" : "grid",
          dataset_key: replay ? "ml1m" : datasetSelect.value,
          model_name: replay
            ? q.get("model_name") || "lightgcn"
            : algoSelect.value,
          mode: replay ? "fixed" : "live",
          include_history_comments:
            !swipe && !replay && historyCommentsEnabled() ? "1" : "0",
        });
        if (replay) {
          params.set("user_index", q.get("user_index") || "0");
          params.set("seed", q.get("seed") || "13");
        } else if (q.has("seed")) params.set("seed", q.get("seed"));
        data = await fetchJSON("/api/init?" + params);
      } else {
        data = await send(action, {
          page_id: page.page_id,
          request_id: uid(),
          movie_id: k,
          include_history_comments:
            !swipe && !replay && historyCommentsEnabled(),
        });
      }
      stop();
      visible.clear();
      page = data.done ? null : data;
      if (!page) {
        grid.replaceChildren();
        document.getElementById("history").textContent = "";
        message("Replay complete · 10 decisions recorded.");
        return;
      }
      applyAvailableDatasets(data.available_datasets, data.dataset_key);
      applyAvailableModels(data.available_models, data.model_name);
      if (swipe) {
        renderCard(data.cards[0], true);
        swipeCard.dataset.movieId = data.cards[0].id;
        delete swipeCard.dataset.exposed;
        indexBadge.textContent = "Item " + data.page;
        modelBadge.textContent = modelLabel(data.actual_model);
        datasetBadge.textContent = datasetLabel(data.dataset_key);
      } else {
        renderCards(data.cards);
        if (replay) {
          document.getElementById("history").textContent =
            "Recent history · " +
            data.history.map((i) => data.history_meta[i].title).join(" → ");
          grid.querySelectorAll(".comment-block").forEach((el) => el.remove());
        }
      }
      message(
        replay
          ? "Step " + data.step + " of 10 · View all four cards."
          : modelLabel(data.actual_model) +
              " · " +
              (swipe ? "Item " : "Page ") +
              data.page,
      );
      observe();
    } catch (e) {
      message(e.message);
      if (page) {
        datasetSelect.value = page.dataset_key;
        algoSelect.value = page.model_name;
      }
    } finally {
      busy = false;
      controls();
    }
  }
  document.addEventListener("visibilitychange", observe);
  window.addEventListener("pagehide", (e) => {
    stop();
    if (!e.persisted && page && navigator.sendBeacon)
      navigator.sendBeacon(
        "/api/session/end",
        new Blob(
          [JSON.stringify({ page_id: page.page_id, request_id: uid() })],
          { type: "application/json" },
        ),
      );
  });
  window.addEventListener("pageshow", (e) => {
    if (e.persisted) observe();
  });
  return {
    run,
    replay,
    get id() {
      return page?.page_id;
    },
  };
})();
