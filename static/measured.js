// Grid and swipe share the same catalogue and session controls.
const datasetSelect = document.getElementById("datasetSelect");
const algoSelect = document.getElementById("algoSelect");
const resetBtn = document.getElementById("resetBtn");
const statusText = document.getElementById("statusText");

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.classList.add("icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

function applyOptions(select, enabled, selected) {
  for (const option of select.options) option.disabled = !enabled.includes(option.value);
  select.value = selected;
}

function displayInfo(card) {
  const title = card.title || "Untitled";
  const match = card.metadata && title.match(/^(.+) \((\d{4})\)$/);
  const name = match ? match[1].replace(/^(.+), (The|An|A)$/, "$2 $1") : title;
  const facts = [match?.[2], ...(card.genres || [])].filter(Boolean).join(" · ");
  return { name, facts };
}

function rating(card) {
  if (card.rating_value == null) return "";
  const score = document.createElement("span");
  score.className = "score";
  score.setAttribute("aria-label", "Rating " + card.rating_label + " out of 5");
  score.append(icon("star"), card.rating_label);
  return score;
}

function showArtwork(img, card) {
  const fallback = img.nextElementSibling;
  const missing = () => {
    img.hidden = true;
    fallback.hidden = false;
  };
  img.alt = card.title;
  img.onerror = missing;
  img.hidden = false;
  fallback.hidden = true;
  if (card.image) img.src = card.image;
  else missing();
}

async function fetchJSON(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) throw new Error(data?.error || "Could not load the feed.");
  return data;
}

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
  const main = document.getElementById("main");
  const notice = document.getElementById("notice");
  const resetContent = Array.from(resetBtn.childNodes);
  let timer;
  function message(text) {
    clearTimeout(timer);
    notice.textContent = text;
    notice.hidden = !text;
    timer = setTimeout(() => (notice.hidden = true), 4500);
  }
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
    main.setAttribute("aria-busy", String(busy));
    for (const id of [
      "datasetSelect",
      "algoSelect",
      "resetBtn",
      "nextBtn",
      "moreBtn",
      "upBtn",
      "downBtn",
      "likeBtn",
      "dislikeBtn",
    ]) {
      const el = document.getElementById(id);
      if (!el) continue;
      let disabled =
        busy || (replay && ["datasetSelect", "algoSelect"].includes(id));
      if (id === "nextBtn" || id === "moreBtn")
        disabled ||=
          !page ||
          (replay ? visible.size !== 4 : !page.has_next || !visible.size);
      if (id === "upBtn") disabled ||= !page?.has_previous || !visible.size;
      if (id === "downBtn") disabled ||= !page?.has_next || !visible.size;
      if (id === "likeBtn" || id === "dislikeBtn") disabled ||= !visible.size;
      el.disabled = disabled;
    }
  }
  function observe() {
    stop();
    if (!page || document.hidden || document.querySelector("dialog[open]")) return;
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
                  statusText.textContent = "Step " + page.step + " of 10 · Choose a movie or skip.";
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
    message("");
    const selected = k && page?.cards.find((card) => card.id === k);
    const keyboard = document.activeElement?.matches(".card-main:focus-visible");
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
      if (!data.done && (!data.cards || !data.cards.length)) {
        throw new Error("No picks available. Choose another model or reset.");
      }
      stop();
      visible.clear();
      page = data.done ? null : data;
      window.scrollTo(0, 0);
      if (!page) {
        if (swipe) {
          document.querySelector(".stage").hidden = true;
          statusText.textContent = "Dislike saved. Reset to browse more picks.";
          return;
        }
        grid.replaceChildren();
        document.getElementById("history").hidden = true;
        statusText.textContent = "Replay complete · 10 decisions recorded.";
        return;
      }
      applyOptions(datasetSelect, data.available_datasets.filter(d => d.enabled).map(d => d.key), data.dataset_key);
      applyOptions(algoSelect, data.available_models, data.model_name);
      if (!replay) {
        document.getElementById("subject").textContent = data.dataset_key === "ml1m" ? "movies" : "products";
      }
      resetBtn.replaceChildren(...resetContent);
      document.querySelector(".stage, #grid").hidden = false;
      if (swipe) {
        renderCard(data.cards[0]);
        indexBadge.textContent = "Item " + data.page;
      } else {
        renderCards(data.cards);
        if (keyboard) grid.querySelector(".card-main")?.focus({preventScroll: true});
        if (replay) {
          const history = document.getElementById("history");
          history.hidden = false;
          history.textContent = "Recent history · " + data.history.map((i) => data.history_meta[i].title).join(" → ");
        } else {
          document.getElementById("pageLabel").textContent = "Page " + String(data.page).padStart(2, "0");
          document.querySelector(".foot").hidden = !data.cards.length;
          const more = document.getElementById("moreBtn");
          if (data.has_next) more.replaceChildren("Next page", icon("next"));
          else more.textContent = "End of picks";
        }
      }
      if (replay) {
        statusText.textContent = "Step " + data.step + " of 10 · View all four cards.";
      } else {
        const random = data.actual_model === "random";
        const source = random ? "Random picks" : algoSelect.selectedOptions[0].textContent;
        const hint = swipe ? "Like a pick to see more like it." : "Choose a poster to update your feed.";
        if (selected && action !== "dislike") main.dataset.lastPick = displayInfo(selected).name;
        const detail = random ? hint : "Based on “" + main.dataset.lastPick + "”";
        statusText.replaceChildren(icon(random ? "shuffle" : "model"), source);
        if (!swipe) {
          const pos = document.createElement("span");
          pos.className = "sr";
          pos.textContent = " · Page " + data.page + " · ";
          statusText.append(pos);
        }
        const info = document.createElement("span");
        info.className = "hint";
        info.textContent = detail;
        statusText.append(info);
        if (action === "like") message("Liked “" + main.dataset.lastPick + "”");
        if (action === "dislike") message("Disliked “" + displayInfo(selected).name + "”");
      }
      observe();
    } catch (e) {
      if (page) {
        datasetSelect.value = page.dataset_key;
        algoSelect.value = page.model_name;
        message(e.message + " · Try again or reset.");
      } else {
        statusText.textContent = e.message;
        const area = document.querySelector(".stage, #grid");
        area.hidden = true;
        resetBtn.textContent = "Try again";
      }
    } finally {
      busy = false;
      controls();
    }
  }
  document.addEventListener("visibilitychange", observe);
  for (const select of [datasetSelect, algoSelect]) {
    select.addEventListener("change", () => run("init"));
  }
  resetBtn.addEventListener("click", () => run("init"));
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
    message,
    stop,
    observe,
    canDiscuss: (id) => !busy && visible.has(id),
    get id() {
      return page?.page_id;
    },
  };
})();
