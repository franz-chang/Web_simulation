const datasetSelect = document.getElementById("datasetSelect");
const algoSelect = document.getElementById("algoSelect");
const resetBtn = document.getElementById("resetBtn");
const upBtn = document.getElementById("upBtn");
const downBtn = document.getElementById("downBtn");
const likeBtn = document.getElementById("likeBtn");
const statusText = document.getElementById("statusText");
const swipeCard = document.getElementById("swipeCard");
const swipePoster = document.getElementById("swipePoster");
const swipeTitle = document.getElementById("swipeTitle");
const swipeDesc = document.getElementById("swipeDesc");
const datasetBadge = document.getElementById("datasetBadge");
const modelBadge = document.getElementById("modelBadge");
const indexBadge = document.getElementById("indexBadge");

const feedState = {
  history: [],
  cursor: -1,
  queue: [],
  loading: false,
  personalized: false,
  hasNext: false,
};

function clip(text, maxLen = 160) {
  if (!text) return "";
  return text.length > maxLen ? `${text.slice(0, maxLen)}...` : text;
}

function modelLabel(modelName) {
  if (modelName === "poprec") return "PopRec";
  if (modelName === "bprmf") return "BPR-MF";
  if (modelName === "gru4rec") return "GRU4Rec";
  if (modelName === "bert4rec") return "BERT4Rec";
  if (modelName === "lightgcn") return "LightGCN";
  if (modelName === "multvae") return "Mult-VAE";
  if (modelName === "sasrec") return "SASRec";
  if (!modelName) return "Random";
  return String(modelName).toUpperCase();
}

function datasetLabel(datasetKey) {
  if (datasetKey === "ml1m") return "MovieLens-1M";
  if (datasetKey === "amazon_all_beauty") return "Amazon All Beauty";
  if (datasetKey === "amazon_magazine_subscriptions") return "Amazon Magazine Subscriptions";
  return String(datasetKey || "Unknown Dataset");
}

function syncMeta() {
  if (datasetBadge) {
    datasetBadge.textContent = datasetLabel(datasetSelect.value);
  }
  if (modelBadge) {
    modelBadge.textContent = modelLabel(algoSelect.value);
  }
  if (indexBadge) {
    indexBadge.textContent = feedState.cursor >= 0 ? `Item ${feedState.cursor + 1}` : "Item 0";
  }
}

function currentCard() {
  if (feedState.cursor < 0 || feedState.cursor >= feedState.history.length) {
    return null;
  }
  return feedState.history[feedState.cursor];
}

function dedupeCards(cards) {
  const seen = new Set();
  const out = [];
  for (const card of cards || []) {
    const itemId = String(card?.id || "").trim();
    if (!itemId || seen.has(itemId)) continue;
    seen.add(itemId);
    out.push(card);
  }
  return out;
}

function applyAvailableModels(models, selectedModel) {
  const allowed = new Set(models || []);
  Array.from(algoSelect.options).forEach((opt) => {
    opt.disabled = !allowed.has(opt.value);
  });

  if (allowed.size === 0) {
    return;
  }

  if (allowed.has(selectedModel)) {
    algoSelect.value = selectedModel;
    return;
  }

  if (!allowed.has(algoSelect.value)) {
    const first = Array.from(algoSelect.options).find((opt) => !opt.disabled);
    if (first) algoSelect.value = first.value;
  }
}

function applyAvailableDatasets(datasets, selectedDataset) {
  const enabled = new Set((datasets || []).filter((x) => x.enabled).map((x) => x.key));
  Array.from(datasetSelect.options).forEach((opt) => {
    opt.disabled = !enabled.has(opt.value);
  });

  if (enabled.has(selectedDataset)) {
    datasetSelect.value = selectedDataset;
    return;
  }

  if (!enabled.has(datasetSelect.value)) {
    const first = Array.from(datasetSelect.options).find((opt) => !opt.disabled);
    if (first) datasetSelect.value = first.value;
  }
}

function syncButtons() {
  upBtn.disabled = feedState.loading || feedState.cursor <= 0;
  downBtn.disabled = feedState.loading || feedState.cursor < 0;
  likeBtn.disabled = feedState.loading || feedState.cursor < 0;
  resetBtn.disabled = feedState.loading;
  syncMeta();
}

function renderCard(card, withAnimation = false) {
  if (!card) {
    swipePoster.src = "";
    swipePoster.alt = "No recommendation available";
    swipeTitle.textContent = "No Recommendation Available";
    swipeDesc.textContent = 'Click "Random Reset" to load a new item.';
    return;
  }

  swipePoster.src = String(card.image || "");
  swipePoster.alt = String(card.title || "Recommended content");
  swipeTitle.textContent = String(card.title || "Untitled Item");
  swipeDesc.textContent = clip(String(card.description || "No description available."));

  if (withAnimation) {
    swipeCard.classList.remove("card-enter");
    void swipeCard.offsetWidth;
    swipeCard.classList.add("card-enter");
  }
}

async function fetchJSON(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.error || `HTTP ${response.status}`);
  }
  return data;
}

async function initFeed() {
  if (feedState.loading) return;
  feedState.loading = true;
  syncButtons();

  const modelName = algoSelect.value;
  const datasetKey = datasetSelect.value;
  statusText.textContent = `Initializing: ${datasetLabel(datasetKey)} / ${modelLabel(modelName)} ...`;

  try {
    const data = await fetchJSON(
      `/api/init?dataset_key=${encodeURIComponent(datasetKey)}&model_name=${encodeURIComponent(modelName)}`
    );

    applyAvailableDatasets(data.available_datasets, data.dataset_key);
    applyAvailableModels(data.available_models, data.model_name);

    const cards = dedupeCards(data.cards);
    feedState.history = [];
    feedState.queue = [];
    feedState.cursor = -1;
    feedState.personalized = false;
    feedState.hasNext = false;

    if (cards.length > 0) {
      feedState.history.push(cards[0]);
      feedState.cursor = 0;
      feedState.queue = cards.slice(1);
      renderCard(cards[0], true);
      statusText.textContent = `${data.dataset_label || datasetLabel(data.dataset_key)} / ${modelLabel(data.model_name)} loaded the first item.`;
    } else {
      renderCard(null);
      statusText.textContent = "No content is available after initialization. Please try Random Reset.";
    }
  } catch (err) {
    renderCard(null);
    statusText.textContent = `Initialization failed: ${err.message}`;
  } finally {
    feedState.loading = false;
    syncButtons();
  }
}

function moveUp() {
  if (feedState.loading) return;
  if (feedState.cursor <= 0) {
    statusText.textContent = "You are already at the first item.";
    return;
  }
  feedState.cursor -= 1;
  renderCard(currentCard(), true);
  statusText.textContent = `Viewing item ${feedState.cursor + 1} again.`;
  syncButtons();
}

function unseenCards(cards) {
  const seen = new Set(feedState.history.map((card) => String(card.id || "")));
  return dedupeCards(cards).filter((card) => !seen.has(String(card.id || "")));
}

async function likeCurrentCard() {
  if (feedState.loading) return;
  const card = currentCard();
  if (!card) return;

  feedState.loading = true;
  syncButtons();
  statusText.textContent = `Updating recommendations from ${card.title}...`;

  const modelName = algoSelect.value;
  const datasetKey = datasetSelect.value;

  try {
    const data = await fetchJSON("/api/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        movie_id: String(card.id || ""),
        model_name: modelName,
        dataset_key: datasetKey,
      }),
    });
    applyAvailableDatasets(data.available_datasets, data.dataset_key);
    applyAvailableModels(data.available_models, data.model_name);
    feedState.history = feedState.history.slice(0, feedState.cursor + 1);
    feedState.personalized = true;
    feedState.hasNext = Boolean(data.has_next);
    feedState.queue = unseenCards(data.cards);
    statusText.textContent = `Liked ${card.title}. Swipe down to see updated recommendations.`;
  } catch (err) {
    statusText.textContent = `Could not update recommendations: ${err.message}`;
  } finally {
    feedState.loading = false;
    syncButtons();
  }
}

async function loadMoreCards() {
  const datasetKey = datasetSelect.value;
  if (!feedState.personalized) {
    for (let attempt = 0; attempt < 3; attempt += 1) {
      const data = await fetchJSON(
        `/api/init?dataset_key=${encodeURIComponent(datasetKey)}&model_name=${encodeURIComponent(algoSelect.value)}`
      );
      applyAvailableDatasets(data.available_datasets, data.dataset_key);
      applyAvailableModels(data.available_models, data.model_name);
      const cards = unseenCards(data.cards);
      if (cards.length > 0) return cards;
    }
    return [];
  }

  while (feedState.hasNext) {
    const data = await fetchJSON("/api/next", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_key: datasetKey }),
    });
    feedState.hasNext = Boolean(data.has_next);
    const cards = unseenCards(data.cards);
    if (cards.length > 0) return cards;
  }
  return [];
}

async function moveDown() {
  if (feedState.loading) return;

  if (feedState.cursor >= 0 && feedState.cursor < feedState.history.length - 1) {
    feedState.cursor += 1;
    renderCard(currentCard(), true);
    statusText.textContent = `Continuing to item ${feedState.cursor + 1}.`;
    syncButtons();
    return;
  }

  if (feedState.queue.length > 0) {
    const nextCard = feedState.queue.shift();
    feedState.history.push(nextCard);
    feedState.cursor = feedState.history.length - 1;
    renderCard(nextCard, true);
    statusText.textContent = `Swiped down to item ${feedState.cursor + 1}.`;
    syncButtons();
    return;
  }

  const current = currentCard();
  if (!current) {
    statusText.textContent = 'No content is loaded. Please click "Random Reset" first.';
    return;
  }

  feedState.loading = true;
  syncButtons();
  statusText.textContent = "Loading more movies...";

  try {
    const cards = await loadMoreCards();
    if (cards.length === 0) {
      statusText.textContent = 'No more movies are available. Use "Random Reset" to continue.';
      return;
    }

    feedState.history.push(cards[0]);
    feedState.cursor = feedState.history.length - 1;
    feedState.queue = cards.slice(1);
    renderCard(cards[0], true);

    statusText.textContent = `${datasetLabel(datasetSelect.value)} / ${modelLabel(algoSelect.value)} swiped down to item ${feedState.cursor + 1}.`;
  } catch (err) {
    statusText.textContent = `Swipe-down failed: ${err.message}`;
  } finally {
    feedState.loading = false;
    syncButtons();
  }
}

upBtn.addEventListener("click", moveUp);
downBtn.addEventListener("click", moveDown);
likeBtn.addEventListener("click", likeCurrentCard);
resetBtn.addEventListener("click", initFeed);
datasetSelect.addEventListener("change", initFeed);
algoSelect.addEventListener("change", initFeed);

window.addEventListener("keydown", (event) => {
  if (event.key === "ArrowUp") {
    event.preventDefault();
    moveUp();
  } else if (event.key === "ArrowDown") {
    event.preventDefault();
    moveDown();
  }
});

initFeed();
