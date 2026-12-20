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
  if (datasetKey === "amazon_magazine_subscriptions")
    return "Amazon Magazine Subscriptions";
  return String(datasetKey || "Unknown Dataset");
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
  const enabled = new Set(
    (datasets || []).filter((x) => x.enabled).map((x) => x.key),
  );
  Array.from(datasetSelect.options).forEach((opt) => {
    opt.disabled = !enabled.has(opt.value);
  });

  if (enabled.has(selectedDataset)) {
    datasetSelect.value = selectedDataset;
    return;
  }

  if (!enabled.has(datasetSelect.value)) {
    const first = Array.from(datasetSelect.options).find(
      (opt) => !opt.disabled,
    );
    if (first) datasetSelect.value = first.value;
  }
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
  swipeDesc.textContent = clip(
    String(card.description || "No description available."),
  );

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

const initFeed = () => measured.run("init");
const moveUp = () => measured.run("previous");
const moveDown = () => measured.run("next");
const likeCurrentCard = () => measured.run("like", swipeCard.dataset.movieId);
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
