const swipeCard = document.getElementById("swipeCard");
const indexBadge = document.getElementById("indexBadge");
const desc = document.getElementById("swipeDesc");
const expand = document.getElementById("expandBtn");
const up = document.getElementById("upBtn");
const down = document.getElementById("downBtn");
const like = document.getElementById("likeBtn");
const dislike = document.getElementById("dislikeBtn");

function renderCard(card) {
  const {name, facts} = displayInfo(card);
  swipeCard.dataset.movieId = card.id;
  delete swipeCard.dataset.exposed;
  showArtwork(document.getElementById("swipePoster"), card);
  document.getElementById("swipeTitle").textContent = name;
  document.getElementById("swipeMeta").replaceChildren(rating(card), facts);
  desc.textContent = card.description || "";
  expand.setAttribute("aria-expanded", "false");
  desc.classList.remove("expanded");
  updateExpand();
  swipeCard.classList.remove("card-enter");
  void swipeCard.offsetWidth;
  swipeCard.classList.add("card-enter");
}

function updateExpand() {
  const expanded = desc.classList.contains("expanded");
  expand.hidden = !expanded && desc.scrollHeight <= desc.clientHeight + 1;
  expand.textContent = expanded ? "Show less" : "Read more";
  expand.setAttribute("aria-expanded", String(expanded));
}
expand.onclick = () => {
  desc.classList.toggle("expanded");
  updateExpand();
};
window.addEventListener("resize", updateExpand);
up.onclick = () => measured.run("previous");
down.onclick = () => measured.run("next");
like.onclick = () => measured.run("like", swipeCard.dataset.movieId);
dislike.onclick = () => measured.run("dislike", swipeCard.dataset.movieId);

window.addEventListener("keydown", (event) => {
  if (event.target.closest("select, input, textarea") || event.altKey || event.metaKey || event.ctrlKey) return;
  if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
  event.preventDefault();
  (event.key === "ArrowDown" ? down : up).click();
});

const art = swipeCard.querySelector(".art");
let start;
art.addEventListener("pointerdown", (event) => {
  if (!event.isPrimary || event.pointerType === "mouse") return;
  art.setPointerCapture(event.pointerId);
  start = {x: event.clientX, y: event.clientY};
});
art.addEventListener("pointercancel", () => { start = null; });
art.addEventListener("pointerup", (event) => {
  if (!start || !event.isPrimary) return;
  const delta = event.clientY - start.y;
  if (Math.abs(delta) > Math.max(48, Math.abs(event.clientX - start.x) * 1.5)) {
    (delta < 0 ? down : up).click();
  }
  start = null;
});

measured.run("init");
