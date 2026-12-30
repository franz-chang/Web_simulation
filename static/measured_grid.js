const grid = document.getElementById("grid");
const nextBtn = document.getElementById("nextBtn");
const detail = document.getElementById("detail");
const historyCommentSelect = document.getElementById("historyCommentSelect");
const historyCommentsEnabled = () => historyCommentSelect?.value === "show";
let discussion;
let currentCards = [];

function textNode(tag, name, text) {
  const node = document.createElement(tag);
  node.className = name;
  node.textContent = text;
  return node;
}

function poster(card) {
  const art = document.createElement("span");
  art.className = "art";
  const img = document.createElement("img");
  img.className = "poster";
  art.append(img, textNode("span", "fallback", "Artwork unavailable"));
  showArtwork(img, card);
  return art;
}

function renderCards(cards) {
  currentCards = cards;
  if (!cards.length) {
    grid.replaceChildren(textNode("p", "empty", "No picks available. Reset to start again."));
    return;
  }
  grid.replaceChildren(...cards.map((card) => {
    const {name, facts} = displayInfo(card);
    const article = document.createElement("article");
    article.className = "card";
    const select = document.createElement("button");
    select.type = "button";
    select.className = "card-main";
    select.dataset.movieId = article.dataset.movieId = card.id;
    select.setAttribute("aria-label", "Choose " + card.title);
    select.addEventListener("click", () => measured.run("select", card.id));
    article.append(select);
    if (measured.replay) {
      select.append(textNode("span", "title", card.title), textNode("span", "desc", card.description));
      return article;
    }
    const art = poster(card);
    art.append(rating(card));
    const title = textNode("span", "title", name);
    title.title = card.title;
    select.append(art, title);
    if (facts) select.append(textNode("span", "facts", facts));
    if (card.description) select.append(textNode("span", "desc", card.description));

    const comments = document.createElement("button");
    comments.className = "discuss";
    comments.type = "button";
    comments.append(icon("chat"));
    comments.title = "Details and comments";
    comments.setAttribute("aria-label", comments.title + " for " + card.title);
    comments.setAttribute("aria-haspopup", "dialog");
    comments.addEventListener("click", () => openDetails(card, comments));
    comments.classList.toggle("has-comments", Boolean(card.comments?.length));
    article.append(comments);
    return article;
  }));
}

function showComments(comments) {
  const list = detail.querySelector(".comment-list");
  discussion.card.comments = comments;
  discussion.trigger.classList.toggle("has-comments", Boolean(comments.length));
  list.replaceChildren();
  if (!comments.length) list.append(textNode("p", "comment-empty", "No comments yet."));
  for (const c of comments) {
    const row = document.createElement("div");
    row.className = "comment-row";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "comment-like-btn";
    btn.setAttribute("aria-label", "Like this comment · " + c.like_count + " likes");
    btn.append(icon("heart"), String(c.like_count || 0));
    btn.addEventListener("click", () => saveComment({comment_id: c.id}, btn));
    row.append(textNode("span", "comment-text", c.text), btn);
    list.append(row);
  }
}

function openDetails(card, trigger) {
  if (!measured.canDiscuss(card.id)) {
    measured.message("Keep the poster in view for half a second to open details.");
    return;
  }
  const {name, facts} = displayInfo(card);
  discussion = {card, trigger};
  document.getElementById("detailArt").replaceChildren(poster(card));
  document.getElementById("detailTitle").textContent = name;
  document.getElementById("detailMeta").replaceChildren(rating(card), facts);
  document.getElementById("detailDesc").textContent = card.description || "";
  document.getElementById("chooseBtn").firstChild.textContent =
    datasetSelect.value === "ml1m" ? "Choose this movie " : "Choose this product ";
  detail.querySelector(".comment-input").value = "";
  document.getElementById("commentStatus").textContent = "";
  showComments(card.comments || []);
  measured.stop();
  detail.showModal();
  detail.scrollTop = 0;
}

async function saveComment(fields, button) {
  const current = discussion;
  const input = detail.querySelector(".comment-input");
  const status = document.getElementById("commentStatus");
  const like = Boolean(fields.comment_id);
  if (!like && !fields.text) {
    status.textContent = "Enter a comment before posting.";
    return;
  }
  button.disabled = true;
  if (!like) input.disabled = true;
  status.textContent = "Saving…";
  try {
    const data = await fetchJSON(like ? "/api/comment/like" : "/api/comment", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        ...fields, dataset_key: datasetSelect.value, page_id: measured.id,
        item_id: current.card.id, include_history_comments: historyCommentsEnabled(),
      }),
    });
    if (current !== discussion) return;
    showComments(data.comments || []);
    if (!like) input.value = "";
    status.textContent = like ? "Comment liked." : "Comment posted.";
  } catch (error) {
    if (current === discussion) status.textContent = error.message + " · Try again.";
  } finally {
    button.disabled = false;
    if (!like) input.disabled = false;
  }
}

async function refreshComments() {
  const current = discussion;
  const status = document.getElementById("commentStatus");
  const ids = Array.from(grid.children, (el) => el.dataset.movieId);
  const params = new URLSearchParams({
    dataset_key: datasetSelect.value, item_ids: ids.join(","),
    include_history_comments: historyCommentsEnabled() ? "1" : "0",
  });
  historyCommentSelect.disabled = true;
  try {
    const data = await fetchJSON("/api/comments?" + params);
    if (current !== discussion) return;
    const map = data.comments_by_item || {};
    for (const card of currentCards) card.comments = map[card.id] || [];
    for (const el of grid.children) {
      const comments = map[el.dataset.movieId] || [];
      el.querySelector(".discuss").classList.toggle("has-comments", Boolean(comments.length));
    }
    showComments(map[current.card.id] || []);
    status.textContent = "";
  } catch (error) {
    historyCommentSelect.value = historyCommentsEnabled() ? "hide" : "show";
    status.textContent = error.message + " · Try again.";
  } finally {
    historyCommentSelect.disabled = false;
  }
}

nextBtn.addEventListener("click", () => measured.run(measured.replay ? "skip" : "next"));
if (!measured.replay) {
  document.getElementById("topBtn").onclick = () => window.scrollTo(0, 0);
  document.getElementById("moreBtn").onclick = () => measured.run("next");
  detail.querySelector(".close").onclick = () => detail.close();
  detail.addEventListener("click", (event) => {
    if (event.target === detail) detail.close();
  });
  detail.addEventListener("close", () => {
    discussion = null;
    measured.observe();
  });
  document.getElementById("chooseBtn").onclick = () => {
    detail.close();
    measured.run("select", discussion.card.id);
  };
  detail.querySelector("form").onsubmit = (event) => {
    event.preventDefault();
    saveComment({text: detail.querySelector(".comment-input").value.trim()},
      detail.querySelector(".comment-submit-btn"));
  };
  historyCommentSelect.onchange = refreshComments;
}

measured.run("init");
