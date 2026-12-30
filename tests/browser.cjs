const { chromium } = require("playwright-core"),
  assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH,
    headless: true,
  });
  const base = process.argv[2],
    p = await browser.newPage({ viewport: { width: 1360, height: 900 } });
  p.setDefaultTimeout(15000);
  let errors = [],
    seen = [],
    data = null;
  p.on("pageerror", (e) => errors.push(String(e)));
  p.on("response", async (r) => {
    if (!r.url().includes("/api/")) return;
    if (r.status() !== 200) errors.push(r.url() + " " + r.status());
    try {
      let reply = await r.json();
      if (r.url().endsWith("/exposure"))
        seen.push(
          ...r
            .request()
            .postDataJSON()
            .items.map((z) => z.id),
        );
      if (reply.cards) data = reply;
    } catch {}
  });
  async function loaded(selector) {
    await p.waitForSelector(selector + '[data-exposed="true"]');
  }
  try {
    await p.goto(base + "/?seed=15");
    await loaded(".card-main");
    await p.waitForTimeout(200);
    const n = seen.length;
    console.log("grid visible / delivered", n, data.cards.length);
    assert(n > 0 && n < 8);
    const toggle = p.getByRole("switch", { name: "Dark mode" });
    async function checkTheme(theme) {
      assert.equal(await p.locator("html").getAttribute("data-theme"), theme);
      assert.equal(await toggle.getAttribute("aria-checked"), String(theme === "dark"));
      assert.equal(await p.locator("html").evaluate(el => getComputedStyle(el).colorScheme), theme);
      if (await p.locator("#moreBtn").count()) {
        const [top, bottom] = await p.locator("#nextBtn, #moreBtn").evaluateAll(buttons =>
          buttons.map(button => {
            const { backgroundColor, color } = getComputedStyle(button);
            return { backgroundColor, color };
          }),
        );
        assert.deepEqual(bottom, top);
        assert.ok((await p.locator("#moreBtn").boundingBox()).width >= 200);
      }
    }
    const gridPage = data.page_id;
    await checkTheme("dark");
    await toggle.click();
    await checkTheme("light");
    assert.equal(data.page_id, gridPage);
    const clicked = await p
      .locator(".card-main[data-exposed=true]")
      .first()
      .getAttribute("data-movie-id");
    await Promise.all([
      p.waitForResponse("**/api/select"),
      p.locator(".card-main[data-exposed=true]").first().click(),
    ]);
    await p.waitForFunction(
      () =>
        document.querySelector("#statusText").textContent.includes("Page 1") &&
        !document.querySelector("#nextBtn").disabled,
    );
    assert.deepEqual(data.history, [clicked]);
    await Promise.all([p.waitForResponse("**/api/next"), p.click("#nextBtn")]);
    await p.waitForFunction(() =>
      document.querySelector("#statusText").textContent.includes("Page 2"),
    );
    await loaded(".card-main");
    assert.equal(await p.locator(".card").count(), 8);
    assert.equal(await p.locator("#grid > :not(.card)").count(), 0);
    await Promise.all([p.waitForResponse("**/api/next"), p.click("#moreBtn")]);
    await p.waitForFunction(() =>
      document.querySelector("#statusText").textContent.includes("Page 3"),
    );
    console.log("grid click + next passed");
    seen = [];
    await p.goto(base + "/swipe?seed=15");
    await loaded("#swipeCard");
    await p.waitForTimeout(150);
    await checkTheme("light");
    const swipePage = data.page_id;
    const track = await toggle.boundingBox();
    await p.mouse.move(track.x + 12, track.y + track.height / 2);
    await p.mouse.down();
    await p.mouse.move(track.x + track.width - 12, track.y + track.height / 2, { steps: 5 });
    await p.mouse.up();
    await checkTheme("dark");
    await toggle.press("Space");
    await checkTheme("light");
    assert.equal(data.page_id, swipePage);
    console.log("grid and swipe theme, stored preference, drag and keyboard passed");
    assert.equal(seen.length, 1);
    const first = seen[0];
    for (const [button, count] of [
      ["downBtn", 2],
      ["upBtn", 3],
      ["likeBtn", 4],
    ]) {
      await p.click("#" + button);
      await p.waitForFunction(
        (n) =>
          document.querySelector("#indexBadge").textContent === "Item " + n,
        count === 2 ? 2 : 1,
      );
      await p.waitForFunction(
        () => !document.querySelector("#likeBtn").disabled,
      );
      assert.equal(seen.length, count);
    }
    assert.equal(seen[2], first);
    assert.deepEqual(data.history, [first]);
    const disliked = seen[3];
    const [negative] = await Promise.all([
      p.waitForResponse("**/api/dislike"),
      p.click("#dislikeBtn"),
    ]);
    const after = await negative.json();
    assert.deepEqual(after.history, [first]);
    assert.equal(after.totals.dislikes, 1);
    assert.equal(after.totals.likes, 1);
    assert.notEqual(after.cards[0].id, disliked);
    await loaded("#swipeCard");
    assert.equal(await p.isDisabled("#upBtn"), true);
    for (const [width, minSize] of [[1360, 88], [390, 72], [320, 64]]) {
      await p.setViewportSize({ width, height: 900 });
      let right = 0;
      for (const id of ["upBtn", "downBtn", "likeBtn", "dislikeBtn"]) {
        const button = p.locator("#" + id);
        const box = await button.boundingBox();
        assert.ok(box.x >= right && box.x + box.width <= width, id);
        right = box.x + box.width;
        if (id === "upBtn" || id === "downBtn") {
          assert.ok(box.width >= minSize && box.width === box.height);
          assert.ok((await button.locator("svg").boundingBox()).width >= minSize * 0.45);
        }
      }
    }
    await p.setViewportSize({ width: 1360, height: 900 });
    console.log("swipe single view, next, previous, like and dislike passed");
    await p.goto(base + "/replay?model_name=sasrec&user_index=0&seed=13");
    assert.equal(await toggle.count(), 0);
    for (let i = 1; i <= 10; i++) {
      await p.waitForFunction(
        (n) =>
          document.querySelectorAll(".card-main[data-exposed=true]").length ===
            4 &&
          document
            .querySelector("#statusText")
            .textContent.includes("Step " + n + " of 10"),
        i,
      );
      assert.equal(data.step, i);
      assert.equal(data.cards.length, 4);
      assert.equal(data.has_next, false);
      assert.equal(await p.locator(".poster,.comment-block").count(), 0);
      await p.click(i % 2 ? ".card-main" : "#nextBtn");
    }
    await p.waitForFunction(() =>
      document.body.innerText.includes("Replay complete"),
    );
    console.log("fixed 10 decisions passed");
    assert.deepEqual(errors, []);
  } catch (e) {
    console.log(
      errors,
      await p.locator("#statusText").textContent(),
      seen.length,
    );
    throw e;
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
