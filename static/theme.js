// Apply the saved palette before painting either live view.
(() => {
  const key = "websim.theme";
  const root = document.documentElement;
  const meta = document.querySelector('meta[name="theme-color"]');
  let toggle;

  function apply(theme) {
    const dark = theme !== "light";
    root.dataset.theme = dark ? "dark" : "light";
    meta.content = dark ? "#101117" : "#f8f8fc";
    if (toggle) {
      toggle.setAttribute("aria-checked", String(dark));
      toggle.title = dark ? "Switch to light mode" : "Switch to dark mode";
    }
  }

  function restore() {
    try {
      apply(localStorage.getItem(key));
    } catch {
      apply(root.dataset.theme);
    }
  }

  function save(theme) {
    apply(theme);
    try {
      localStorage.setItem(key, root.dataset.theme);
    } catch {
      // Storage may be disabled. Keep the theme for this page.
    }
  }

  restore();
  window.addEventListener("storage", (event) => {
    if (event.key === key || event.key === null) restore();
  });
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) restore();
  });

  document.addEventListener("DOMContentLoaded", () => {
    toggle = document.getElementById("themeToggle");
    apply(root.dataset.theme);

    let startX;
    let draggedTo;
    toggle.addEventListener("pointerdown", (event) => {
      if (!event.isPrimary || event.button !== 0) return;
      startX = event.clientX;
      draggedTo = null;
      toggle.setPointerCapture(event.pointerId);
    });
    toggle.addEventListener("pointermove", (event) => {
      if (!event.isPrimary || startX == null) return;
      const delta = event.clientX - startX;
      if (Math.abs(delta) < 6 && !draggedTo) return;
      const bounds = toggle.getBoundingClientRect();
      const dark = event.clientX >= bounds.left + bounds.width / 2;
      draggedTo = dark ? "dark" : "light";
      toggle.setAttribute("aria-checked", String(dark));
    });
    toggle.addEventListener("pointerup", (event) => {
      if (!event.isPrimary || startX == null) return;
      startX = null;
      // A touch drag can end without a click. Commit at release on all devices.
      if (draggedTo) save(draggedTo);
    });
    toggle.addEventListener("pointercancel", () => {
      startX = draggedTo = null;
      apply(root.dataset.theme);
    });
    toggle.addEventListener("click", (event) => {
      if (!event.detail || !draggedTo) {
        save(root.dataset.theme === "dark" ? "light" : "dark");
      }
      draggedTo = null;
    });
  });
})();
