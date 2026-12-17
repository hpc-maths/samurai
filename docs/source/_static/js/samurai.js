// "/" focuses the search field of the header, as on most documentation sites.
document.addEventListener("keydown", (event) => {
  if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey)
    return;
  const target = event.target;
  if (target.closest("input, textarea, select, [contenteditable]")) return;
  const field = document.querySelector(".sm-search input");
  if (!field || field.offsetParent === null) return;
  event.preventDefault();
  field.focus();
});

// On Read the Docs, the addons API lists the active versions: the version label
// of the header becomes a selector that keeps the reader on the same page.
document.addEventListener("readthedocs-addons-data-ready", (event) => {
  const data = event.detail.data();
  const current = data.versions.current;
  const active = data.versions.active;
  document.querySelectorAll("[data-sm-version]").forEach((cell) => {
    const select = document.createElement("select");
    select.setAttribute("aria-label", cell.dataset.smLabel);
    for (const version of active) {
      const option = document.createElement("option");
      option.value = version.urls.documentation;
      option.textContent = version.slug;
      option.selected = version.slug === current.slug;
      select.append(option);
    }
    select.addEventListener("change", () => {
      const base = current.urls.documentation;
      const page = window.location.href.startsWith(base)
        ? window.location.href.slice(base.length)
        : "";
      window.location.href = select.value + page;
    });
    cell.replaceChildren(select);
  });
});

// The addons API also lists the translations of the project: a second selector
// switches language and keeps the reader on the same page, version and section.
// The two languages share their section anchors (_ext/translation.py).
const LANGUAGE_NAMES = { en: "English", fr: "Français" };

document.addEventListener("readthedocs-addons-data-ready", (event) => {
  const data = event.detail.data();
  const current = data.projects.current;
  const translations = data.projects.translations || [];
  if (translations.length === 0) return;
  const here = current.language.code;
  const projects = [current, ...translations];
  document.querySelectorAll("[data-sm-language]").forEach((cell) => {
    const select = document.createElement("select");
    select.setAttribute("aria-label", cell.dataset.smLabel);
    for (const project of projects) {
      const option = document.createElement("option");
      option.value = project.language.code;
      option.textContent =
        LANGUAGE_NAMES[project.language.code] || project.language.name;
      option.selected = project.language.code === here;
      select.append(option);
    }
    select.addEventListener("change", () => {
      // Read the Docs serves each language at /<language>/<version>/<page>.
      const url = new URL(window.location.href);
      const parts = url.pathname.split("/");
      const index = parts.indexOf(here);
      if (index < 0) return;
      parts[index] = select.value;
      url.pathname = parts.join("/");
      window.location.href = url.toString();
    });
    cell.replaceChildren(select);
    cell.hidden = false;
  });
});
