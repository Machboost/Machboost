import { features } from "./features.js";

const DEFAULT_REPOSITORY = "Machboost/Machboost";
const RELEASE_TIMEOUT_MS = 4000;
const COPIED_MS = 1800;

const root = document.documentElement;
const find = (selector, within = document) => within.querySelector(selector);
const findAll = (selector, within = document) => [...within.querySelectorAll(selector)];

function make(tag, className = "", text = "") {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

function setMood(face, mood) {
  face.classList.remove("is-thinking", "is-asking", "is-stuck");
  if (mood) face.classList.add(`is-${mood}`);
}

// Links

function repositoryName() {
  const name = root.dataset.repository ?? "";
  return /^[\w.-]+\/[\w.-]+$/.test(name) ? name : DEFAULT_REPOSITORY;
}

const repository = repositoryName();

function initializeRepositoryLinks() {
  findAll("[data-repository-path]").forEach((link) => {
    link.href = `https://github.com/${repository}${link.dataset.repositoryPath}`;
  });
}

function isReleaseFile(address) {
  const url = new URL(address);
  const folder = `/${repository}/releases/download/`.toLowerCase();
  return url.origin === "https://github.com" && url.pathname.toLowerCase().startsWith(folder);
}

async function newestDiskImage() {
  const response = await fetch(`https://api.github.com/repos/${repository}/releases/latest`, {
    headers: { Accept: "application/vnd.github+json" },
    referrerPolicy: "no-referrer",
    signal: AbortSignal.timeout(RELEASE_TIMEOUT_MS),
  });
  if (!response.ok) throw new Error("Release unavailable");
  const { assets } = await response.json();
  const image = assets.find(({ name }) => /^MachBoost-.*-arm64\.dmg$/.test(name));
  if (!isReleaseFile(image.browser_download_url)) throw new Error("Unexpected address");
  return image.browser_download_url;
}

// GitHub is contacted only after someone asks for the download. Without an answer, or with a
// modified click, the link still leads to the release page.
function initializeDownloads() {
  findAll("[data-download]").forEach((link) => {
    link.addEventListener("click", async (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      location.assign(await newestDiskImage().catch(() => link.href));
    });
  });
}

function initializeMenu() {
  const menu = find("#site-nav");
  menu.addEventListener("click", (event) => {
    if (event.target.closest("a") && menu.matches(":popover-open")) menu.hidePopover();
  });
}

// Tabs

function initializeTabs() {
  findAll("[data-tabs]").forEach((list) => {
    const tabs = findAll("button", list);
    const panelOf = (tab) => document.getElementById(tab.getAttribute("aria-controls"));
    const select = (tab) =>
      tabs.forEach((item) => {
        item.setAttribute("aria-selected", String(item === tab));
        item.tabIndex = item === tab ? 0 : -1;
        panelOf(item).hidden = item !== tab;
      });

    list.setAttribute("role", "tablist");
    list.setAttribute("aria-orientation", list.dataset.tabs);
    tabs.forEach((tab, index) => {
      tab.setAttribute("role", "tab");
      panelOf(tab).setAttribute("role", "tabpanel");
      panelOf(tab).setAttribute("aria-labelledby", tab.id);
      tab.addEventListener("click", () => select(tab));
      tab.addEventListener("keydown", (event) => {
        const next = {
          ArrowDown: index + 1,
          ArrowRight: index + 1,
          ArrowUp: index - 1,
          ArrowLeft: index - 1,
          Home: 0,
          End: -1,
        }[event.key];
        if (next === undefined) return;
        event.preventDefault();
        const target = tabs.at(next % tabs.length);
        select(target);
        target.focus();
      });
    });
    select(tabs[0]);
  });
}

// The rest of the page

function initializePause() {
  const button = find("[data-pause]");
  button.hidden = false;
  button.addEventListener("click", () => {
    const paused = root.classList.toggle("bots-paused");
    find("[data-pause-label]").textContent = paused ? "Resume bots" : "Pause bots";
  });
}

function initializeApproval() {
  const buttons = find("[data-triage-buttons]");
  const outcomes = {
    approve: {
      mood: "thinking",
      status: "Working",
      title: "Looking around: back at work.",
      note: "Approved, once. The next call asks again.",
    },
    deny: {
      status: "Ready",
      title: "Eyes open: ready when you are.",
      note: "Denied. The bot is told, and works with what it has.",
    },
  };
  buttons.hidden = false;
  buttons.addEventListener("click", ({ target }) => {
    const outcome = outcomes[target.dataset.triage];
    if (!outcome) return;
    findAll("[data-triage-face]").forEach((face) => setMood(face, outcome.mood));
    const status = find("[data-triage-status]");
    status.textContent = outcome.status;
    status.classList.remove("is-amber");
    find("[data-triage-title]").textContent = outcome.title;
    find("[data-triage-note]").textContent = outcome.note;
    find("#crew-triage-panel").focus();
    buttons.hidden = true;
  });
}

function initializeFeatures() {
  const live = features.filter((feature) => feature.live);
  find("#feature-list").append(
    ...live.map(({ id, ask, answer }) => {
      const item = make("li");
      item.id = id;
      item.append(make("h3", "", ask), make("p", "", answer));
      return item;
    }),
  );
  find("#more").hidden = live.length === 0;
}

function initializeCopyButtons() {
  findAll(".copy").forEach((button) => {
    const label = button.firstChild;
    const announce = find("#announce");
    button.hidden = false;
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(find("code", button.parentElement).textContent);
        label.textContent = "Copied";
        announce.textContent = "Copied to the clipboard.";
      } catch {
        announce.textContent = "Could not copy. Select the text to copy it yourself.";
        label.textContent = "Select to copy";
      }
      setTimeout(() => (label.textContent = "Copy"), COPIED_MS);
    });
  });
}

initializeRepositoryLinks();
initializeFeatures();
initializeTabs();
initializeMenu();
initializeDownloads();
initializePause();
initializeApproval();
initializeCopyButtons();
