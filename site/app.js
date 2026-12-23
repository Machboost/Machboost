import { features } from "./features.js";

const DEFAULT_REPOSITORY = "Machboost/Machboost";
const RELEASE_TIMEOUT_MS = 4000;
const THINKING_MS = 1100;
const COPIED_MS = 1800;
// Any higher and the eyes would leave the face.
const MAX_LOOK_UP = -0.5;

const root = document.documentElement;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const find = (selector, within = document) => within.querySelector(selector);
const findAll = (selector, within = document) => [...within.querySelectorAll(selector)];

function make(tag, className = "", text = "") {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

function makeFace(...classes) {
  const face = make("span", ["face", ...classes].join(" "));
  face.setAttribute("aria-hidden", "true");
  return face;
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

// The first screen: a scripted talk with the main bot

const talks = [
  {
    say: "Brief me on my project every weekday.",
    reply:
      "I made a bot for that. It can’t read anything yet, so pick the folder it should look at.",
    card: { face: ["coat-orange", "tall"], title: "Morning project brief", detail: "New bot" },
  },
  {
    say: "Check my order. You’ll need my login.",
    reply:
      "The page is open beside us. Signing in is your part: take control, and hand the page back when you’re in.",
    mood: "asking",
  },
  {
    say: "Turn this week’s issues into a chart.",
    reply: "Done. You can click around in it, and it works offline.",
    card: { page: true, title: "Issues this week", detail: "Interactive page" },
  },
];

function talkCard({ face, title, detail }) {
  const card = make("div", "talk-card");
  const words = make("span");
  words.append(make("b", "", title), make("i", "", detail));
  card.append(face ? makeFace(...face) : make("span", "page-icon"), words);
  return card;
}

function initializeTalk() {
  const log = find("#talk-log");
  const face = find("#hero-face");
  const choices = find("#talk-say");
  let pending;

  const answer = ({ reply, card, mood }) => {
    setMood(face, mood);
    log.replaceChildren(make("p", "bubble", reply));
    if (card) log.append(talkCard(card));
  };
  const say = (talk, button) => {
    clearTimeout(pending);
    setMood(face, "thinking");
    findAll("button", choices).forEach((item) => {
      item.classList.toggle("is-quiet", item !== button);
    });
    log.replaceChildren(make("p", "bubble is-waiting", "Working"));
    pending = setTimeout(answer, THINKING_MS, talk);
  };

  talks.forEach((talk) => {
    const button = make("button", "", talk.say);
    button.type = "button";
    button.addEventListener("click", () => say(talk, button));
    choices.append(button);
  });
  choices.hidden = false;
}

// The big face looks at the pointer.
function initializeGaze() {
  const face = find("#hero-face");
  const hero = find(".hero");
  let frame;
  hero.addEventListener("pointermove", ({ clientX, clientY }) => {
    if (reducedMotion.matches || frame) return;
    frame = requestAnimationFrame(() => {
      frame = undefined;
      const box = face.getBoundingClientRect();
      const x = (clientX - box.left - box.width / 2) / (innerWidth / 2);
      const y = (clientY - box.top - box.width * 0.3) / (innerHeight / 2);
      face.style.setProperty("--look-x", Math.max(-1, Math.min(1, x)).toFixed(3));
      face.style.setProperty("--look-y", Math.max(MAX_LOOK_UP, Math.min(1, y)).toFixed(3));
    });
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

function initializeBrowser() {
  const demo = find("#browser-demo");
  const button = find("[data-browser-control]");
  const faces = findAll("[data-browser-face]");
  const show = (holder, { status, state, mood, action }) => {
    demo.dataset.holder = holder;
    find("[data-browser-status]").textContent = status;
    find("[data-browser-state]").textContent = state;
    button.textContent = action;
    faces.forEach((face) => setMood(face, mood));
  };
  const atWork = { status: "Reading the page", state: "Working", mood: "thinking", action: "Take control" };

  button.hidden = false;
  show("bot", atWork);
  button.addEventListener("click", () => {
    if (demo.dataset.holder === "person") {
      show("bot", { status: "Researcher is using this page", state: "Ready", action: "Take control" });
      find("[data-browser-step]").classList.remove("is-now");
      find("[data-browser-answer]").hidden = false;
    } else {
      show("person", {
        status: "You have control. Researcher is waiting.",
        state: "Waiting for you",
        action: "Hand back",
      });
    }
  });
}

function initializeDashboard() {
  const dashboard = find("#dashboard");
  const legend = find(".legend", dashboard);
  legend.hidden = false;
  findAll("button", legend).forEach((button) => {
    button.addEventListener("click", () => {
      const shown = button.getAttribute("aria-pressed") !== "true";
      button.setAttribute("aria-pressed", String(shown));
      findAll(`.chart [data-series="${button.dataset.series}"]`, dashboard).forEach((bar) => {
        bar.hidden = !shown;
      });
    });
  });
}

function initializeFeatures() {
  const live = features.filter((feature) => feature.live);
  find("#feature-list").append(
    ...live.map(({ id, face, ask, answer }) => {
      const item = make("li");
      const words = make("div");
      item.id = id;
      words.append(make("h3", "", ask), make("p", "", answer));
      item.append(makeFace(face), words);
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
initializeTalk();
initializeGaze();
initializeApproval();
initializeBrowser();
initializeDashboard();
initializeCopyButtons();
