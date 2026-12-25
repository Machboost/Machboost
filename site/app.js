const DEFAULT_REPOSITORY = "Machboost/Machboost";
const RELEASE_TIMEOUT_MS = 4000;
const COPIED_MS = 1800;
const COUNT_MS = 1100;
const SEEN_SHARE = 0.6;

const root = document.documentElement;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const find = (selector, within = document) => within.querySelector(selector);
const findAll = (selector, within = document) => [...within.querySelectorAll(selector)];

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

function initializeCopyButtons() {
  const announce = find("#announce");
  findAll("[data-copy]").forEach((button) => {
    button.hidden = false;
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(button.dataset.copy);
        button.classList.add("is-copied");
        announce.textContent = "Copied to the clipboard.";
        setTimeout(() => button.classList.remove("is-copied"), COPIED_MS);
      } catch {
        // The command is selected instead, ready for the keyboard.
        getSelection().selectAllChildren(button.previousElementSibling);
        announce.textContent = "Could not copy. The command is selected, so you can copy it yourself.";
      }
    });
  });
}

// Charts

function whenSeen(element, play) {
  const seen = new IntersectionObserver(
    ([entry]) => {
      if (!entry.isIntersecting) return;
      seen.disconnect();
      play();
    },
    { threshold: SEEN_SHARE },
  );
  seen.observe(element);
}

// The waits in the first chart, replayed at their real length.
function initializeRace() {
  if (reducedMotion.matches) return;
  const race = find("#race");
  const replay = find("[data-replay]", race);
  const lanes = findAll("dd", race).map((lane) => {
    const bar = find("progress", lane);
    return { bar, time: find("b", lane), seconds: bar.value };
  });
  const longest = Math.max(...lanes.map(({ seconds }) => seconds));
  let frame;

  const play = () => {
    cancelAnimationFrame(frame);
    const start = performance.now();
    const step = (now) => {
      const elapsed = Math.max(0, now - start) / 1000;
      lanes.forEach(({ bar, time, seconds }) => {
        bar.value = Math.min(elapsed, seconds);
        time.textContent = `${bar.value.toFixed(1)} s`;
      });
      if (elapsed < longest) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  };

  replay.hidden = false;
  replay.addEventListener("click", play);
  whenSeen(race, play);
}

// The other charts count up to their numbers once, when they are reached.
function initializeCounts() {
  if (reducedMotion.matches) return;
  const settle = (share) => 1 - (1 - share) ** 3;
  findAll(".chart:not(#race)").forEach((chart) => {
    const rows = findAll("dd", chart).map((row) => {
      const bar = find("progress", row);
      const number = find("b", row);
      return { bar, number, value: bar.value, written: number.textContent };
    });
    const show = (share) => {
      rows.forEach(({ bar, number, value, written }) => {
        bar.value = value * share;
        // The last frame restores the number exactly as the page wrote it.
        number.textContent = share < 1 ? Math.round(value * share).toLocaleString("en-US") : written;
      });
    };
    whenSeen(chart, () => {
      const start = performance.now();
      const step = (now) => {
        const share = Math.min(1, Math.max(0, now - start) / COUNT_MS);
        show(share < 1 ? settle(share) : 1);
        if (share < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  });
}

initializeRepositoryLinks();
initializeDownloads();
initializeCopyButtons();
initializeRace();
initializeCounts();
