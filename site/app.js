const DEFAULT_REPOSITORY = "Machboost/Machboost";
const RELEASE_TIMEOUT_MS = 4000;
const COPIED_MS = 1800;
// Where in the scroll the app starts to open, and how much of it that takes.
const OPEN_FROM = 0.1;
const OPEN_SPAN = 0.7;
const SCENE_WIDTH = "(min-width: 900px)";

const root = document.documentElement;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const find = (selector, within = document) => within.querySelector(selector);
const findAll = (selector, within = document) => [...within.querySelectorAll(selector)];
const clamp = (value) => Math.max(0, Math.min(1, value));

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
        button.textContent = "Copied";
        announce.textContent = "Copied to the clipboard.";
      } catch {
        button.textContent = "Select it";
        announce.textContent = "Could not copy. Select the text to copy it yourself.";
      }
      setTimeout(() => (button.textContent = "Copy"), COPIED_MS);
    });
  });
}

// The first screen. Scrolling moves the camera towards the Mac, and the app opens out of it.
function initializeScene() {
  const hero = find("#hero");
  const copy = find(".hero-copy", hero);
  const wide = matchMedia(SCENE_WIDTH);
  let frame;

  const update = () => {
    frame = undefined;
    if (!hero.classList.contains("is-scene")) return;
    const box = hero.getBoundingClientRect();
    const progress = clamp(-box.top / (box.height - innerHeight));
    const opening = clamp((progress - OPEN_FROM) / OPEN_SPAN);
    const eased = opening < 0.5 ? 4 * opening ** 3 : 1 - (-2 * opening + 2) ** 3 / 2;
    hero.style.setProperty("--p", progress.toFixed(4));
    hero.style.setProperty("--e", eased.toFixed(4));
    // Faded out, so it must not take clicks or the Tab key either.
    copy.inert = progress > 0.2;
  };
  const choose = () => {
    hero.classList.toggle("is-scene", wide.matches && !reducedMotion.matches);
    copy.inert = false;
    update();
  };

  addEventListener("scroll", () => (frame ??= requestAnimationFrame(update)), { passive: true });
  addEventListener("resize", () => (frame ??= requestAnimationFrame(update)));
  wide.addEventListener("change", choose);
  reducedMotion.addEventListener("change", choose);
  choose();
}

// Both waits, replayed at their real length.
function initializeRace() {
  const race = find("#race");
  const replay = find(".replay", race);
  const lanes = findAll(".lane", race).map((lane) => ({
    seconds: Number(lane.dataset.seconds),
    run: find(".run", lane),
    time: find("b", lane),
  }));
  const longest = Math.max(...lanes.map(({ seconds }) => seconds));
  let frame;

  const show = (elapsed) => {
    lanes.forEach(({ seconds, run, time }) => {
      const shown = Math.min(elapsed, seconds);
      run.style.width = `${(shown / longest) * 100}%`;
      time.textContent = `${shown.toFixed(1)} s`;
    });
  };
  const play = () => {
    cancelAnimationFrame(frame);
    const start = performance.now();
    const step = (now) => {
      const elapsed = (now - start) / 1000;
      show(elapsed);
      if (elapsed < longest) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  };

  if (reducedMotion.matches) return;
  replay.hidden = false;
  replay.addEventListener("click", play);
  const seen = new IntersectionObserver(
    ([entry]) => {
      if (!entry.isIntersecting) return;
      seen.disconnect();
      play();
    },
    { threshold: 0.6 },
  );
  seen.observe(race);
}

initializeRepositoryLinks();
initializeDownloads();
initializeCopyButtons();
initializeScene();
initializeRace();
