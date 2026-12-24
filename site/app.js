const DEFAULT_REPOSITORY = "Machboost/Machboost";
const RELEASE_TIMEOUT_MS = 4000;
const COPIED_MS = 1800;
const SCENE_WIDTH = "(min-width: 900px)";
// The parts of the opening scene, as shares of its scroll: when each starts and how long it takes.
const SCENE = {
  intro: { from: 0, span: 0.06 },
  open: { from: 0.05, span: 0.17 },
  push: { from: 0.25, span: 0.25 },
  chat: { from: 0.66, span: 0.14 },
};
// The photograph's shape, and where the laptop's screen is in it, as shares of its size.
const PHOTO_RATIO = 16 / 9;
const SCREEN = { x: 0.2844, y: 0.2124, w: 0.4314, h: 0.5088 };
const MAX_SCREEN_WIDTH = 1180;
// Room kept above and below the full-size screen, and how far it sits below the middle.
const SCREEN_MARGIN = 170;
const SCREEN_DROP = 14;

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

// The first screen. Scrolling opens the Mac, moves the camera into its screen, and then changes
// what the screen shows.
function initializeScene() {
  const hero = find("#hero");
  const copy = find(".hero-copy", hero);
  const stage = find(".stage", hero);
  const wide = matchMedia(SCENE_WIDTH);
  let frame;

  const eased = (value) => (value < 0.5 ? 4 * value ** 3 : 1 - (-2 * value + 2) ** 3 / 2);
  const update = () => {
    frame = undefined;
    if (!hero.classList.contains("is-scene")) return;
    const box = hero.getBoundingClientRect();
    const progress = clamp(-box.top / (box.height - innerHeight));
    const part = ({ from, span }) => eased(clamp((progress - from) / span));
    const push = part(SCENE.push);

    // The photograph covers the view. From that follows where its screen is.
    const width = Math.max(innerWidth, innerHeight * PHOTO_RATIO);
    const height = width / PHOTO_RATIO;
    const left = (innerWidth - width) / 2;
    const top = (innerHeight - height) / 2;
    const screen = { x: SCREEN.x * width, y: SCREEN.y * height, w: SCREEN.w * width, h: SCREEN.h * height };
    // Where the screen ends up: as large as the view allows, with room for the header and the note.
    const finalWidth = Math.min(MAX_SCREEN_WIDTH, innerWidth * 0.92, (innerHeight - SCREEN_MARGIN) * (screen.w / screen.h));
    const finalLeft = (innerWidth - finalWidth) / 2;
    const finalTop = (innerHeight - finalWidth * (screen.h / screen.w)) / 2 + SCREEN_DROP;
    const scale = 1 + (finalWidth / screen.w - 1) * push;
    const x = left + screen.x + (finalLeft - left - screen.x) * push;
    const y = top + screen.y + (finalTop - top - screen.y) * push;

    Object.assign(stage.style, {
      left: `${left}px`,
      top: `${top}px`,
      width: `${width}px`,
      height: `${height}px`,
      transform: `translate(${x - left - screen.x * scale}px, ${y - top - screen.y * scale}px) scale(${scale})`,
    });
    hero.style.setProperty("--intro", part(SCENE.intro).toFixed(4));
    hero.style.setProperty("--open", part(SCENE.open).toFixed(4));
    hero.style.setProperty("--push", push.toFixed(4));
    hero.style.setProperty("--chat", part(SCENE.chat).toFixed(4));
    // Faded out, so it must not take clicks or the Tab key either.
    copy.inert = progress > SCENE.intro.from + SCENE.intro.span;
  };
  const choose = () => {
    const isScene = wide.matches && !reducedMotion.matches;
    hero.classList.toggle("is-scene", isScene);
    copy.inert = false;
    if (!isScene) stage.removeAttribute("style");
    // These wait until the scene needs them, so a phone never fetches them.
    if (isScene) findAll("[loading=lazy]", stage).forEach((image) => (image.loading = "eager"));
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
