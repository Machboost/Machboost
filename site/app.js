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
// The photograph's shape, and where the Mac's hinge is in it, as shares of its size. The lid is
// as wide as the base it stands on.
const PHOTO_RATIO = 16 / 9;
const HINGE = { x: 0.4994, y: 0.7552, width: 0.556 };
// The lid's own picture: its shape, and where the screen is in it, as shares of its size.
const LID_RATIO = 1500 / 1048;
const SCREEN_IN_LID = { x: 0.0236, y: 0.0343, w: 0.9533, h: 0.9052 };
// How the lid stands, in degrees from upright: flat on the base, and then open, leaning back.
const LID_CLOSED = -90;
const LID_OPEN = 24;
// How far the camera is, in lid heights. A nearer camera makes the lid's far edge narrower.
const CAMERA_DISTANCE = 4;
// Room the open lid keeps under the top of the view, for the header.
const LID_HEADROOM = 96;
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
  const lidSpace = find(".lid-space", stage);
  const screenBox = find(".screen", stage);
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
    const lid = { w: HINGE.width * width, h: (HINGE.width * width) / LID_RATIO };
    lid.x = HINGE.x * width - lid.w / 2;
    lid.y = HINGE.y * height - lid.h;
    // The screen as it is when the lid faces the camera, which is how the scene ends.
    const screen = {
      x: lid.x + SCREEN_IN_LID.x * lid.w,
      y: lid.y + SCREEN_IN_LID.y * lid.h,
      w: SCREEN_IN_LID.w * lid.w,
      h: SCREEN_IN_LID.h * lid.h,
    };
    // Where the screen ends up: as large as the view allows, with room for the header and the note.
    const finalWidth = Math.min(MAX_SCREEN_WIDTH, innerWidth * 0.92, (innerHeight - SCREEN_MARGIN) * (screen.w / screen.h));
    const finalLeft = (innerWidth - finalWidth) / 2;
    const finalTop = (innerHeight - finalWidth * (screen.h / screen.w)) / 2 + SCREEN_DROP;
    const scale = 1 + (finalWidth / screen.w - 1) * push;
    const open = part(SCENE.open);
    // In a wide, low view the open lid would reach past the top. The photograph has spare height
    // there, so it moves down by what is missing.
    const lean = (LID_OPEN * Math.PI) / 180;
    const standing = (lid.h * Math.cos(lean) * CAMERA_DISTANCE) / (CAMERA_DISTANCE + Math.sin(lean));
    const drop = Math.min(-top, Math.max(0, LID_HEADROOM - (top + HINGE.y * height - standing)));
    const x = left + screen.x + (finalLeft - left - screen.x) * push;
    const y = top + screen.y + (finalTop - top - screen.y) * push + drop * open * (1 - push);

    Object.assign(stage.style, {
      left: `${left}px`,
      top: `${top}px`,
      width: `${width}px`,
      height: `${height}px`,
      transform: `translate(${x - left - screen.x * scale}px, ${y - top - screen.y * scale}px) scale(${scale})`,
    });
    Object.assign(lidSpace.style, {
      left: `${lid.x}px`,
      top: `${lid.y}px`,
      width: `${lid.w}px`,
      height: `${lid.h}px`,
      perspective: `${CAMERA_DISTANCE * lid.h}px`,
    });
    // The lid swings up past upright, and turns to face the camera as the camera moves in.
    const tilt = (LID_CLOSED + (LID_OPEN - LID_CLOSED) * open) * (1 - push);
    hero.style.setProperty("--tilt", `${tilt.toFixed(3)}deg`);
    hero.style.setProperty("--intro", part(SCENE.intro).toFixed(4));
    hero.style.setProperty("--open", open.toFixed(4));
    hero.style.setProperty("--push", push.toFixed(4));
    hero.style.setProperty("--chat", part(SCENE.chat).toFixed(4));
    // Faded out, so it must not take clicks or the Tab key either.
    copy.inert = progress > SCENE.intro.from + SCENE.intro.span;
  };
  const choose = () => {
    const isScene = wide.matches && !reducedMotion.matches;
    hero.classList.toggle("is-scene", isScene);
    copy.inert = false;
    if (!isScene) [stage, lidSpace].forEach((element) => element.removeAttribute("style"));
    // These wait until the scene needs them, so a phone never fetches them.
    if (isScene) findAll("[loading=lazy]", stage).forEach((image) => (image.loading = "eager"));
    update();
  };

  addEventListener("scroll", () => (frame ??= requestAnimationFrame(update)), { passive: true });
  addEventListener("resize", () => (frame ??= requestAnimationFrame(update)));
  wide.addEventListener("change", choose);
  reducedMotion.addEventListener("change", choose);
  const share = (value) => `${value * 100}%`;
  Object.assign(screenBox.style, {
    left: share(SCREEN_IN_LID.x),
    top: share(SCREEN_IN_LID.y),
    width: share(SCREEN_IN_LID.w),
    height: share(SCREEN_IN_LID.h),
  });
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
