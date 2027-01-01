const DEFAULT_REPOSITORY = "Machboost/Machboost";
const RELEASE_TIMEOUT_MS = 4000;
const COPIED_MS = 1800;
const COUNT_MS = 1100;
const SEEN_SHARE = 0.6;
const FLOW_MS = 4200;
// How long tokens take to run through one step of a bar, at the highest result.
const FLOW_STEP_S = 0.2;
const KEY_MS = 26;
const PEOPLE = 16;
const ANSWER_TOKENS = 240;
// The measured speed of one person's chat, as in the last chart.
const TERMINAL_SPEED = 131;
const MACH_SPEED = 70;
const FRESH_MS = 400;
// More than the longest line-up of tokens that fits in one tile.
const TILE_TOKENS = 90;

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
      link.classList.add("is-busy");
      location.assign(await newestDiskImage().catch(() => link.href));
      link.classList.remove("is-busy");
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

function whenSeen(element, play, share = SEEN_SHARE) {
  const seen = new IntersectionObserver(
    ([entry]) => {
      if (!entry.isIntersecting) return;
      seen.disconnect();
      play();
    },
    { threshold: share },
  );
  seen.observe(element);
}

// Tokens run through each bar for a few seconds, faster where the result is higher.
function addFlow(rows) {
  const highest = Math.max(...rows.map(({ value }) => value));
  rows.forEach(({ bar, value }) => {
    const track = document.createElement("span");
    const flow = document.createElement("i");
    flow.className = "flow";
    flow.style.width = `${(100 * value) / bar.max}%`;
    flow.style.setProperty("--pace", `${(FLOW_STEP_S * highest) / value}s`);
    bar.replaceWith(track);
    track.append(bar, flow);
  });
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
    addFlow(rows);
    whenSeen(chart, () => {
      chart.classList.add("is-flowing");
      setTimeout(() => chart.classList.remove("is-flowing"), FLOW_MS);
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

// Writing

/** Pieces about as long as a model's tokens: short words whole, long ones in parts. */
const tokensOf = (text) => text.match(/\s*[^\s\w]|\s*\w{1,7}|\s+/g) ?? [];

/** One performance. It can be paused, and stops for good when another one starts. */
class Show {
  stopped = false;
  paused = false;

  /** Calls `draw` with the seconds that have passed, until it returns true. */
  run(draw) {
    return new Promise((resolve, reject) => {
      let last;
      let passed = 0;
      const step = (now) => {
        if (this.stopped) return reject(new DOMException("Stopped", "AbortError"));
        if (!this.paused && last !== undefined) passed += Math.min(now - last, 100) / 1000;
        last = now;
        if (!this.paused && draw(passed)) return resolve();
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }

  wait(ms) {
    return this.run((passed) => passed * 1000 >= ms);
  }

  async type(element, text) {
    element.textContent = "";
    element.classList.add("caret");
    await this.run((passed) => {
      const count = Math.floor((passed * 1000) / KEY_MS);
      element.textContent = text.slice(0, count);
      return count >= text.length;
    });
    element.classList.remove("caret");
  }

  /** Adds text token by token. Each new token is a little brighter for a moment. */
  async stream(element, text, speed) {
    const tokens = tokensOf(text);
    const settled = document.createTextNode("");
    element.replaceChildren(settled);
    let written = 0;
    const settle = (now) => {
      while (element.childNodes.length > 1 && now - element.childNodes[1].born > FRESH_MS) {
        settled.data += element.childNodes[1].textContent;
        element.childNodes[1].remove();
      }
    };
    await this.run((passed) => {
      const now = performance.now();
      const due = Math.min(tokens.length, Math.floor(passed * speed));
      while (written < due) {
        const token = document.createElement("span");
        token.className = "token";
        token.textContent = tokens[written];
        token.born = now;
        element.append(token);
        written += 1;
      }
      settle(now);
      return written >= tokens.length;
    });
    setTimeout(() => {
      if (!this.stopped) element.textContent = text;
    }, FRESH_MS);
  }
}

const stoppedQuietly = (error) => {
  if (error.name !== "AbortError") throw error;
};

// The terminal

async function playTerminal() {
  const terminal = find("#terminal");
  const parts = findAll("[data-type], [data-stream]", terminal).map((element) => ({
    element,
    turn: element.closest(".turn"),
    text: element.textContent,
    typed: "type" in element.dataset,
  }));
  const screen = find("pre", terminal);
  screen.style.minHeight = `${screen.offsetHeight}px`;
  parts.forEach(({ element, turn }) => {
    turn?.classList.add("is-next");
    element.textContent = "";
  });
  terminal.classList.add("is-live");
  const show = new Show();
  await show.wait(500);
  for (const { element, turn, text, typed } of parts) {
    turn?.classList.remove("is-next");
    if (typed) await show.type(element, text);
    else await show.stream(element, text, TERMINAL_SPEED);
    await show.wait(typed ? 260 : 700);
  }
}

// Mach

const SCENES = {
  fix: {
    says: "The import test fails. Find out why and fix it.",
    acts: [
      { does: "Read tests/test_import.py" },
      { does: "Read sync.py" },
      {
        asks: "Mach wants to edit sync.py",
        shows: ["-    save(row)", "+    save(row, write_id)"],
        does: "Edited sync.py, after you approved it",
      },
    ],
    answers: "A retry saved the same row twice. Each write now carries an ID, so `sync.py` skips the ones it has seen. **Shall I run the tests?**",
  },
  search: {
    says: "How long does cooked rice keep in the fridge?",
    acts: [
      { does: "Searched the web for “cooked rice fridge how long”" },
      { does: "Read a page about storing leftovers" },
    ],
    answers: "**Three to four days**, if it went into the fridge within two hours. Keep it in a closed box, and heat it once until it steams all the way through.",
  },
  bot: {
    says: "Every weekday morning, tell me which issues need an answer.",
    acts: [
      { does: "Made the bot Issue triage", bot: true },
      {
        asks: "Mach wants to give Issue triage a tool",
        shows: ["+ list_issues, from your issue tracker"],
        does: "Gave it the tool, after you approved it",
      },
    ],
    answers: "Done. **Issue triage** reads the open issues on weekdays at 08:30 and writes you a short list. Tell me if it should also draft the answers.",
  },
};

function element(tag, className = "", text = "") {
  const made = document.createElement(tag);
  if (className) made.className = className;
  made.textContent = text;
  return made;
}

/** Writes an answer whose bold and code parts are marked as in Markdown. */
async function writeAnswer(show, talk, text) {
  const answer = talk.appendChild(element("p", "answer"));
  for (const part of text.split(/(\*\*.+?\*\*|`.+?`)/).filter(Boolean)) {
    const tag = part.startsWith("**") ? "strong" : part.startsWith("`") ? "code" : "span";
    const words = tag === "span" ? part : part.replace(/^[*`]+|[*`]+$/g, "");
    await show.stream(answer.appendChild(element(tag)), words, MACH_SPEED);
  }
}

async function askFirst(show, talk, { asks, shows }) {
  const wish = element("div", "wish");
  const change = element("pre");
  shows.forEach((line) => change.append(element(line.startsWith("-") ? "del" : "ins", "", line)));
  const answers = element("div");
  const approve = element("i", "", "Approve");
  answers.append(element("i", "", "Deny"), approve);
  wish.append(element("b", "", asks), change, answers);
  talk.append(wish);
  await show.wait(1500);
  approve.classList.add("is-pressed");
  await show.wait(320);
  wish.remove();
}

async function playScene(show, stage, { says, acts, answers }) {
  const talk = find("[data-talk]", stage);
  const input = find("[data-input]", stage);
  const send = find("[data-send]", stage);
  const newBot = find("[data-new-bot]", stage);
  const status = (text) => findAll("[data-status]", stage).forEach((place) => (place.textContent = text));

  talk.replaceChildren();
  input.className = "";
  input.textContent = "Message Mach";
  newBot.hidden = true;
  status("Ready");
  stage.classList.remove("is-working");
  stage.classList.add("is-live");
  send.className = "";
  if (input.getBoundingClientRect().bottom < innerHeight) {
    send.className = "is-ready";
    input.className = "is-typing";
    await show.type(input, says);
    await show.wait(220);
    send.classList.add("is-pressed");
    await show.wait(140);
    send.className = "";
    input.className = "";
    input.textContent = "Message Mach";
    talk.append(element("p", "said", says));
  } else {
    // The message box is still below the screen, so the words are typed where they end up.
    await show.type(talk.appendChild(element("p", "said")), says);
  }
  stage.classList.add("is-working");
  status("Working");
  await show.wait(420);

  const steps = talk.appendChild(element("ul", "did"));
  for (const act of acts) {
    if (act.asks) {
      status("Needs your approval");
      await askFirst(show, talk, act);
      status("Working");
    }
    const step = steps.appendChild(element("li", "is-now", act.does));
    await show.wait(act.asks ? 420 : 880);
    step.className = "";
    if (act.bot) newBot.hidden = false;
  }
  await show.wait(160);
  await writeAnswer(show, talk, answers);
  stage.classList.remove("is-working");
  status("Ready");
}

function initializeMach() {
  const stage = find("#mach");
  const scenes = findAll("[data-scene]");
  const pause = find("[data-pause]");
  let show = new Show();

  const setPaused = (paused) => {
    show.paused = paused;
    pause.classList.toggle("is-paused", paused);
    pause.setAttribute("aria-label", paused ? "Play the demo" : "Pause the demo");
  };

  const open = async (name) => {
    show.stopped = true;
    show = new Show();
    const mine = show;
    setPaused(false);
    pause.classList.remove("is-idle");
    scenes.forEach((scene) => scene.setAttribute("aria-pressed", String(scene.dataset.scene === name)));
    stage.setAttribute("aria-label", `The MachBoost app with sample data. Someone writes: ${SCENES[name].says} Mach answers: ${SCENES[name].answers.replace(/[*`]/g, "")}`);
    await playScene(mine, stage, SCENES[name]).catch(stoppedQuietly);
    // Nothing moves any more, so there is nothing to pause.
    if (show === mine) pause.classList.add("is-idle");
  };

  scenes[0].parentElement.hidden = false;
  scenes.forEach((scene) => scene.addEventListener("click", () => open(scene.dataset.scene)));
  pause.addEventListener("click", () => setPaused(!show.paused));
  find("[data-talk]", stage).replaceChildren();
  whenSeen(stage, () => open(scenes[0].dataset.scene), 0.35);
}

// Coding agents

const AGENTS = {
  claude: { name: "Claude Code", steps: ["Read stock.txt", "Wrote answer.txt"] },
  opencode: { name: "OpenCode", steps: ["Found stock.txt", "Read stock.txt", "Wrote answer.txt"] },
  copilot: { name: "Copilot CLI", steps: ["Read stock.txt", "Wrote answer.txt", "Checked answer.txt"] },
};

async function playAgent(show, lines, { name, steps }, command) {
  const { starting, job, result } = lines;
  const texts = { starting: `Starting ${name} with Gemma 4 26B.`, job: job.dataset.text, result: result.dataset.text };
  [starting, job, lines.steps, result].forEach((line) => (line.textContent = ""));
  await show.type(lines.command, command);
  await show.wait(200);
  starting.textContent = texts.starting;
  await show.wait(450);
  await show.stream(job, texts.job, TERMINAL_SPEED / 2);
  for (const [index, step] of steps.entries()) {
    await show.wait(420);
    lines.steps.textContent += `${index ? "\n" : ""}  ${step}`;
  }
  await show.wait(420);
  await show.stream(result, texts.result, MACH_SPEED);
}

function initializeAgents() {
  const stage = find("#agents");
  const buttons = findAll("[data-agent]", stage);
  const screen = find("pre", stage);
  const lines = Object.fromEntries(
    ["command", "starting", "job", "steps", "result"].map((name) => [name, find(`[data-${name}]`, screen)]),
  );
  [lines.job, lines.result].forEach((line) => (line.dataset.text = line.textContent));
  // Room for the longest job, so that the page below stays where it is.
  screen.style.minHeight = `calc(${screen.offsetHeight}px + 1lh)`;
  let show = new Show();

  const open = async (id) => {
    show.stopped = true;
    show = new Show();
    const agent = AGENTS[id];
    const command = `machboost launch ${id}`;
    buttons.forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.agent === id)));
    screen.setAttribute("aria-label", `${agent.name} doing a small job, started with ${command}`);
    if (!reducedMotion.matches) return playAgent(show, lines, agent, command).catch(stoppedQuietly);
    lines.command.textContent = command;
    lines.starting.textContent = `Starting ${agent.name} with Gemma 4 26B.`;
    lines.steps.textContent = agent.steps.map((step) => `  ${step}`).join("\n");
  };

  buttons[0].parentElement.hidden = false;
  buttons.forEach((button) => button.addEventListener("click", () => open(button.dataset.agent)));
  if (!reducedMotion.matches) whenSeen(screen, () => open("claude"));
}

// Sixteen people at once

const REPLIES = [
  "Boil the pasta two minutes short, then finish it in the pan with the sauce and a cup of its water. The starch makes it cling. Take it off the heat before the cheese goes in, or it turns to lumps. ",
  "def merge(a, b):\n    out = []\n    while a and b:\n        out.append(a.pop(0) if a[0] <= b[0] else b.pop(0))\n    return out + a + b\n\nBoth lists must be sorted already. ",
  "The left pane shows the folder, the right one the change. Read the tests first, because they say what the author expected. Then look for the case that nobody wrote a test for. ",
  "Plant the tomatoes deep, up to the first leaves, and water the soil rather than the plant. Give them a stake now. In three weeks the roots will be in its way. ",
  "Dear team, the release moves to Thursday. The import is done and tested. What is left is the guide, and I would rather ship it finished than early. ",
  "SELECT name, count(*) AS visits\nFROM people JOIN visits USING (person_id)\nGROUP BY name\nORDER BY visits DESC\nLIMIT 10;\n\nAdd an index on person_id if it is slow. ",
  "A heat pump moves heat instead of making it. Even cold air holds some, and the pump squeezes it until it is warm enough for the radiators. That is why it needs so little power. ",
  "Take the early train, leave the bags at the station, and walk along the river first. The museum is quiet after three. For dinner, book the small place by the bridge. ",
];

function initializeCrowd() {
  const crowd = find("#crowd");
  const wall = find(".wall", crowd);
  const engines = find(".engines", crowd);
  const [tokensShown, clock, result] = ["tokens", "clock", "result"].map((name) => find(`[data-${name}]`, crowd));
  const total = PEOPLE * ANSWER_TOKENS;
  const tiles = Array.from({ length: PEOPLE }, (_, person) => {
    const tile = element("div", "tile");
    const words = tile.appendChild(element("p"));
    const text = REPLIES.map((_, turn) => REPLIES[(person * 3 + turn) % REPLIES.length]).join("");
    wall.append(tile);
    return { tile, words, tokens: tokensOf(text), start: person * 23 };
  });
  // The numbers come from the chart above, so they are written down in one place only.
  const speeds = findAll(".chart:nth-of-type(2) dl > div", find("#speed")).map((row) => ({
    name: find("dt", row).textContent,
    speed: find("progress", row).value,
  }));
  let show = new Show();

  const draw = (share, seconds) => {
    const each = Math.round(share * ANSWER_TOKENS);
    // Only what fits in a tile has to be in the page.
    const shown = Math.min(each, TILE_TOKENS);
    tiles.forEach(({ tile, words, tokens, start }) => {
      const first = start + each - shown;
      words.textContent = Array.from({ length: shown }, (_, place) => tokens[(first + place) % tokens.length]).join("");
      tile.style.setProperty("--done", share);
      tile.classList.toggle("is-done", share >= 1);
    });
    tokensShown.textContent = Math.round(share * total).toLocaleString("en-US");
    clock.textContent = `${seconds.toFixed(1)} s`;
  };

  const play = async ({ name, speed, button, time }) => {
    show.stopped = true;
    show = new Show();
    findAll("button", engines).forEach((other) => other.setAttribute("aria-pressed", String(other === button)));
    const needed = total / speed;
    const finish = () => {
      draw(1, needed);
      time.textContent = `${needed.toFixed(1)} s`;
      result.textContent = `${name} finished all sixteen answers after ${needed.toFixed(1)} seconds.`;
    };
    if (reducedMotion.matches) return finish();
    await show
      .run((passed) => {
        draw(Math.min(1, passed / needed), Math.min(passed, needed));
        return passed >= needed;
      })
      .then(finish)
      .catch(stoppedQuietly);
  };

  const choices = speeds.map(({ name, speed }) => {
    const button = element("button", "", name);
    const time = button.appendChild(element("span"));
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    engines.append(button);
    const choice = { name, speed, button, time };
    button.addEventListener("click", () => play(choice));
    return choice;
  });

  crowd.hidden = false;
  draw(0, 0);
  if (reducedMotion.matches) play(choices[0]);
  else whenSeen(crowd, () => play(choices[0]));
}

// Smaller pieces

// The address in the sample changes from a cloud to this Mac, as it would in your code.
function initializeSwap() {
  if (reducedMotion.matches) return;
  const address = find(".swap");
  const here = address.textContent;
  whenSeen(address, async () => {
    const show = new Show();
    const cloud = address.dataset.from;
    address.textContent = cloud;
    address.classList.add("caret");
    await show.wait(900);
    await show.run((passed) => {
      const left = cloud.length - Math.floor((passed * 1000) / (KEY_MS / 2));
      address.textContent = cloud.slice(0, Math.max(0, left));
      return left <= 0;
    });
    await show.type(address, here);
    address.classList.add("is-new");
  }, 1);
}

function initializeApproval() {
  const card = find("#approval");
  const [deny, approve, again] = ["deny", "approve", "again"].map((name) => find(`[data-${name}]`, card));
  const said = find("[data-answer]", card);
  const settle = (state, text) => {
    card.classList.remove("is-approved", "is-denied");
    if (state) card.classList.add(state);
    said.textContent = text;
    [deny, approve].forEach((button) => (button.hidden = Boolean(state)));
    again.hidden = !state;
    (state ? again : approve).focus({ preventScroll: true });
  };
  [deny, approve].forEach((button) => (button.disabled = false));
  approve.addEventListener("click", () => settle("is-approved", "Approved. In the app, it is posted now."));
  deny.addEventListener("click", () => settle("is-denied", "Denied. Nothing was sent."));
  again.addEventListener("click", () => settle("", ""));
}

initializeRepositoryLinks();
initializeDownloads();
initializeCopyButtons();
initializeRace();
initializeCounts();
initializeCrowd();
initializeSwap();
initializeApproval();
initializeAgents();
if (!reducedMotion.matches) {
  playTerminal();
  initializeMach();
}
