// Features that may ship in this version. Change `live` to true once one is in the release;
// everything else stays off the page. Say only what was checked in the release build.
// `face` is a coat from styles.css. `ask` is what a person would say, `answer` what they get.
export const features = [
  {
    // PLACEHOLDER draft-model-speedup: add the measured speedup, the models, and its limits.
    live: false,
    id: "drafting",
    face: "coat-green",
    ask: "Can you answer quicker?",
    answer:
      "Pair a supported model with a small draft model. The small one guesses ahead, and the big one checks every guess before you see it.",
  },
  {
    // PLACEHOLDER voice-models: name the speech models and confirm that audio stays on the Mac.
    live: false,
    id: "voice",
    face: "coat-teal",
    ask: "Can I just talk?",
    answer: "Speak instead of typing, and have the answer read back to you.",
  },
  {
    // PLACEHOLDER document-limits: add the file types and the largest size that were tested.
    live: false,
    id: "documents",
    face: "coat-blue",
    ask: "Read this PDF for me.",
    answer: "Drop in a PDF or an Office file and ask about what’s inside.",
  },
  {
    // PLACEHOLDER mac-control-approvals: confirm which actions always ask first.
    live: false,
    id: "mac-apps",
    face: "coat-purple",
    ask: "Do it in the app for me.",
    answer:
      "Let a bot work in the Mac apps you choose. It needs macOS accessibility permission, which you can take back at any time.",
  },
  {
    // PLACEHOLDER sandbox-scope: say what the sandbox blocks. Then update the note in #code.
    live: false,
    id: "sandbox",
    face: "coat-grey",
    ask: "Try it somewhere safe first.",
    answer: "Run coding commands in a sandbox, so they can only change the folder you picked.",
  },
  {
    // PLACEHOLDER image-models: name the image models, their licenses, and the memory they need.
    live: false,
    id: "images",
    face: "coat-pink",
    ask: "Draw me a picture of it.",
    answer: "Describe an image and a local model makes it.",
  },
  {
    // PLACEHOLDER memory-storage: say where memories are kept and how to read and delete them.
    live: false,
    id: "memory",
    face: "coat-yellow",
    ask: "Remember that for next time.",
    answer: "Bots keep what matters from earlier conversations and bring it back when it helps.",
  },
];
