// What else this version does. Set `live` to false for anything that is not in the release.
// Say only what was checked in the release build.
// `ask` is what a person would say, `answer` what they get.
export const features = [
  {
    live: true,
    id: "drafting",
    ask: "Can you answer quicker?",
    answer:
      "Add an optional 0.9 GB helper to Gemma 4 26B. It guesses the next words and the main model checks every one. In our tests on an M5 Pro, math and JSON came out about 40% faster and code up to 23%, while stories barely changed.",
  },
  {
    live: true,
    id: "voice",
    ask: "Can I just talk?",
    answer:
      "Hold the mic or press Shift-Command-D and speak. Your words turn into text on your Mac, no recording is kept, and replies can be read back to you. Your voice can start, pause, and stop a bot, but it can never approve anything.",
  },
  {
    live: true,
    id: "documents",
    ask: "Read this PDF for me.",
    answer:
      "Drop in a PDF, Word, Excel, PowerPoint, RTF, EPUB, or CSV file and ask about it. Scanned pages work too. A 300-page PDF was read in under a second on an M5 Pro.",
  },
  {
    live: true,
    id: "mac-apps",
    ask: "Do it in the app for me.",
    answer:
      "Let a bot work in the Mac apps you pick, with its own cursor so you can watch. Move your mouse and it pauses. Press Escape and it stops. It starts in “ask first” mode, needs macOS Accessibility permission, and can’t open password managers, Terminal, or System Settings.",
  },
  {
    live: true,
    id: "sandbox",
    ask: "Try it somewhere safe first.",
    answer:
      "Coding commands run in a macOS sandbox. They can change your project and temporary files, not the rest of your home folder, and can only download from package registries. When something is blocked, you see what it was and decide.",
  },
  {
    live: true,
    id: "browser",
    ask: "Look it up. I’ll watch.",
    answer:
      "A bot can use a browser beside your conversation, and asks before it does more than follow links. Take control whenever you like. Passwords and payments are always yours to type.",
  },
  {
    live: true,
    id: "pages",
    ask: "Put that in a chart.",
    answer:
      "Bots can build dashboards and small tools you can click. They work offline, save as a single HTML file, and can be shared with people on your network.",
  },
  {
    live: true,
    id: "images",
    ask: "Draw me a picture of it.",
    answer:
      "Describe a picture and Z-Image Turbo draws it on your Mac. It’s an optional 5.9 GB download, and a 1024-pixel picture takes about 43 seconds on an M5 Pro. It won’t make sexual images or ones that humiliate real people.",
  },
  {
    live: true,
    id: "memory",
    ask: "Remember that for next time.",
    answer:
      "Bots keep useful things you say, in your own words. Read, change, or delete any of it in the Memory tab, or switch it off. It’s all stored on your Mac, and it’s built to leave out passwords and card numbers.",
  },
];
