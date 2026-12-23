# Site assets

- `machboost-mark.svg` and `machboost-icon.png`: MachBoost identity assets.
- `machboost-card.png`: the picture shown in link previews, 1200 by 630 pixels. It is a
  screenshot of the page's own headline and face in dark colors.
- `archivo-latin.woff2`: Archivo variable font with weight and width axes, unmodified, from
  `@fontsource-variable/archivo` 5.3.1. SIL Open Font License 1.1: `archivo-LICENSE`.

The bots' faces are drawn in `styles.css` with the proportions, colors, and moods of
`apps/macos/MachBoost/BotFace.swift`. Pick the coat and eyes that the app gives to that name.
Everything in the page that looks like the app is markup with sample data, not a recording.

New features are listed in `features.js` and stay off the page until `live` is `true`.
