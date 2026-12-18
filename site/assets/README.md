# Site assets

- `machboost-mark.svg` and `machboost-icon.png`: MachBoost identity assets.
- `machboost-coding.webp`: unretouched application-window capture from the
  `testCodingAgentShowsMultiRoundActivityAndReviewableChanges` UI test on
  September 6, 2026, using sample data. Converted to WebP for the website.
  This is a UI preview, not a model-quality or performance measurement.
- `machboost-network.webp`: generated hardware illustration, created with the
  built-in image-generation tool. It illustrates separate networked computers,
  not combined GPU memory or a hardware product sold by MachBoost.
- `machboost-terrace.webp`: generated editorial hero, created with the built-in
  image-generation tool on October 30, 2026. The brief requested a luminous
  Renaissance-inspired blue-green lake landscape, white marble terrace, and
  three inspectable silver computers joined by a green cable at the bottom,
  leaving open sky for HTML typography. No people, text, logos, or performance
  figures. It illustrates separate networked machines, not pooled memory or
  MachBoost hardware. The source PNG was converted to WebP at quality 85.
- `machboost-terrace-v2.webp`: revised painted hero. The edit preserves the
  hardware and landscape, gives laptop screens AI chat silhouettes, and uses
  a luminous pale mint terrace edge that blends into the page. The original
  version is retained above. Converted to WebP at quality 85. The prompt-flow
  animation below the artwork is illustrative playback, not an inference or
  performance measurement.
- `machboost-classical-*.webp`: generated illustrations for the December 2026
  landing page (hero, scholars, forge, messenger, council, observatory, and
  rotunda), created with Google's `gemini-nano-banana-3` image model by
  `scripts/generate_site_imagery.py`, which holds every prompt. The brief:
  Renaissance fresco fused with white marble sculpture on deep ultramarine,
  with plain silver computers. A second edit pass (`--clean`) blanked device
  emblems on the hero, scholars, council, and rotunda images. No text, logos,
  real people, or performance figures. They illustrate the product's themes,
  not hardware sold by MachBoost or pooled memory. Converted to WebP at
  quality 78.
- `geist-latin.woff2`: Geist Latin variable font from
  `@fontsource-variable/geist` 5.2.6. License: `geist-LICENSE`.
- `lucide.min.js`: Lucide 0.468.0 UMD bundle. License: `lucide-LICENSE`.

The generated illustration used this brief: a wide, photoreal editorial studio
image on pale cool mint, with a silver desktop computer and two closed laptops
in the lower half, joined by a green braided cable. Keep the upper half empty
for website copy. Use crisp brushed-aluminum detail and soft daylight shadows;
include no text, people, floating objects, or performance figures.

Fonts and icons are served from this site, without third-party CDN requests.
