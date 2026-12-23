"use strict";
// Charts and tables for pages that bots make. It has no dependencies and loads nothing.
const MachBoost = (() => {
  const SLOTS = 8, SVG = "http://www.w3.org/2000/svg";
  const array = value => Array.isArray(value) ? value : value == null ? [] : [value];
  const number = value => {
    if (typeof value === "number") return Number.isFinite(value) ? value : null;
    const text = String(value ?? "").trim();
    if (!/^[-+]?[$€£¥]?\s*[\d,]*\.?\d+(e[-+]?\d+)?\s*%?$/i.test(text)) return null;
    return Number(text.replace(/[^\d.eE+-]/g, ""));
  };
  const format = (value, unit = "") => {
    if (value == null) return "–";
    const text = value.toLocaleString(undefined, { maximumFractionDigits: Math.abs(value) < 10 ? 2 : 1 });
    if (/^[$€£¥]$/.test(unit)) return (value < 0 ? "-" : "") + unit + text.replace("-", "");
    return unit ? text + (unit === "%" ? "" : " ") + unit : text;
  };
  const compact = value => Math.abs(value) >= 10000
    ? value.toLocaleString(undefined, { notation: "compact", maximumFractionDigits: 1 })
    : value.toLocaleString(undefined, { maximumFractionDigits: 2 });
  // Text is always set as text, so nothing in the data can become markup.
  const node = (name, attributes = {}, ...children) => {
    const element = document.createElement(name);
    for (const [key, value] of Object.entries(attributes)) {
      if (key.startsWith("on")) element.addEventListener(key.slice(2), value);
      else if (value != null) element.setAttribute(key, value);
    }
    element.append(...children.filter(child => child != null));
    return element;
  };
  const shape = (parent, name, attributes, text) => {
    const element = document.createElementNS(SVG, name);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    if (text != null) element.textContent = text;
    parent.append(element);
    return element;
  };
  const place = target => typeof target === "string"
    ? document.querySelector(target) ?? document.getElementById(target) ?? document.body : target ?? document.body;
  const color = slot => slot < SLOTS ? `var(--s${slot + 1})` : "var(--muted)";

  const ticks = (low, high) => {
    const span = high - low || 1, rough = span / 4, power = 10 ** Math.floor(Math.log10(rough));
    const step = [1, 2, 2.5, 5, 10].map(factor => factor * power).find(size => size >= rough) ?? rough;
    const found = [];
    for (let tick = Math.floor(low / step) * step; tick < high + step * .999; tick += step) found.push(+tick.toPrecision(12));
    return found;
  };

  const read = spec => {
    let labels = array(spec.labels ?? spec.x ?? spec.categories).map(String);
    let series = array(spec.series ?? spec.datasets ?? spec.data ?? spec.values);
    if (series.length && series.every(item => item === null || typeof item !== "object")) series = [{ values: series }];
    else if (series.length && series.every(item => item && !Array.isArray(item) && item.label != null && item.value != null)) {
      if (!labels.length) labels = series.map(item => String(item.label));
      series = [{ values: series.map(item => item.value) }];
    }
    series = series.map((item, index) => ({
      name: String((Array.isArray(item) ? null : item.name ?? item.label) ?? `Series ${index + 1}`),
      values: array(Array.isArray(item) ? item : item.values ?? item.data).map(value => number(value?.y ?? value?.value ?? value)),
      color: color(index), on: true,
    }));
    const count = Math.max(labels.length, ...series.map(item => item.values.length), 0);
    while (labels.length < count) labels.push(String(labels.length + 1));
    return { labels, series };
  };

  function chart(target, spec = {}) {
    if (spec === null || typeof spec !== "object") return;
    const { labels, series } = read(spec);
    const unit = String(spec.unit ?? "");
    let type = String(spec.type ?? "bar").toLowerCase();
    if (["donut", "doughnut"].includes(type)) type = "pie";
    if (["column", "hbar", "horizontal bar", "histogram"].includes(type)) type = "bar";
    if (!["bar", "line", "area", "pie"].includes(type)) type = "bar";
    // A pie shows parts of one whole, so it needs one series of positive values.
    if (type === "pie" && (series.length !== 1 || series[0].values.some(value => value < 0))) type = "bar";
    const plot = node("div", { class: "mb-plot" }), legend = node("div", { class: "mb-legend" });
    const title = String(spec.title ?? "");
    const grid = node("div", { class: "mb-scroll", hidden: "" });
    const toggle = node("button", { type: "button", "aria-pressed": "false", onclick: () => {
      const shown = grid.hidden;
      grid.hidden = !shown; plot.hidden = shown; legend.hidden = shown;
      toggle.setAttribute("aria-pressed", String(shown));
      toggle.textContent = shown ? "Chart" : "Table";
      if (!shown) draw();
    } }, "Table");
    grid.append(grid_table(["", ...series.map(item => item.name)],
      labels.map((label, row) => [label, ...series.map(item => format(item.values[row] ?? null, unit))])));
    place(target).append(node("section", { class: "mb-card" },
      node("div", { class: "mb-head" }, node("h2", {}, title), toggle), legend, plot, grid));
    let parts = [];
    if (type === "pie") {
      parts = labels.map((name, index) => ({ name, value: series[0].values[index] ?? 0 })).filter(part => part.value > 0);
      if (parts.length > 7) {
        const kept = [...parts].sort((a, b) => b.value - a.value).slice(0, 6);
        const rest = parts.filter(part => !kept.includes(part)).reduce((sum, part) => sum + part.value, 0);
        parts = [...parts.filter(part => kept.includes(part)), { name: "Other", value: rest, other: true }];
      }
      parts.forEach((part, index) => { part.color = part.other ? "var(--muted)" : color(index); part.on = true; });
    }
    const entries = type === "pie" ? parts : series;
    if (entries.length > 1) for (const entry of entries) {
      const button = node("button", { type: "button", "aria-pressed": "true", onclick: () => {
        if (entry.on && entries.filter(item => item.on).length === 1) return;
        entry.on = !entry.on;
        button.setAttribute("aria-pressed", String(entry.on));
        draw();
      } }, node("span", { class: "mb-key", style: `background:${entry.color}` }), entry.name);
      legend.append(button);
    }

    const tip = node("div", { class: "mb-tip", hidden: "" });
    const showTip = (x, y, heading, rows) => {
      tip.replaceChildren(...(heading ? [node("strong", {}, heading)] : []), ...rows.map(row =>
        node("div", {}, node("span", { class: "mb-key", style: `background:${row.color}` }), row.name, node("b", {}, row.text))));
      tip.hidden = false;
      const width = plot.clientWidth;
      tip.style.left = `${Math.max(0, Math.min(x + 14, width - tip.offsetWidth))}px`;
      if (x + 14 + tip.offsetWidth > width) tip.style.left = `${Math.max(0, x - 14 - tip.offsetWidth)}px`;
      tip.style.top = `${Math.max(0, y - tip.offsetHeight / 2)}px`;
    };
    const hideTip = () => { tip.hidden = true; };

    function drawPie(svg, width, height) {
      const shown = parts.filter(part => part.on), total = shown.reduce((sum, part) => sum + part.value, 0);
      const x = width / 2, y = height / 2, outer = Math.min(width, height) / 2 - 6, inner = outer * .62;
      let angle = -Math.PI / 2;
      const point = (radius, at) => `${x + radius * Math.cos(at)} ${y + radius * Math.sin(at)}`;
      for (const part of shown) {
        const sweep = Math.min(part.value / total, .99999) * 2 * Math.PI, end = angle + sweep, large = sweep > Math.PI ? 1 : 0;
        const slice = shape(svg, "path", {
          d: `M${point(outer, angle)}A${outer} ${outer} 0 ${large} 1 ${point(outer, end)}L${point(inner, end)}A${inner} ${inner} 0 ${large} 0 ${point(inner, angle)}Z`,
          fill: part.color, stroke: "var(--surface)", "stroke-width": 2, tabindex: 0,
          "aria-label": `${part.name}: ${format(part.value, unit)}`,
        });
        const show = () => {
          const middle = angle0 + sweep / 2;
          showTip(x + outer * .8 * Math.cos(middle), y + outer * .8 * Math.sin(middle), "",
            [{ color: part.color, name: part.name, text: `${format(part.value, unit)} · ${Math.round(part.value / total * 100)}%` }]);
        };
        const angle0 = angle;
        slice.addEventListener("pointerenter", show); slice.addEventListener("focus", show);
        slice.addEventListener("pointerleave", hideTip); slice.addEventListener("blur", hideTip);
        angle = end;
      }
      shape(svg, "text", { x, y: y + 2, "text-anchor": "middle", class: "mb-value", style: "font-size:18px" }, compact(total));
      shape(svg, "text", { x, y: y + 18, "text-anchor": "middle" }, "total");
    }

    function drawAxes(svg, width, height) {
      const shown = series.filter(item => item.on);
      const values = shown.flatMap(item => item.values).filter(value => value != null);
      let low = Math.min(...values), high = Math.max(...values);
      // Bars and areas are read by their length, so they start at zero.
      if (type !== "line" || low > 0 && low < high * .5) low = Math.min(0, low);
      if (type !== "line" || high < 0) high = Math.max(0, high);
      if (low === high) { low = Math.min(0, low); high = Math.max(1, high); }
      const marks = ticks(low, high);
      low = marks[0]; high = marks[marks.length - 1];
      const left = Math.max(...marks.map(mark => compact(mark).length)) * 6.6 + 12, right = 14, top = 14, bottom = 26;
      const inside = width - left - right, band = inside / labels.length;
      const across = index => left + band * (index + .5);
      const up = value => top + (height - top - bottom) * (1 - (value - low) / (high - low));
      for (const mark of marks) {
        shape(svg, "line", { x1: left, x2: width - right, y1: up(mark), y2: up(mark), stroke: "var(--line)", "stroke-width": 1 });
        shape(svg, "text", { x: left - 8, y: up(mark) + 4, "text-anchor": "end" }, compact(mark));
      }
      const longest = Math.max(...labels.map(label => Math.min(label.length, 14)));
      const every = Math.max(1, Math.ceil((longest * 6.2 + 10) / band));
      labels.forEach((label, index) => {
        if (index % every) return;
        const text = label.length > 14 ? `${label.slice(0, 13)}…` : label;
        shape(svg, "text", { x: across(index), y: height - 6, "text-anchor": "middle" }, text);
      });
      const cursor = shape(svg, "rect", { y: top, height: height - top - bottom, fill: "var(--text)", opacity: 0 });
      if (type === "bar") {
        const size = Math.max(1, Math.min(24, (band * .76 - 2 * (shown.length - 1)) / shown.length));
        const start = -(size * shown.length + 2 * (shown.length - 1)) / 2;
        shown.forEach((item, place) => item.values.forEach((value, index) => {
          if (value == null) return;
          const x = across(index) + start + place * (size + 2), base = up(0), end = up(value);
          const round = Math.min(4, size / 2, Math.abs(base - end)), turn = value >= 0 ? 1 : -1;
          shape(svg, "path", { fill: item.color,
            d: `M${x} ${base}V${end + round * turn}Q${x} ${end} ${x + round} ${end}H${x + size - round}Q${x + size} ${end} ${x + size} ${end + round * turn}V${base}Z` });
          if (shown.length === 1 && band > 44 && labels.length <= 12) {
            shape(svg, "text", { x: x + size / 2, y: value >= 0 ? end - 5 : end + 13, "text-anchor": "middle", class: "mb-value" }, compact(value));
          }
        }));
      } else {
        for (const item of shown) {
          let path = "", run = [];
          const close = () => {
            if (type === "area" && run.length > 1) shape(svg, "path", { fill: item.color, opacity: .1,
              d: `M${run[0][0]} ${up(Math.max(low, 0))}L${run.map(p => p.join(" ")).join("L")}L${run[run.length - 1][0]} ${up(Math.max(low, 0))}Z` });
            if (run.length === 1) shape(svg, "circle", { cx: run[0][0], cy: run[0][1], r: 4, fill: item.color });
            if (run.length > 1) path += `M${run.map(p => p.join(" ")).join("L")}`;
            run = [];
          };
          item.values.forEach((value, index) => { if (value == null) close(); else run.push([across(index), up(value)]); });
          close();
          shape(svg, "path", { d: path || "M0 0", fill: "none", stroke: item.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
        }
      }
      const dots = shape(svg, "g", {});
      const inspect = index => {
        index = Math.max(0, Math.min(labels.length - 1, index));
        cursor.setAttribute("x", type === "bar" ? left + band * index : across(index) - .5);
        cursor.setAttribute("width", type === "bar" ? band : 1);
        cursor.setAttribute("opacity", type === "bar" ? .05 : .3);
        dots.replaceChildren();
        if (type !== "bar") for (const item of shown) if (item.values[index] != null) shape(dots, "circle", {
          cx: across(index), cy: up(item.values[index]), r: 4.5, fill: item.color, stroke: "var(--surface)", "stroke-width": 2 });
        showTip(across(index), top + 50, labels[index], shown.map(item =>
          ({ color: item.color, name: item.name, text: format(item.values[index] ?? null, unit) })));
        svg.dataset.index = index;
      };
      const leave = () => { hideTip(); cursor.setAttribute("opacity", 0); dots.replaceChildren(); };
      svg.addEventListener("pointermove", event => inspect(Math.floor((event.clientX - svg.getBoundingClientRect().left - left) / band)));
      svg.addEventListener("pointerleave", leave);
      svg.setAttribute("tabindex", 0);
      svg.addEventListener("blur", leave);
      svg.addEventListener("keydown", event => {
        const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
        if (step) { event.preventDefault(); inspect(Number(svg.dataset.index ?? -step) + step); }
      });
    }

    function draw() {
      const width = Math.max(plot.clientWidth, 220), height = type === "pie" ? 220 : 240;
      plot.replaceChildren(tip); hideTip();
      const some = type === "pie" ? parts.length : labels.length && series.some(item => item.values.some(value => value != null));
      if (!some) { plot.append(node("div", { class: "mb-empty" }, "No data to show")); return; }
      const svg = document.createElementNS(SVG, "svg");
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`); svg.setAttribute("height", height);
      svg.setAttribute("role", "img"); svg.setAttribute("aria-label", title || "Chart");
      plot.prepend(svg);
      (type === "pie" ? drawPie : drawAxes)(svg, width, height);
    }
    draw();
    let last = plot.clientWidth;
    new ResizeObserver(() => { if (plot.clientWidth !== last && !plot.hidden) { last = plot.clientWidth; draw(); } }).observe(plot);
  }

  function grid_table(columns, rows, sortable = false) {
    const numeric = columns.map((_, index) => index > 0 && rows.length > 0 && rows.every(row => row[index] == null || row[index] === "" || row[index] === "–" || number(row[index]) != null));
    const body = node("tbody");
    let order = null, down = false;
    const fill = (filter = "") => {
      let shown = rows.filter(row => row.some(cell => String(cell ?? "").toLowerCase().includes(filter)));
      if (order != null) shown = [...shown].sort((a, b) => {
        const [x, y] = [number(a[order]), number(b[order])];
        const by = x != null && y != null ? x - y : String(a[order] ?? "").localeCompare(String(b[order] ?? ""), undefined, { numeric: true });
        return down ? -by : by;
      });
      body.replaceChildren(...shown.map(row => node("tr", {}, ...columns.map((_, index) =>
        node("td", { class: numeric[index] ? "mb-num" : null }, String(row[index] ?? ""))))));
    };
    const heads = columns.map((name, index) => {
      const head = node("th", { class: numeric[index] ? "mb-num" : null, scope: "col" });
      head.append(!sortable ? name : node("button", { type: "button", onclick: () => {
        down = order === index && !down; order = index;
        heads.forEach(item => item.removeAttribute("aria-sort"));
        head.setAttribute("aria-sort", down ? "descending" : "ascending");
        fill(table.dataset.filter);
      } }, name));
      return head;
    });
    const table = node("table", {}, node("thead", {}, node("tr", {}, ...heads)), body);
    table.refill = text => { table.dataset.filter = text; fill(text); };
    fill();
    return table;
  }

  function table(target, spec = {}) {
    if (spec === null || typeof spec !== "object") return;
    let columns = array(spec.columns ?? spec.headers).map(item => String(item?.name ?? item));
    let rows = array(spec.rows ?? spec.data);
    if (!columns.length && rows[0] && !Array.isArray(rows[0]) && typeof rows[0] === "object") columns = Object.keys(rows[0]);
    rows = rows.map(row => Array.isArray(row) ? row : row && typeof row === "object" ? columns.map(name => row[name]) : [row]);
    if (!columns.length) columns = array(rows[0]).map((_, index) => `Column ${index + 1}`);
    const built = grid_table(columns, rows, true);
    const search = rows.length > 7 ? node("input", { type: "search", placeholder: "Filter", "aria-label": "Filter rows",
      oninput: event => built.refill(event.target.value.trim().toLowerCase()) }) : null;
    place(target).append(node("section", { class: "mb-card" },
      node("div", { class: "mb-head" }, node("h2", {}, String(spec.title ?? "")), search), node("div", { class: "mb-scroll" }, built)));
  }

  function dashboard(spec) {
    const main = node("main", {}, node("h1", {}, String(spec.title ?? "")));
    document.body.append(main);
    if (spec.text) main.append(node("p", { class: "mb-intro" }, String(spec.text)));
    const stats = array(spec.stats).filter(item => item && typeof item === "object");
    if (stats.length) main.append(node("div", { class: "mb-stats" }, ...stats.map(item => node("div", { class: "mb-card mb-stat" },
      node("span", {}, String(item.label ?? "")),
      node("b", {}, typeof item.value === "number" ? format(item.value, String(item.unit ?? "")) : String(item.value ?? "–")),
      item.note ? node("i", {}, String(item.note)) : null))));
    const charts = array(spec.charts);
    if (charts.length) { const grid = node("div", { class: "mb-grid" }); main.append(grid); charts.forEach(item => chart(grid, item)); }
    for (const item of array(spec.tables)) table(main, item);
  }
  return { chart, table, dashboard };
})();
