/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// compression_bench charts: test-time compute curves, drawn from the page's embedded JSON.
"use strict";

const D = JSON.parse(document.getElementById("chart-data").textContent);
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (ch) => `&#${ch.charCodeAt(0)};`);
const color = (i) => (i == null ? "var(--c-other)" : `var(--m${i + 1})`);
// A thinking level's series wears its model's color, dashed.
const swatch = (s) =>
  s.dash
    ? `<span class="dash" style="color:${color(s.color)}"></span>`
    : `<span class="dot" style="background:${color(s.color)}"></span>`;
// Four significant figures: scores run from about 1.5 (model weights) to the hundreds (logs).
const fx = (v) =>
  v == null
    ? "–"
    : v > 0
      ? v.toFixed(Math.max(0, 3 - Math.floor(Math.log10(v))))
      : "0";
const si = (v) => {
  if (v == null) return "–";
  for (const [d, u] of [
    [1e12, "T"],
    [1e9, "B"],
    [1e6, "M"],
    [1e3, "k"],
  ])
    if (Math.abs(v) >= d) return `${+(v / d).toPrecision(3)}${u}`;
  return String(+v.toPrecision(3));
};
const hrs = (h) =>
  h === 0 ? "0" : h < 1 ? `${Math.round(h * 60)}m` : `${+h.toFixed(2)}h`;

// ---------------------------------------------------------------- scales, axes, tooltip
const lin = (d0, d1, r0, r1) =>
  Object.assign((v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0), {
    inv: (p) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0),
  });
const logs = (d0, d1, r0, r1) => {
  const a = Math.log(d0),
    b = Math.log(d1);
  return Object.assign((v) => r0 + ((Math.log(v) - a) / (b - a)) * (r1 - r0), {
    inv: (p) => Math.exp(a + ((p - r0) / (r1 - r0)) * (b - a)),
  });
};
function ticks(lo, hi, n) {
  const raw = (hi - lo) / n,
    p = 10 ** Math.floor(Math.log10(raw)),
    m = raw / p;
  const step = (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p,
    out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step)
    out.push(+v.toPrecision(12));
  return out;
}
function logTicks(lo, hi, px) {
  const at = (ms) => {
    const out = [];
    for (
      let e = Math.floor(Math.log10(lo));
      e <= Math.ceil(Math.log10(hi));
      e++
    )
      for (const m of ms)
        if (m * 10 ** e >= lo && m * 10 ** e <= hi)
          out.push(+(m * 10 ** e).toPrecision(12));
    return out;
  };
  const dense = at([1, 2, 5]);
  return px / dense.length < 48 ? at([1]) : dense;
}
// Dashed baseline rules with pill labels, nudged apart when they would overlap: in a right margin as wide as the
// longest label, or inside the plot above the rule when the chart is narrow.
const marginR = (W, c) =>
  W >= 560 ? Math.max(...c.baselines.map(([n]) => n.length * 6.4 + 50)) : 16;
// Score axes hug the data and the baselines: lines and dots need no zero baseline, and close scores would otherwise
// sit flat at the top.
function yScale(values, c, H, m, n) {
  const all = [...c.baselines.map(([, v]) => v), ...values],
    lo = Math.min(...all),
    hi = Math.max(...all),
    pad = (hi - lo) * 0.12 || 0.05;
  const Y = lin(Math.max(0, lo - pad), hi + pad, H - m.b, m.t),
    yt = ticks(Math.max(0, lo - pad), hi + pad, n);
  const d = Math.max(0, -Math.floor(Math.log10(yt[1] - yt[0] || 1)));
  return [Y, yt, (v) => v.toFixed(d)];
}
function baselines(list, Y, x0, x1, inside) {
  const lines = list
    .map(([name, v]) => ({ y: Y(v), name: `${name} ${fx(v)}` }))
    .sort((a, b) => a.y - b.y);
  lines.forEach((l, i) => {
    l.ly = l.y - (inside ? 12 : 0);
    if (i && l.ly - lines[i - 1].ly < 20) l.ly = lines[i - 1].ly + 20;
  });
  // [rules, labels]: the labels go after the marks so they stay readable.
  return [
    lines
      .map(
        (l) =>
          `<line class="bl" x1="${x0}" x2="${x1}" y1="${l.y}" y2="${l.y}"/>`,
      )
      .join(""),
    lines
      .map((l) => {
        const w = l.name.length * 6.4 + 12,
          px = inside ? x0 + 6 : x1 + 6;
        return `<g class="bl-pill"><rect x="${px}" y="${l.ly - 9}" width="${w}" height="18" rx="9"/><text x="${px + 6}" y="${l.ly + 3.5}">${esc(l.name)}</text></g>`;
      })
      .join(""),
  ];
}
function axes(W, H, m, X, Y, xt, yt, xl, yl, xTitle, yTitle) {
  return (
    yt
      .map(
        (v) =>
          `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l - 8}" y="${Y(v) + 3.5}" text-anchor="end">${yl(v)}</text>`,
      )
      .join("") +
    `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>` +
    xt
      .map(
        (v) =>
          `<line class="axis" x1="${X(v)}" x2="${X(v)}" y1="${H - m.b}" y2="${H - m.b + 4}"/><text x="${X(v)}" y="${H - m.b + 17}" text-anchor="middle">${xl(v)}</text>`,
      )
      .join("") +
    (xTitle
      ? `<text class="title" x="${(m.l + W - m.r) / 2}" y="${H - 4}" text-anchor="middle">${xTitle}</text>`
      : "") +
    (yTitle
      ? `<text class="title" transform="translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">${yTitle}</text>`
      : "")
  );
}
function tip(el, html, px, py) {
  let t = $(".tooltip", el);
  if (!t)
    (el.insertAdjacentHTML(
      "beforeend",
      `<div class="tooltip" role="status"></div>`,
    ),
      (t = $(".tooltip", el)));
  t.innerHTML = html;
  t.classList.add("on");
  const w = t.offsetWidth,
    h = t.offsetHeight,
    W = el.clientWidth,
    H = el.clientHeight;
  t.style.left = `${px + 16 + w > W ? Math.max(0, px - 16 - w) : px + 16}px`;
  t.style.top = `${Math.max(0, Math.min(H - h, py - h / 2))}px`;
}
const untip = (el) => $(".tooltip", el)?.classList.remove("on");
const pointer = (e, svg) => {
  const b = svg.getBoundingClientRect();
  return [e.clientX - b.left, e.clientY - b.top];
};
const seg = (key, value, options, label) =>
  `<div class="seg" role="group" aria-label="${label}">${options.map(([v, t]) => `<button type="button" data-${key}="${v}" aria-pressed="${v === value}">${t}</button>`).join("")}</div>`;

// ---------------------------------------------------------------- charts
// c: {name, baselines: [[name, score], ...]}; series: [{model, color, curve: [[hours, million tokens, best so far], ...]}].
function drawTTC(
  el,
  c,
  series,
  { x = "time", scale = "lin", mini = false } = {},
) {
  const xi = x === "tokens" ? 1 : 0,
    log = scale === "log";
  const pts = series.map((s) =>
    s.curve.filter((p) => p[xi] != null && p[2] > 0 && (!log || p[xi] > 0)),
  );
  const all = pts.flat();
  if (!all.length)
    return void (el.innerHTML = `<p class="empty">No points to draw.</p>`);
  const W = el.clientWidth || 800,
    H = mini ? 200 : Math.round(Math.max(260, Math.min(420, W * 0.48)));
  const m = {
    l: mini ? 40 : 52,
    r: mini ? 12 : marginR(W, c),
    t: 12,
    b: mini ? 26 : 44,
  };
  const xs = all.map((p) => p[xi]);
  const x0 = log ? Math.min(...xs) / 1.2 : 0;
  const x1 = Math.max(x0 * 2 || 1e-9, Math.max(...xs) * (log ? 1.15 : 1));
  const X = (log ? logs : lin)(x0, x1, m.l, W - m.r),
    [Y, yt, yl] = yScale(
      all.map((p) => p[2]),
      c,
      H,
      m,
      mini ? 3 : 5,
    );
  const xt = log
    ? logTicks(x0, x1, W - m.l - m.r)
    : ticks(x0, x1, Math.max(3, Math.round((W - m.l - m.r) / 90)));
  const xl = (v) => (xi ? si(v * 1e6) : hrs(v));
  const path = (p) =>
    p
      .map((q, i) =>
        i
          ? `H${X(q[xi]).toFixed(1)}V${Y(q[2]).toFixed(1)}`
          : `M${X(q[xi]).toFixed(1)},${Y(q[2]).toFixed(1)}`,
      )
      .join("");
  const [rules, pills] = baselines(
    c.baselines,
    Y,
    m.l,
    W - m.r,
    mini || W < 560,
  );
  el.innerHTML = `<div class="plot"><svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Best score so far on ${esc(c.name)} against ${xi ? "tokens" : "acting time"}">
    ${axes(W, H, m, X, Y, xt, yt, xl, yl, mini ? "" : xi ? "Tokens" : "Acting time", mini ? "" : "Compression ratio (original / compressed)")}
    ${rules}
    ${series.map((s, i) => `<path class="series" data-model="${esc(s.model)}" d="${path(pts[i])}" style="stroke:${color(s.color)}${s.dash ? ";stroke-dasharray:6 4" : ""}"/>`).join("")}
    ${series
      .map((s, i) => {
        const q = pts[i].at(-1);
        return q
          ? `<circle class="ring end" data-model="${esc(s.model)}" cx="${X(q[xi])}" cy="${Y(q[2])}" r="4" style="fill:${color(s.color)}"/>`
          : "";
      })
      .join("")}
    ${pills}
    <g class="cross" style="display:none"><line y1="${m.t}" y2="${H - m.b}"/><g class="cdots"></g></g>
    <rect class="hit" x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}"/></svg></div>`;
  const plot = $(".plot", el),
    svg = $("svg", plot),
    cross = $(".cross", svg);
  $(".hit", svg).addEventListener("pointermove", (e) => {
    const [px, py] = pointer(e, svg),
      xv = X.inv(px);
    const vals = series
      .map((s, i) => [s, pts[i].findLast((q) => q[xi] <= xv)])
      .filter(([, q]) => q)
      .sort((a, b) => b[1][2] - a[1][2]);
    cross.style.display = "";
    ($("line", cross).setAttribute("x1", px),
      $("line", cross).setAttribute("x2", px));
    $(".cdots", cross).innerHTML = vals
      .map(
        ([s, q]) =>
          `<circle class="ring" cx="${px}" cy="${Y(q[2])}" r="4" style="fill:${color(s.color)}"/>`,
      )
      .join("");
    const rows = vals
      .map(
        ([s, q]) =>
          `<div class="tr">${swatch(s)}<span>${esc(s.name)}</span><b>${fx(q[2])}</b></div>`,
      )
      .join("");
    tip(
      plot,
      `<div class="th">at ${xi ? `${si(xv * 1e6)} tokens` : hrs(xv)}</div>${rows || `<div class="faint">no snapshot yet</div>`}`,
      px,
      py,
    );
  });
  $(".hit", svg).addEventListener(
    "pointerleave",
    () => ((cross.style.display = "none"), untip(plot)),
  );
}

// ---------------------------------------------------------------- interactive cards
// A TTC chart with axis controls and a legend that hides (click) or highlights (hover) a model. View state lives on
// the element so redraws on resize or corpus change keep it.
function ttcCard(el, c) {
  const S = (el.state ??= { x: "time", scale: "log", hidden: new Set() });
  const shown = c.series.filter((s) => !S.hidden.has(s.model));
  el.innerHTML = `<div class="controls">${seg(
    "x",
    S.x,
    [
      ["time", "Acting time"],
      ["tokens", "Tokens"],
    ],
    "X axis",
  )}${seg(
    "scale",
    S.scale,
    [
      ["lin", "Linear"],
      ["log", "Log"],
    ],
    "X scale",
  )}</div>
    <div class="legend" role="group" aria-label="Models">${c.series
      .map(
        (s) =>
          `<button type="button" class="lg${S.hidden.has(s.model) ? " off" : ""}" data-model="${esc(s.model)}" aria-pressed="${!S.hidden.has(s.model)}">${swatch(s)}${esc(s.name)}<b>${fx(s.score)}</b></button>`,
      )
      .join("")}</div><div class="ttc-plot"></div>`;
  drawTTC($(".ttc-plot", el), c, shown, { x: S.x, scale: S.scale });
  el.onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.x) S.x = b.dataset.x;
    if (b.dataset.scale) S.scale = b.dataset.scale;
    if (b.dataset.model)
      S.hidden.has(b.dataset.model)
        ? S.hidden.delete(b.dataset.model)
        : S.hidden.add(b.dataset.model);
    ttcCard(el, c);
  };
  $$(".lg", el).forEach((b) => {
    b.onpointerenter = () =>
      $$("[data-model]", $(".ttc-plot", el)).forEach((p) =>
        p.classList.toggle("dim", p.dataset.model !== b.dataset.model),
      );
    b.onpointerleave = () =>
      $$(".dim", el).forEach((p) => p.classList.remove("dim"));
  });
}

function panels(el, model) {
  el.innerHTML = model.panels
    .map(
      (p) =>
        `<figure class="panel"><figcaption><a class="mono" href="../corpora/${encodeURIComponent(p.corpus)}.html">${esc(p.corpus)}</a><b>${fx(p.score)}×</b></figcaption><div class="mini"></div></figure>`,
    )
    .join("");
  $$(".mini", el).forEach((m, i) => {
    const p = model.panels[i];
    drawTTC(m, { name: p.corpus, baselines: p.baselines }, [p], {
      scale: "log",
      mini: true,
    });
  });
}

// On a corpus page the toggle above the table picks the curves as well as the rows: the short list, or every run. On
// the short list each model has one curve, so a thinking level needs no dashes to tell it from its model. The overall
// chart has only the short list.
const view = (c) =>
  $("#view-all")?.checked
    ? c
    : {
        ...c,
        series: c.series
          .filter((s) => s.latest)
          .map((s) => ({ ...s, dash: false })),
      };
const draw = {
  index: () => ttcCard($("#ttc"), D),
  corpus: () => ttcCard($("#ttc"), view(D)),
  model: () => panels($("#panels"), D),
}[document.body.dataset.page];
draw();
$$('input[name="view"]').forEach((i) => i.addEventListener("change", draw));
let width = innerWidth;
addEventListener("resize", () => {
  if (innerWidth === width) return;
  width = innerWidth;
  clearTimeout(draw.timer);
  draw.timer = setTimeout(draw, 150);
});
