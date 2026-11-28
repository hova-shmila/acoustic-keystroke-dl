"""Static HTML dashboards for training runs (no server, no external libraries).

render_run(run_dir)   -> <run_dir>/dashboard.html: this run's learning curves, every
                         metric per evaluation set, per environment, per key, confusions.
render_history(root)  -> <root>/dashboard.html and <root>/history.csv: all runs side by
                         side, what changed between consecutive runs, per-environment comparison.

Data is embedded as JSON, so each page is a single file that opens anywhere.
Both are rewritten by eval/runs.py whenever a run logs something.
"""

import json
from pathlib import Path

import pandas as pd
import yaml

_STYLE = """
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --ring: rgba(11,11,11,0.10);
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a;
  --good: #0ca30c; --warning: #fab219; --critical: #d03b3b; --info: #2a78d6;
  --seq-0: #f3f7fd; --seq-1: #cde2fb; --seq-2: #86b6ef; --seq-3: #3987e5; --seq-4: #1c5cab; --seq-5: #0d366b;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #ffffff; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --ring: rgba(255,255,255,0.10);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70;
    --seq-0: #1f2530; --seq-1: #104281; --seq-2: #1c5cab; --seq-3: #2a78d6; --seq-4: #6da7ec; --seq-5: #cde2fb;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #ffffff; --ink-2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --ring: rgba(255,255,255,0.10);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70;
  --seq-0: #1f2530; --seq-1: #104281; --seq-2: #1c5cab; --seq-3: #2a78d6; --seq-4: #6da7ec; --seq-5: #cde2fb;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1240px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 22px; margin: 0; } h2 { font-size: 16px; margin: 0 0 4px; } h3 { font-size: 14px; margin: 0 0 8px; }
.sub { color: var(--ink-2); margin: 2px 0 0; }
.muted { color: var(--muted); }
a { color: var(--s1); }
.head { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; justify-content: space-between; margin-bottom: 12px; }
.meta { display: flex; flex-wrap: wrap; gap: 6px 16px; color: var(--ink-2); font-size: 13px; margin: 8px 0 16px; }
.meta b { color: var(--ink); font-weight: 600; }
.status { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 600; padding: 2px 10px; border-radius: 99px; border: 1px solid var(--ring); background: var(--surface); }
.status i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 0 0 16px; }
select, input[type=search] { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--ring); border-radius: 6px; padding: 5px 8px; }
.grid { display: grid; gap: 16px; }
.g2 { grid-template-columns: repeat(auto-fill, minmax(min(100%, 520px), 1fr)); }
.g3 { grid-template-columns: repeat(auto-fill, minmax(min(100%, 340px), 1fr)); }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px; padding: 16px; min-width: 0; }
.card .note { color: var(--muted); font-size: 12px; margin: 0 0 8px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-bottom: 16px; }
.tile { background: var(--surface); border: 1px solid var(--ring); border-radius: 10px; padding: 12px 14px; }
.tile .label { color: var(--ink-2); font-size: 13px; }
.tile .value { font-size: 26px; font-weight: 600; margin-top: 2px; }
.tile.hero .value { font-size: 48px; line-height: 1.1; }
.tile .detail { color: var(--muted); font-size: 12px; }
section { margin-top: 16px; }
.tablewrap { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--ink-2); font-weight: 600; cursor: pointer; user-select: none; position: sticky; top: 0; background: var(--surface); }
th.num, td.num { text-align: right; font-variant-numeric: tabular-nums; }
th .arrow { color: var(--muted); font-size: 11px; }
td.wrap { white-space: normal; min-width: 220px; color: var(--ink-2); }
tr:hover td { background: color-mix(in srgb, var(--s1) 6%, transparent); }
.scroll { max-height: 460px; overflow: auto; }
svg { display: block; width: 100%; height: auto; overflow: visible; }
svg text { fill: var(--muted); font-size: 11px; font-family: inherit; }
.legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--ink-2); margin: 0 0 6px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { display: inline-block; width: 14px; height: 2px; border-radius: 1px; }
.legend i.box { height: 10px; width: 10px; border-radius: 2px; }
#tip { position: fixed; pointer-events: none; z-index: 10; background: var(--surface); color: var(--ink); border: 1px solid var(--ring);
  border-radius: 8px; padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 16px rgba(0,0,0,.12); display: none; max-width: 340px; }
#tip .t { color: var(--ink-2); margin-bottom: 4px; }
#tip .row { display: flex; align-items: center; gap: 8px; }
#tip .row b { font-variant-numeric: tabular-nums; }
#tip .key { width: 12px; height: 2px; display: inline-block; }
details summary { cursor: pointer; color: var(--ink-2); }
pre { font-size: 12px; overflow: auto; max-height: 420px; background: var(--page); padding: 12px; border-radius: 6px; }
.empty { color: var(--muted); padding: 24px 0; text-align: center; }
.hit { fill: transparent; }
"""

_LIB = r"""
const $ = (s, el = document) => el.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs = {}, text) {
  const e = tag.startsWith("svg:") ? document.createElementNS(NS, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
const pct = v => v === null || v === undefined || Number.isNaN(v) ? "–" : (100 * v).toFixed(1) + "%";
const num = (v, d = 3) => v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d);
const int = v => v === null || v === undefined ? "–" : Number(v).toLocaleString();
const STATUS = { completed: ["var(--good)", "Completed"], running: ["var(--info)", "Running"],
                 failed: ["var(--critical)", "Failed"], stopped: ["var(--warning)", "Stopped"] };
function statusPill(s) {
  const [c, label] = STATUS[s] || ["var(--muted)", s];
  const p = el("span", { class: "status" }); p.append(el("i", { style: `background:${c}` }), document.createTextNode(label));
  return p;
}

// tooltip -----------------------------------------------------------------
const tip = el("div", { id: "tip" }); document.addEventListener("DOMContentLoaded", () => document.body.append(tip));
function showTip(evt, title, rows) {
  tip.replaceChildren();
  if (title) tip.append(el("div", { class: "t" }, title));
  for (const r of rows) {
    const row = el("div", { class: "row" });
    if (r.color) row.append(el("span", { class: "key", style: `background:${r.color}` }));
    row.append(el("b", {}, r.value)); if (r.label) row.append(el("span", { class: "muted" }, r.label));
    tip.append(row);
  }
  tip.style.display = "block";
  const x = Math.min(evt.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  const y = Math.min(evt.clientY + 14, window.innerHeight - tip.offsetHeight - 8);
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => { tip.style.display = "none"; };

function legend(items, box = false) {
  const lg = el("div", { class: "legend" });
  for (const it of items) { const s = el("span"); s.append(el("i", { class: box ? "box" : "", style: `background:${it.color}` }), document.createTextNode(it.name)); lg.append(s); }
  return lg;
}
const widthOf = host => Math.max(300, Math.round(host.getBoundingClientRect().width - 32));
function niceTicks(lo, hi, n = 5) {
  if (hi === lo) { hi = lo + 1; }
  const step0 = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0);
  const ticks = []; for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) ticks.push(+t.toFixed(10));
  return ticks;
}

// line chart with crosshair -------------------------------------------------
function lineChart(host, { series, xLabel = "epoch", yFormat = v => num(v), yMin, yMax, marker, markerLabel, height = 220 }) {
  series = series.filter(s => s.points.length);
  if (!series.length) { host.append(el("div", { class: "empty" }, "No data yet")); return; }
  if (series.length > 1) host.append(legend(series));
  const W = widthOf(host), H = height, m = { l: 52, r: 12, t: 8, b: 24 };
  const xs = series.flatMap(s => s.points.map(p => p[0])), ys = series.flatMap(s => s.points.map(p => p[1]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs) === x0 ? x0 + 1 : Math.max(...xs);
  let y0 = yMin ?? Math.min(...ys), y1 = yMax ?? Math.max(...ys);
  if (yMin === undefined) { const pad = (y1 - y0) * 0.08 || 0.1; y0 -= pad; y1 += pad; }
  const yt = niceTicks(y0, y1); y0 = Math.min(y0, yt[0]); y1 = Math.max(y1, yt[yt.length - 1]);
  const X = x => m.l + (x - x0) / (x1 - x0) * (W - m.l - m.r), Y = y => H - m.b - (y - y0) / (y1 - y0) * (H - m.t - m.b);
  const svg = el("svg:svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  for (const t of yt) {
    svg.append(el("svg:line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: "var(--grid)", "stroke-width": 1 }));
    svg.append(el("svg:text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, yFormat(t)));
  }
  for (const t of niceTicks(x0, x1, 6).filter(t => Number.isInteger(t) || x1 - x0 < 6))
    svg.append(el("svg:text", { x: X(t), y: H - m.b + 16, "text-anchor": "middle" }, t));
  svg.append(el("svg:line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: "var(--axis)", "stroke-width": 1 }));
  if (marker !== undefined && marker !== null) {
    svg.append(el("svg:line", { x1: X(marker), x2: X(marker), y1: m.t, y2: H - m.b, stroke: "var(--axis)", "stroke-width": 1 }));
    svg.append(el("svg:text", { x: X(marker) + 4, y: m.t + 10 }, markerLabel || ""));
  }
  for (const s of series) {
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
    svg.append(el("svg:path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    if (s.points.length === 1) svg.append(el("svg:circle", { cx: X(s.points[0][0]), cy: Y(s.points[0][1]), r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2 }));
  }
  const cross = el("svg:line", { y1: m.t, y2: H - m.b, stroke: "var(--muted)", "stroke-width": 1, visibility: "hidden" });
  const dots = series.map(s => { const c = el("svg:circle", { r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden" }); return c; });
  svg.append(cross, ...dots);
  const hit = el("svg:rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, class: "hit" });
  const allX = [...new Set(xs)].sort((a, b) => a - b);
  hit.addEventListener("pointermove", e => {
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) / r.width * W;
    const xv = x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0);
    const near = allX.reduce((a, b) => Math.abs(b - xv) < Math.abs(a - xv) ? b : a);
    cross.setAttribute("x1", X(near)); cross.setAttribute("x2", X(near)); cross.setAttribute("visibility", "visible");
    const rows = [];
    series.forEach((s, i) => {
      const p = s.points.find(q => q[0] === near);
      if (p) { dots[i].setAttribute("cx", X(p[0])); dots[i].setAttribute("cy", Y(p[1])); dots[i].setAttribute("visibility", "visible"); rows.push({ color: s.color, value: yFormat(p[1]), label: s.name }); }
      else dots[i].setAttribute("visibility", "hidden");
    });
    showTip(e, `${xLabel} ${near}`, rows);
  });
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); dots.forEach(d => d.setAttribute("visibility", "hidden")); hideTip(); });
  svg.append(hit);
  host.append(svg);
}

// grouped columns ------------------------------------------------------------
function groupedBars(host, { categories, series, yFormat = pct, yMax = 1, height = 220 }) {
  if (!categories.length) { host.append(el("div", { class: "empty" }, "No data")); return; }
  if (series.length > 1) host.append(legend(series, true));
  const W = widthOf(host), H = height, m = { l: 48, r: 8, t: 8, b: 28 };
  const svg = el("svg:svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });
  const Y = v => H - m.b - v / yMax * (H - m.t - m.b);
  for (const t of niceTicks(0, yMax, 4)) {
    svg.append(el("svg:line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: "var(--grid)", "stroke-width": 1 }));
    svg.append(el("svg:text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, yFormat(t)));
  }
  const band = (W - m.l - m.r) / categories.length;
  const bw = Math.min(24, (band * 0.7 - 2 * (series.length - 1)) / series.length);
  const groupW = series.length * bw + 2 * (series.length - 1);
  categories.forEach((cat, ci) => {
    const gx = m.l + ci * band + (band - groupW) / 2;
    series.forEach((s, si) => {
      const v = s.values[ci]; if (v === null || v === undefined) return;
      const x = gx + si * (bw + 2), y = Y(v), h = H - m.b - y, r = Math.min(4, h, bw / 2);
      const d = `M${x},${H - m.b}V${y + r}Q${x},${y} ${x + r},${y}H${x + bw - r}Q${x + bw},${y} ${x + bw},${y + r}V${H - m.b}Z`;
      const bar = el("svg:path", { d, fill: s.color });
      const hit = el("svg:rect", { x: x - 2, y: m.t, width: bw + 4, height: H - m.t - m.b, class: "hit" });
      hit.addEventListener("pointermove", e => { bar.setAttribute("opacity", 0.8); showTip(e, cat, [{ color: s.color, value: yFormat(v), label: s.name + (s.notes ? " · " + s.notes[ci] : "") }]); });
      hit.addEventListener("pointerleave", () => { bar.setAttribute("opacity", 1); hideTip(); });
      svg.append(bar, hit);
    });
    const lbl = el("svg:text", { x: m.l + ci * band + band / 2, y: H - m.b + 16, "text-anchor": "middle" }, cat.length > band / 6.5 ? cat.slice(0, Math.max(3, Math.floor(band / 6.5) - 1)) + "…" : cat);
    svg.append(lbl);
  });
  svg.append(el("svg:line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: "var(--axis)", "stroke-width": 1 }));
  host.append(svg);
}

// heatmap (row-normalized confusion matrix) -----------------------------------
function heatmap(host, { labels, matrix }) {
  const n = labels.length, cell = n > 40 ? 9 : 14, lab = 56;
  const W = lab + n * cell + 4, H = lab + n * cell + 4;
  const svg = el("svg:svg", { viewBox: `0 0 ${W} ${H}`, role: "img", style: `max-width:${W * 1.4}px` });
  const steps = ["var(--seq-0)", "var(--seq-1)", "var(--seq-2)", "var(--seq-3)", "var(--seq-4)", "var(--seq-5)"];
  const color = f => f <= 0 ? null : steps[Math.min(5, 1 + Math.floor(f * 5))];
  const fs = n > 40 ? 7 : 9;
  labels.forEach((k, i) => {
    svg.append(el("svg:text", { x: lab - 4, y: lab + i * cell + cell * 0.75, "text-anchor": "end", style: `font-size:${fs}px` }, k));
    svg.append(el("svg:text", { x: 0, y: 0, "text-anchor": "start", style: `font-size:${fs}px`, transform: `translate(${lab + i * cell + cell * 0.75},${lab - 4}) rotate(-90)` }, k));
  });
  svg.append(el("svg:rect", { x: lab, y: lab, width: n * cell, height: n * cell, fill: "var(--seq-0)" }));
  matrix.forEach((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0);
    row.forEach((c, j) => {
      const f = tot ? c / tot : 0, col = color(f);
      if (!col) return;
      const r = el("svg:rect", { x: lab + j * cell + 0.5, y: lab + i * cell + 0.5, width: cell - 1, height: cell - 1, rx: 1, fill: col });
      r.addEventListener("pointermove", e => { r.setAttribute("stroke", "var(--ink)"); showTip(e, `true ${labels[i]} → predicted ${labels[j]}`, [{ value: `${c} of ${tot}`, label: pct(f) + " of true " + labels[i] }]); });
      r.addEventListener("pointerleave", () => { r.removeAttribute("stroke"); hideTip(); });
      svg.append(r);
    });
  });
  svg.append(el("svg:text", { x: lab, y: H, style: "font-size:10px" }, "rows: true key · columns: predicted key · shade: share of the row"));
  host.append(svg);
}

// sortable table ---------------------------------------------------------------
function table(host, { columns, rows, sort, desc = false, onRow }) {
  let key = sort, dir = desc ? -1 : 1;
  const wrap = el("div", { class: "tablewrap" }), t = el("table"), thead = el("thead"), tbody = el("tbody");
  t.append(thead, tbody); wrap.append(t); host.append(wrap);
  function draw() {
    thead.replaceChildren(); tbody.replaceChildren();
    const tr = el("tr");
    for (const c of columns) {
      const th = el("th", { class: c.num ? "num" : "" }, c.label);
      if (c.key === key) th.append(el("span", { class: "arrow" }, dir > 0 ? " ▲" : " ▼"));
      if (c.sortable !== false) th.addEventListener("click", () => { dir = key === c.key ? -dir : (c.num ? -1 : 1); key = c.key; draw(); });
      tr.append(th);
    }
    thead.append(tr);
    const val = (r, k) => { const v = typeof k === "function" ? k(r) : r[k]; return v === null || v === undefined ? -Infinity : v; };
    const sorted = key ? [...rows].sort((a, b) => { const x = val(a, columns.find(c => c.key === key).get || key), y = val(b, columns.find(c => c.key === key).get || key); return (x > y ? 1 : x < y ? -1 : 0) * dir; }) : rows;
    for (const r of sorted) {
      const row = el("tr");
      for (const c of columns) {
        const v = c.get ? c.get(r) : r[c.key];
        const td = el("td", { class: (c.num ? "num " : "") + (c.wrap ? "wrap" : "") });
        if (c.render) td.append(c.render(r)); else td.textContent = c.fmt ? c.fmt(v) : (v ?? "–");
        row.append(td);
      }
      if (onRow) onRow(row, r);
      tbody.append(row);
    }
  }
  draw();
  return { redraw(newRows) { rows = newRows; draw(); } };
}
function card(parent, title, note) {
  const c = el("div", { class: "card" }); c.append(el("h3", {}, title)); if (note) c.append(el("p", { class: "note" }, note));
  parent.append(c); return c;
}
"""

_RUN_JS = r"""
const D = JSON.parse(document.getElementById("data").textContent);
const info = D.info, H = D.history, K = info.top_k || 5;
document.title = `${info.name} · run`;
$("#title").textContent = info.name;
$("#runid").textContent = info.run_id;
$("#status").append(statusPill(info.status));
const st = info.settings || {};
const meta = [["model", st.model], ["subset", st.subset], ["classes", st.class_set], ["split", st.split_scheme],
  ["normalization", st.normalization], ["seed", st.seed], ["device", info.device],
  ["commit", (info.git_commit || "–").slice(0, 7) + (info.git_dirty ? " (uncommitted changes)" : "")],
  ["started", (info.started || "").replace("T", " ")], ["duration", info.duration_s ? (info.duration_s / 60).toFixed(1) + " min" : "–"],
  ["epochs", info.epochs_run], ["best epoch", info.best_epoch ?? "–"]];
const tr = info.training || {};
if (info.training) {
  const bad = tr.epochs_without_improvement || {};
  meta.push(["parameters", tr.parameters ? (tr.parameters / 1e6).toFixed(1) + "M" : "–"], ["batch size", tr.batch_size],
    ["train clips", int(tr.train_clips)], ["val clips", int(tr.val_clips)], ["classes", tr.classes],
    ["best by", tr.best_metric],
    ["epochs without improvement", (tr.stop_on || []).map(m => `${m} ${bad[m] ?? 0}`).join(", ") + ` (stops at ${tr.patience}, max ${tr.max_epochs} epochs)`],
    ["stopped by", tr.stopped || (info.status === "running" ? "still training" : "–")]);
}
for (const [k, v] of meta) { const s = el("span"); s.append(document.createTextNode(k + " "), el("b", {}, v ?? "–")); $("#meta").append(s); }
if (info.status === "running") $("#live").textContent = "Run in progress: reload the page to see new epochs.";
if (info.error) $("#live").textContent = "Error: " + info.error;

// learning curves
const cols = H.length ? Object.keys(H[0]) : [];
const pts = c => H.filter(r => r[c] !== null && r[c] !== "" && !Number.isNaN(+r[c])).map(r => [+r.epoch, +r[c]]);
const pal = ["var(--s1)", "var(--s2)", "var(--s3)"];
const pick = re => cols.filter(c => c !== "epoch" && re.test(c));
const lossCols = pick(/loss/), accCols = pick(/top\d|acc|f1/).slice(0, 3), lrCols = pick(/^lr$|learning_rate/);
lineChart(card($("#curves"), "Loss", `Cross-entropy per epoch (x axis). The vertical line marks the best epoch (${tr.best_metric ? "best " + tr.best_metric : "lowest val loss"}).`),
  { series: lossCols.slice(0, 3).map((c, i) => ({ name: c, color: pal[i], points: pts(c) })), marker: info.best_epoch, markerLabel: "best" });
lineChart(card($("#curves"), "Accuracy", "Top-1 / top-k accuracy per epoch (x axis)."),
  { series: accCols.map((c, i) => ({ name: c, color: pal[i], points: pts(c) })), yFormat: pct, marker: info.best_epoch, markerLabel: "best" });
if (lrCols.length) lineChart(card($("#curves"), "Learning rate", "Per epoch (x axis)."), { series: [{ name: lrCols[0], color: pal[0], points: pts(lrCols[0]) }], yFormat: v => v.toExponential(1) });

// evaluation sets
const evNames = Object.keys(D.evals);
if (!evNames.length) { $("#evals").append(el("div", { class: "card empty" }, "No evaluation yet: results appear here when training finishes (val), and after the final test.")); }
else {
  const sel = $("#evalsel");
  for (const n of evNames) sel.append(el("option", { value: n }, `${n}  (${D.evals[n].split}, ${D.evals[n].overall.n} clips)`));
  sel.parentElement.hidden = false;
  sel.addEventListener("change", () => drawEval(sel.value));
  drawEval(evNames[0]);
}
function drawEval(name) {
  const E = D.evals[name], o = E.overall, k = E.top_k, root = $("#evals");
  root.replaceChildren();
  const tiles = el("div", { class: "tiles" }); root.append(tiles);
  const weak = E.groups.contrast.weak;
  const tileData = [["Top-1 accuracy", pct(o.top1), `${int(o.n)} clips`, true], [`Top-${k} accuracy`, pct(o[`top${k}`]), "true key among the k best"],
    ["Macro F1", pct(o.f1_macro), "mean over keys"], ["Weak clips top-1", pct(weak.top1), `${int(weak.n)} clips < ${E.weak_contrast_db} dB contrast`],
    ["Loss", num(o.loss), "cross-entropy"], ["Calibration error", pct(o.ece), "ECE: |confidence − accuracy|"]];
  for (const [label, value, detail, hero] of tileData) {
    const t = el("div", { class: "tile" + (hero ? " hero" : "") }); t.append(el("div", { class: "label" }, label), el("div", { class: "value" }, value), el("div", { class: "detail" }, detail)); tiles.append(t);
  }
  const g = el("div", { class: "grid g2" }); root.append(g);
  // overall measures
  const all = card(g, "All measures", "Macro = mean over keys present in this set; weighted = by key support.");
  const rows = [["Clips", int(o.n)], ["Loss (cross-entropy)", num(o.loss)], ["Top-1 accuracy", pct(o.top1)], [`Top-${k} accuracy`, pct(o[`top${k}`])],
    ["Precision (macro)", pct(o.precision_macro)], ["Recall (macro)", pct(o.recall_macro)], ["F1 (macro)", pct(o.f1_macro)],
    ["Precision (weighted)", pct(o.precision_weighted)], ["Recall (weighted)", pct(o.recall_weighted)], ["F1 (weighted)", pct(o.f1_weighted)],
    ["Balanced accuracy", pct(o.balanced_accuracy)], ["Expected calibration error", pct(o.ece)]];
  table(all, { columns: [{ key: 0, label: "Measure", sortable: false }, { key: 1, label: "Value", num: true, sortable: false }], rows });
  // per group
  const groupsCard = card(g, "By environment and contrast", `Top-1 and top-${k} per environment; weak = peak < ${E.weak_contrast_db} dB above the clip's median energy.`);
  const envs = E.groups.environment, envNames = Object.keys(envs);
  groupedBars(groupsCard, { categories: envNames, series: [
    { name: "top-1", color: "var(--s1)", values: envNames.map(e => envs[e].top1 ?? null), notes: envNames.map(e => `${envs[e].n} clips`) },
    { name: `top-${k}`, color: "var(--s2)", values: envNames.map(e => envs[e][`top${k}`] ?? null), notes: envNames.map(e => `${envs[e].n} clips`) }] });
  const grows = [...envNames.map(e => ({ group: e, ...envs[e] })), ...Object.entries(E.groups.contrast).map(([c, v]) => ({ group: c + " clips", ...v }))];
  table(groupsCard, { columns: [{ key: "group", label: "Group" }, { key: "n", label: "Clips", num: true, fmt: int },
    { key: "top1", label: "Top-1", num: true, fmt: pct }, { key: `top${k}`, label: `Top-${k}`, num: true, fmt: pct },
    { key: "f1_macro", label: "F1 macro", num: true, fmt: pct }, { key: "loss", label: "Loss", num: true, fmt: num }, { key: "ece", label: "ECE", num: true, fmt: pct }], rows: grows });
  // per key
  const keyCard = card(g, "Per key", "Click a column to sort. Worst keys first by default.");
  const kw = el("div", { class: "scroll" }); keyCard.append(kw);
  table(kw, { columns: [{ key: "key", label: "Key" }, { key: "support", label: "Clips", num: true, fmt: int },
    { key: "precision", label: "Precision", num: true, fmt: pct }, { key: "recall", label: "Recall (acc.)", num: true, fmt: pct },
    { key: "f1", label: "F1", num: true, fmt: pct }, { key: `top${k}`, label: `Top-${k}`, num: true, fmt: pct }],
    rows: E.per_class.filter(r => r.support > 0), sort: "f1" });
  // confusions
  const confCard = card(g, "Most frequent confusions", "True key predicted as another key; share = fraction of that key's clips.");
  const cw = el("div", { class: "scroll" }); confCard.append(cw);
  table(cw, { columns: [{ key: "true", label: "True" }, { key: "pred", label: "Predicted" }, { key: "count", label: "Clips", num: true, fmt: int },
    { key: "share_of_true", label: "Share", num: true, fmt: pct }], rows: E.top_confusions, sort: "count", desc: true });
  const cm = el("div", { class: "card" }); cm.append(el("h3", {}, "Confusion matrix"), el("p", { class: "note" }, "Hover a cell for counts."));
  const sec = el("section"); sec.append(cm); root.append(sec);
  heatmap(cm, { labels: E.labels, matrix: E.confusion_matrix });
}

// files + config
for (const f of D.files) { const a = el("a", { href: f }, f); $("#files").append(a, document.createTextNode("  ")); }
$("#config").textContent = D.config_text;
"""

_HISTORY_JS = r"""
const D = JSON.parse(document.getElementById("data").textContent);
const runs = D.runs;
$("#count").textContent = `${runs.length} run${runs.length === 1 ? "" : "s"} · newest first in the table`;
const evNames = [...new Set(runs.flatMap(r => Object.keys(r.evals || {})))];
const filters = { subset: "Subset", class_set: "Classes", model: "Model", split_scheme: "Split", normalization: "Normalization", status: "Status" };
const state = { q: "", eval: evNames[0], metric: "top1", sel: new Set() };
for (const [f, label] of Object.entries(filters)) {
  const vals = [...new Set(runs.map(r => f === "status" ? r.status : r.settings[f]))].filter(v => v !== undefined);
  const s = el("select", { "aria-label": label }); s.append(el("option", { value: "" }, `${label}: all`));
  for (const v of vals) s.append(el("option", { value: v }, `${label}: ${v}`));
  s.addEventListener("change", () => { state[f] = s.value; draw(); }); $("#filters").append(s);
}
const q = el("input", { type: "search", placeholder: "Search name or change…" }); q.addEventListener("input", () => { state.q = q.value.toLowerCase(); draw(); }); $("#filters").append(q);
const evSel = el("select", { "aria-label": "Evaluation set" });
for (const n of evNames) evSel.append(el("option", { value: n }, `Eval: ${n}`));
evSel.addEventListener("change", () => { state.eval = evSel.value; draw(); }); if (evNames.length) $("#filters").append(evSel);
const metrics = { top1: "Top-1", topk: "Top-k", f1_macro: "Macro F1", weak_top1: "Weak-clip top-1", balanced_accuracy: "Balanced acc.", loss: "Loss", ece: "ECE" };
const mSel = el("select", { "aria-label": "Metric" });
for (const [k, v] of Object.entries(metrics)) mSel.append(el("option", { value: k }, `Metric: ${v}`));
mSel.addEventListener("change", () => { state.metric = mSel.value; draw(); }); $("#filters").append(mSel);

function metricOf(r, m, ev = state.eval) {
  const E = (r.evals || {})[ev]; if (!E) return null;
  if (m === "weak_top1") return E.weak?.top1 ?? null;
  if (m === "topk") { const k = Object.keys(E.overall).find(x => /^top\d+$/.test(x) && x !== "top1"); return k ? E.overall[k] : null; }
  return E.overall[m] ?? null;
}
const isPct = m => m !== "loss";
function visible() {
  return runs.filter(r => Object.keys(filters).every(f => !state[f] || String(f === "status" ? r.status : r.settings[f]) === state[f])
    && (!state.q || (r.name + " " + (r.changed || []).join(" ")).toLowerCase().includes(state.q)));
}
function draw() {
  const vis = visible();
  // trend
  const tr = $("#trend"); tr.replaceChildren(el("h3", {}, `${metrics[state.metric]} per run`),
    el("p", { class: "note" }, `Evaluation set ${state.eval || "–"}, in the order runs were started. Hover a point for the run and what changed.`));
  const pts = vis.map((r, i) => [i + 1, metricOf(r, state.metric), r]).filter(p => p[1] !== null);
  if (!pts.length) tr.append(el("div", { class: "empty" }, "No finished evaluations match the filters."));
  else dotChart(tr, pts);
  // compare environments
  const cmp = $("#compare"); cmp.replaceChildren(el("h3", {}, "Compare runs per environment"),
    el("p", { class: "note" }, "Tick up to 3 runs in the table. Top-1 per environment on the selected evaluation set."));
  const sel = vis.filter(r => state.sel.has(r.run_id)).slice(0, 3);
  if (!sel.length) cmp.append(el("div", { class: "empty" }, "No runs ticked."));
  else {
    const envs = [...new Set(sel.flatMap(r => Object.keys(r.evals?.[state.eval]?.environment || {})))];
    groupedBars(cmp, { categories: envs, series: sel.map((r, i) => ({ name: r.name + " · " + r.run_id.slice(0, 15), color: `var(--s${i + 1})`,
      values: envs.map(e => r.evals?.[state.eval]?.environment?.[e] ?? null) })) });
  }
  // table
  const envCols = [...new Set(vis.flatMap(r => Object.keys(r.evals?.[state.eval]?.environment || {})))];
  const host = $("#runs"); host.replaceChildren();
  table(host, { rows: [...vis].reverse(), columns: [
    { key: "sel", label: "", sortable: false, render: r => { const c = el("input", { type: "checkbox", "aria-label": "compare" }); c.checked = state.sel.has(r.run_id);
        c.addEventListener("change", () => { c.checked ? state.sel.add(r.run_id) : state.sel.delete(r.run_id); if (state.sel.size > 3) { c.checked = false; state.sel.delete(r.run_id); } draw(); }); return c; } },
    { key: "started", label: "Started", fmt: v => (v || "").replace("T", " ").slice(0, 16) },
    { key: "name", label: "Run", render: r => el("a", { href: r.link }, r.name) },
    { key: "status", label: "Status", render: r => statusPill(r.status) },
    ...["model", "subset", "class_set", "split_scheme", "normalization"].map(k => ({ key: k, label: filters[k] || k, get: r => r.settings[k] })),
    { key: "epochs_run", label: "Epochs", num: true }, { key: "best_epoch", label: "Best", num: true },
    ...Object.entries(metrics).map(([m, label]) => ({ key: "m_" + m, label, num: true, get: r => metricOf(r, m), fmt: isPct(m) ? pct : num })),
    ...envCols.map(e => ({ key: "e_" + e, label: e, num: true, get: r => r.evals?.[state.eval]?.environment?.[e] ?? null, fmt: pct })),
    { key: "changed", label: "Changed vs previous run", wrap: true, sortable: false, get: r => (r.changed || []).join("; ") || "–" },
  ] });
}
function dotChart(host, pts) {
  const W = widthOf(host), Hh = 240, m = { l: 52, r: 12, t: 18, b: 28 };
  const ys = pts.map(p => p[1]);
  let y0 = isPct(state.metric) ? Math.max(0, Math.min(...ys) - 0.05) : Math.min(...ys) * 0.95, y1 = isPct(state.metric) ? Math.min(1, Math.max(...ys) + 0.05) : Math.max(...ys) * 1.05;
  if (y1 === y0) { y1 += 0.05; y0 -= 0.05; }
  const yt = niceTicks(y0, y1); y0 = Math.min(y0, yt[0]); y1 = Math.max(y1, yt[yt.length - 1]);
  const n = pts[pts.length - 1][0];
  const X = i => m.l + (n === 1 ? 0.5 : (i - 1) / (n - 1)) * (W - m.l - m.r), Y = v => Hh - m.b - (v - y0) / (y1 - y0) * (Hh - m.t - m.b);
  const svg = el("svg:svg", { viewBox: `0 0 ${W} ${Hh}` });
  const f = isPct(state.metric) ? pct : num;
  for (const t of yt) { svg.append(el("svg:line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), stroke: "var(--grid)", "stroke-width": 1 })); svg.append(el("svg:text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, f(t))); }
  svg.append(el("svg:line", { x1: m.l, x2: W - m.r, y1: Hh - m.b, y2: Hh - m.b, stroke: "var(--axis)", "stroke-width": 1 }));
  svg.append(el("svg:text", { x: W - m.r, y: Hh - 4, "text-anchor": "end" }, "run (oldest → newest)"));
  if (pts.length > 1) svg.append(el("svg:path", { d: pts.map((p, i) => `${i ? "L" : "M"}${X(p[0])},${Y(p[1])}`).join(""), fill: "none", stroke: "var(--grid)", "stroke-width": 1.5 }));
  const best = pts.reduce((a, b) => (state.metric === "loss" || state.metric === "ece" ? b[1] < a[1] : b[1] > a[1]) ? b : a);
  for (const p of pts) {
    const dot = el("svg:circle", { cx: X(p[0]), cy: Y(p[1]), r: 5, fill: "var(--s1)", stroke: "var(--surface)", "stroke-width": 2 });
    const hit = el("svg:circle", { cx: X(p[0]), cy: Y(p[1]), r: 12, class: "hit" });
    hit.addEventListener("pointermove", e => { dot.setAttribute("r", 7); const r = p[2];
      showTip(e, `${r.name} · ${(r.started || "").replace("T", " ").slice(0, 16)}`, [{ color: "var(--s1)", value: f(p[1]), label: metrics[state.metric] },
        ...(r.changed || []).slice(0, 6).map(c => ({ value: "", label: c }))]); });
    hit.addEventListener("pointerleave", () => { dot.setAttribute("r", 5); hideTip(); });
    hit.addEventListener("click", () => { location.href = p[2].link; });
    svg.append(dot, hit);
  }
  svg.append(el("svg:text", { x: X(best[0]), y: Y(best[1]) - 10, "text-anchor": "middle", style: "fill:var(--ink-2)" }, `best ${f(best[1])}`));
  host.append(svg);
}
draw();
"""

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{style}</style></head>
<body><main>{body}</main>
<script id="data" type="application/json">{data}</script>
<script>{lib}{js}</script></body></html>
"""

_RUN_BODY = """
<div class="head"><div><h1 id="title"></h1><p class="sub" id="runid"></p></div><div id="status"></div></div>
<p class="sub"><a href="../dashboard.html">← all runs</a> <span class="muted" id="live"></span></p>
<div class="meta" id="meta"></div>
<h2>Training</h2>
<div class="grid g3" id="curves" style="margin:8px 0 24px"></div>
<div class="head"><h2>Evaluation</h2><label hidden><select id="evalsel" aria-label="Evaluation set"></select></label></div>
<div id="evals"></div>
<section class="card"><h3>Files</h3><p id="files"></p>
<details><summary>Exact configuration of this run</summary><pre id="config"></pre></details></section>
"""

_HISTORY_BODY = """
<div class="head"><div><h1>Training runs</h1><p class="sub" id="count"></p></div></div>
<div class="bar" id="filters"></div>
<div class="grid g2">
  <div class="card" id="trend"></div>
  <div class="card" id="compare"></div>
</div>
<section class="card"><h3>All runs</h3><p class="note">Every measure is in history.csv next to this page, one row per run.</p><div id="runs" class="scroll" style="max-height:none"></div></section>
"""


def _write(path: Path, title: str, body: str, js: str, data: dict) -> None:
    payload = json.dumps(data, default=str).replace("</", "<\\/")
    path.write_text(_PAGE.format(title=title, style=_STYLE, body=body, data=payload, lib=_LIB, js=js),
                    encoding="utf-8")


def render_run(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run.json").read_text())
    hist_path = run_dir / "history.csv"
    history = pd.read_csv(hist_path).to_dict("records") if hist_path.exists() else []
    evals = {}
    for name in info.get("evals", {}):
        path = run_dir / f"eval_{name}.json"
        if path.exists():
            evals[name] = json.loads(path.read_text())
    cfg_path = run_dir / "config.yaml"
    config_text = cfg_path.read_text() if cfg_path.exists() else ""
    cfg = yaml.safe_load(config_text) if config_text else {}
    info["top_k"] = cfg.get("train", {}).get("evaluate", {}).get("top_k", 5)
    files = sorted(p.name for p in run_dir.iterdir() if p.suffix in (".csv", ".json", ".yaml"))
    data = {"info": info, "history": history, "evals": evals, "files": files, "config_text": config_text}
    out = run_dir / "dashboard.html"
    _write(out, f"{info['name']} · run", _RUN_BODY, _RUN_JS, data)
    return out


def render_history(root: str | Path) -> Path:
    from keystroke.eval.runs import history_table, load_runs  # runs imports this module

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root)
    history_table(runs).to_csv(root / "history.csv", index=False)
    slim = [{k: r.get(k) for k in ("run_id", "name", "status", "started", "duration_s", "epochs_run",
                                   "best_epoch", "settings", "evals", "changed")} | {"link": f"{r['run_id']}/dashboard.html"}
            for r in runs]
    out = root / "dashboard.html"
    _write(out, "Training runs", _HISTORY_BODY, _HISTORY_JS, {"runs": slim})
    return out
