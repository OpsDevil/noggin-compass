"use strict";
/* The page: the picture, live or a saved frame; a timeline of the head, sleep, movement and the
   thermometers to go back in time with; what is now; the thermometers; sleep outside the crib.
   Sentences come from the program in the bot's words; the page lays them out and draws.

   Times are seconds of the program's wall clock and are read back with the UTC getters, so the
   page shows the hours the bot says whatever time zone the browser is set to. The page formats
   clock times and dates only: every duration is the program's own words. */

const setup = JSON.parse(document.getElementById("setup").textContent);
const T = setup.text;
const $ = (id) => document.getElementById(id);

/* Words, numbers and elements */

// The bot's templates the page fills itself, as Python's str.format does: {name} and {name:02d}.
function fill(template, values) {
  return template.replace(/\{(\w+)(?::0(\d)d)?\}/g, (all, name, width) =>
    name in values ? String(values[name]).padStart(width ? Number(width) : 0, "0") : all);
}

const pad = (n) => String(n).padStart(2, "0");
function clock(seconds, withSeconds) {
  const moment = new Date(seconds * 1000);
  const hours = pad(moment.getUTCHours()) + ":" + pad(moment.getUTCMinutes());
  return withSeconds ? hours + ":" + pad(moment.getUTCSeconds()) : hours;
}
const dates = new Intl.DateTimeFormat(setup.lang, { day: "numeric", month: "short", timeZone: "UTC" });
const dayName = (seconds) => dates.format(new Date(seconds * 1000));
const isoDay = (seconds) => new Date(seconds * 1000).toISOString().slice(0, 10);
// The report day a moment belongs to: it begins at tracking.day_starts_at, not always at midnight.
const reportDay = (seconds) => isoDay(seconds - setup.day_start);
const capital = (line) => (line ? line[0].toUpperCase() + line.slice(1) : line);

function el(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined && content !== null) node.textContent = content;
  return node;
}

function button(label, onclick, className) {
  const node = el("button", className, label);
  node.type = "button";
  node.onclick = onclick;
  return node;
}

function show(node, value) {
  node.hidden = !value;
  if (value) node.textContent = value;
}

function swatch(color, className) {
  const node = el("i", "swatch" + (className ? " " + className : ""));
  if (color) node.style.background = color;
  return node;
}

// Re-drawn only when what it shows has changed, so a button is not swapped under a finger.
const drawn = {};
function once(name, data, draw) {
  const key = JSON.stringify(data);
  if (drawn[name] === key) return;
  drawn[name] = key;
  draw(data);
}

const style = getComputedStyle(document.documentElement);
const color = (name) => style.getPropertyValue("--" + name).trim();
const SIDES = { left: color("left"), right: color("right"), center: color("center"), unknown: color("unknown") };
const C = {
  ground: color("ground"), grid: color("grid"), midnight: color("midnight"), label: color("dim"),
  asleep: color("asleep"), outside: color("outside"), overlap: color("overlap"), still: color("still"),
  restless: color("restless"), cold: color("cold"), frames: color("frames"), glow: color("glow"),
  hatch: color("hatch"), lines: [color("line-1"), color("line-2"), color("line-3")],
};

const ICONS = {
  back: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5.5 5v14"/><path class="solid" d="M19 5.5 9 12l10 6.5z"/></svg>',
  forward: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M18.5 5v14"/><path class="solid" d="M5 5.5 15 12 5 18.5z"/></svg>',
  prev: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14.5 5.5 8 12l6.5 6.5"/></svg>',
  next: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9.5 5.5 16 12l-6.5 6.5"/></svg>',
  play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path class="solid" d="M7 4.5v15L19.5 12z"/></svg>',
  pause: '<svg viewBox="0 0 24 24" aria-hidden="true"><path class="solid" d="M6.5 5h4v14h-4zM13.5 5h4v14h-4z"/></svg>',
  out: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 12h12"/></svg>',
  in: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 12h12M12 6v12"/></svg>',
};

async function getJSON(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error(String(response.status));
  return response.json();
}

async function post(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return response.json();
}

// A button of the bot pressed here: its answer is said under the block, then the page is read again.
async function press(data, where) {
  try {
    say(where, (await post("/api/press", { data })).text);
  } catch {
    say(where, T["web.offline"]);
  }
  afterChange();
}

async function command(value, where) {
  try {
    say(where, (await post("/api/command", { text: value })).text);
  } catch {
    say(where, T["web.offline"]);
  }
  afterChange();
}

const notices = {};
function say(where, value) {
  const node = $(where);
  show(node, value);
  clearTimeout(notices[where]);
  notices[where] = setTimeout(() => { node.hidden = true; }, 20000);
}

function afterChange() {
  drawn.climateActions = drawn.naps = drawn.banner = null;
  refresh(false);
  loadNaps();
  loadTimeline(tl.day);
}

/* The picture: live, or the saved frame the timeline points at */

const viewer = $("viewer"), empty = $("empty"), marked = $("marked");
let picture = $("frame");
let wanted = null, shown = null, loading = false, generation = 0;
const live = { at: null, key: null, clock: null, clockRead: 0, caption: "", silent: false };
let online = true;
let cursor = null; // {t, i}: the saved frame shown and its place in tl.frames (-1: none near t); null while live
let about = null; // what the program says of the saved frame shown: {at, caption, ago}

marked.checked = localStorage.getItem("marked") !== "0";
viewer.style.aspectRatio = localStorage.getItem("ratio") || "";
marked.onchange = () => {
  localStorage.setItem("marked", marked.checked ? "1" : "0");
  if (cursor) settle();
  else showLive();
};

const liveURL = () => "/frame.jpg?marked=" + (marked.checked ? 1 : 0) + "&at=" + encodeURIComponent(live.key);
const savedURL = (at, size) =>
  "/snapshot.jpg?at=" + at + "&marked=" + (marked.checked ? 1 : 0) + "&size=" + size + "&v=" + setup.version;

// The picture is swapped once the next one is ready, so it does not flicker; while one loads,
// only the last one wanted is asked for next, so a finger on the timeline skips frames rather
// than queueing them. A few pictures a second at most: the computer draws them next to the camera.
const PICTURE_GAP = 160;
let asked = -Infinity, waiting = null;
const busy = () => loading || waiting !== null;

function want(url) {
  wanted = url;
  if (url === shown && (!cursor || cursor.i >= 0)) empty.hidden = true;
  if (!busy()) fetchPicture();
}

function fetchPicture() {
  const url = wanted;
  if (!url || url === shown) return;
  const wait = asked + PICTURE_GAP - performance.now();
  if (wait > 0) {
    waiting = setTimeout(() => {
      waiting = null;
      fetchPicture();
    }, wait);
    return;
  }
  asked = performance.now();
  const mine = generation;
  const image = new Image();
  image.alt = "";
  image.draggable = false;
  loading = true;
  image.src = url;
  image.decode().then(() => {
    loading = false;
    if (mine === generation) {
      if (image.naturalWidth && image.naturalHeight) {
        const ratio = image.naturalWidth + " / " + image.naturalHeight;
        viewer.style.aspectRatio = ratio;
        localStorage.setItem("ratio", ratio); // the next visit opens in the right shape
      }
      image.id = "frame";
      picture.replaceWith(image);
      picture = image;
      shown = url;
      if (!cursor || cursor.i >= 0) empty.hidden = true;
    }
    if (wanted !== url) fetchPicture();
  }, () => {
    loading = false;
    if (wanted !== url) fetchPicture();
    else if (mine === generation && cursor) {
      wanted = null;
      $("caption").textContent = "";
      blank(fill(T["web.no_frame_near"], { time: clock(cursor.t) }));
    }
  });
}

function blank(line, actions = []) {
  const parts = [el("div", null, line)];
  if (actions.length) {
    const row = el("div", "actions");
    row.append(...actions);
    parts.push(row);
  }
  empty.replaceChildren(...parts);
  empty.hidden = false;
}

function showLive() {
  $("caption").textContent = live.caption;
  if (live.key) want(liveURL());
  else blank(T["bot.no_data"]);
}

// The badge under the picture says whether it is live and, for a saved frame, when it was.
function drawBadge() {
  const badge = $("badge"), line = $("badge-text");
  viewer.classList.toggle("past", Boolean(cursor));
  viewer.classList.toggle("stale", !cursor && (!online || live.silent));
  document.body.classList.toggle("in-past", Boolean(cursor));
  if (cursor) {
    badge.className = "badge past";
    const recent = live.clock !== null && live.clock - cursor.t < 86400;
    line.replaceChildren(el("strong", null, (recent ? "" : dayName(cursor.t) + " ") + clock(cursor.t, true)));
    if (about && about.at === cursor.t && about.ago) line.append(" " + about.ago);
  } else if (!online || live.silent) {
    badge.className = "badge stale";
    line.textContent = live.at !== null ? clock(live.at, true) : T["web.offline"];
  } else {
    badge.className = "badge";
    line.replaceChildren(T["web.live"]);
    if (live.at !== null) line.append(" ", el("span", "clock", clock(live.at, true)));
  }
}

// A saved frame's caption, the one /photo gives it, and how long ago it was: asked for at most a
// few times a second, as frames flick by while the timeline is dragged or played, and again now
// and then while one stays on screen.
let captionAt = null, captionTimer = null, captionLast = 0;
function loadCaption(at) {
  captionAt = at;
  if (captionTimer) return;
  captionTimer = setTimeout(async () => {
    captionTimer = null;
    captionLast = performance.now();
    const asked = captionAt;
    try {
      const info = await getJSON("/api/snapshot?at=" + asked);
      if (cursor && cursor.t === asked) {
        about = info;
        $("caption").textContent = info.caption;
        drawBadge();
      }
    } catch {}
  }, Math.max(60, 350 - (performance.now() - captionLast)));
}
setInterval(() => {
  if (cursor && cursor.i >= 0 && !playing && !document.hidden) loadCaption(cursor.t);
}, 30000);

/* Now, the alarm and the thermometers, every second */

// What needs doing whatever part of the page is in sight: no connection, the cold alarm, a
// camera that sends nothing.
function drawBanner(state) {
  let kind = "", lines = [];
  if (!online) {
    kind = "offline";
    lines = [T["web.offline"]];
  } else if (state.climate && state.climate.ringing) {
    kind = "alarm";
    lines = state.climate.status;
  } else if (state.now.silent) {
    kind = "warn";
    lines = [state.now.silent];
  }
  once("banner", [kind, lines], () => {
    const banner = $("banner");
    banner.hidden = !kind;
    banner.className = "banner " + kind;
    $("banner-text").textContent = lines.join("\n");
    const actions = [];
    if (kind === "alarm") {
      actions.push(button(T["climate.btn_off"], () => press("climate:off", "climate-notice"), "primary"));
      actions.push(button(setup.mute.label, () => press(setup.mute.data, "climate-notice")));
    }
    $("banner-actions").replaceChildren(...actions);
  });
}

// On a phone the banner is fixed at the bottom; the page ends that much lower, so it covers nothing.
new ResizeObserver(() => document.body.style.setProperty("--banner", $("banner").offsetHeight + "px")).observe($("banner"));

function drawNow(now) {
  once("side", [now.side, now.head, now.stint], () => {
    const side = $("side");
    side.className = "side " + (now.side || "none");
    if (!now.side) {
      side.replaceChildren(el("div", "sentence", now.head));
      return;
    }
    const words = el("div", "words");
    words.append(el("div", "word", capital(setup.sides[now.side])));
    if (now.stint) words.append(el("div", "for", fill(T["web.on_side"], { duration: now.stint })));
    else if (now.side !== "center") words.append(el("div", "for", now.head));
    side.replaceChildren(el("span", "mark"), words);
  });
  show($("turn"), now.turn);
  $("turn").classList.toggle("due", now.due);
  show($("asleep"), now.asleep);
  const total = now.left + now.right;
  $("balance").hidden = !now.balance;
  if (now.balance) {
    $("meter-left").style.width = (total ? (100 * now.left) / total : 0) + "%";
    $("meter-right").style.width = (total ? (100 * now.right) / total : 0) + "%";
    $("balance-text").textContent = now.balance;
  }
  // The tab says it too: a laptop's tab bar is a glance away.
  const title = now.due ? now.turn : now.side ? capital(setup.sides[now.side]) + (now.stint ? " " + now.stint : "") : "";
  document.title = title ? title + " - noggin-compass" : "noggin-compass";
}

function drawClimate(climate) {
  $("climate").hidden = !climate;
  if (!climate) return;
  once("tiles", climate.tiles, (tiles) => {
    $("tiles").replaceChildren(...tiles.map((tile) => {
      const node = el("div", "tile " + (tile.off || []).join(" ") + (tile.ago ? " old" : ""));
      node.append(el("div", "name", tile.name), el("div", "degrees", tile.temperature ? tile.temperature + " °C" : "-"));
      for (const [line, className] of [[tile.details, "small"], [tile.ago, "small"], [tile.battery, "small battery"]]) {
        if (line) node.append(el("div", className, line));
      }
      return node;
    }));
  });
  // A ringing alarm is in the banner with its buttons.
  show($("alarm"), climate.ringing ? "" : climate.status.join("\n"));
  show($("tips"), climate.tips.join("\n"));
  once("climateActions", [climate.alarm, climate.muted, climate.ringing], () => {
    const actions = [];
    if (climate.alarm && climate.muted) {
      actions.push(button(capital(setup.unmute), () => press("climate:unmute", "climate-notice")));
    } else if (climate.alarm && !climate.ringing) {
      actions.push(button(setup.mute.label, () => press(setup.mute.data, "climate-notice")));
    }
    $("climate-actions").replaceChildren(...actions);
  });
}

let refreshing = false, failures = 0;
async function refresh(again = true) {
  if (!document.hidden && !refreshing) {
    refreshing = true;
    try {
      const state = await getJSON("/api/state");
      failures = 0;
      online = true;
      live.at = state.at;
      live.key = state.frame;
      live.clock = state.clock;
      live.clockRead = performance.now();
      live.caption = state.caption;
      live.silent = Boolean(state.now.silent);
      drawNow(state.now);
      drawClimate(state.climate);
      drawBanner(state);
      if (!cursor) showLive();
    } catch {
      failures += 1;
      if (failures >= 3) {
        online = false;
        drawBanner(null);
      }
    }
    refreshing = false;
    drawBadge();
  }
  if (again) setTimeout(refresh, 1000);
}

/* The timeline */

const box = $("timeline"), canvas = $("tracks");
const tl = { day: "recent", shown: "recent", data: null, frames: [], changes: [], start: 0, end: 0, highlight: null, pending: null };
const MIN_SPAN = 10 * 60;
const STEPS = [60, 300, 600, 1800, 3600, 7200, 10800, 21600, 43200];
const SPEEDS = [10, 60, 300]; // seconds of the night per second of playing
const IDLE = 5 * 60 * 1000; // a frame left alone this long gives way to the live picture
let L = null; // the rows as last drawn

function layout() {
  const width = box.clientWidth;
  const gutter = width >= 620 ? 104 : 0; // on a phone the readout names what is under the finger
  const rows = [];
  let y = 6;
  const row = (key, height, name) => {
    rows.push({ key, y, height, name });
    y += height + 6;
  };
  row("head", 26, T["chart.head"]);
  row("sleep", 12, T["chart.sleep"]);
  row("motion", 22, T["web.motion"]);
  if (tl.data && tl.data.climate.some((series) => series.points.length)) row("climate", 38, T["web.temperature"]);
  row("frames", 6, T["web.frames"]);
  return { width, gutter, rows, axis: y, height: y + 18 };
}

const plot = () => Math.max(1, L.width - L.gutter);
const xOf = (t) => L.gutter + ((t - tl.start) / (tl.end - tl.start)) * plot();
const tOf = (x) => tl.start + ((x - L.gutter) / plot()) * (tl.end - tl.start);
const rowOf = (key) => L.rows.find((row) => row.key === key);
const known = () => Math.min(tl.data.until, tl.data.now); // nothing is known after now

function lowerBound(list, t) {
  let low = 0, high = list.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (list[middle] < t) low = middle + 1;
    else high = middle;
  }
  return low;
}

function nearest(t) {
  const list = tl.frames;
  if (!list.length) return -1;
  const i = lowerBound(list, t);
  if (i === 0) return 0;
  if (i === list.length) return list.length - 1;
  return t - list[i - 1] <= list[i] - t ? i - 1 : i;
}

// The last of [start, end, ...] spans sorted by start that begins at or before t.
function lastStarted(spans, t) {
  let low = 0, high = spans.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (spans[middle][0] <= t) low = middle + 1;
    else high = middle;
  }
  return spans[low - 1] || null;
}

function spanAt(spans, t) {
  const span = lastStarted(spans, t);
  return span && t < span[1] ? span : null;
}

function minuteAt(t) {
  const minutes = tl.data.minutes;
  const i = Math.floor((t - minutes.start) / 60);
  return i >= 0 && i < minutes.kinds.length ? minutes.kinds[i] : " ";
}

// A thermometer's reading at t: the last one before it, if it is not old.
function readingAt(points, t) {
  const point = lastStarted(points, t);
  return point && t - point[0] <= setup.reading_gap ? point : null;
}

// How far a saved frame may be from a moment and still stand for it, at this zoom.
function reach() {
  return Math.max(90, 1.5 * setup.every, (12 * (tl.end - tl.start)) / plot());
}

function ticks() {
  const perPixel = (tl.end - tl.start) / plot();
  const step = STEPS.find((seconds) => seconds / perPixel >= 70) || STEPS[STEPS.length - 1];
  const list = [];
  for (let t = Math.ceil(tl.start / step) * step; t <= tl.end; t += step) list.push(t);
  return list;
}

function draw() {
  L = layout();
  const ratio = window.devicePixelRatio || 1;
  canvas.style.height = L.height + "px";
  canvas.width = Math.round(L.width * ratio);
  canvas.height = Math.round(L.height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  drawNames();
  if (!tl.data) return;
  const data = tl.data;
  ctx.save();
  ctx.beginPath();
  ctx.rect(L.gutter, 0, plot(), L.height);
  ctx.clip();
  // The ground of each row, as far as there can be data.
  const from = Math.max(L.gutter, xOf(data.since)), to = Math.min(L.width, xOf(known()));
  for (const row of L.rows) {
    ctx.fillStyle = C.ground;
    ctx.fillRect(from, row.y, Math.max(0, to - from), row.height);
  }
  for (const t of ticks()) {
    ctx.fillStyle = t % 86400 === 0 ? C.midnight : C.grid;
    ctx.fillRect(Math.round(xOf(t)), 0, 1, L.axis - 3);
  }
  if (tl.highlight) {
    const a = xOf(tl.highlight[0]), b = xOf(tl.highlight[1]);
    ctx.fillStyle = C.glow;
    ctx.fillRect(a, 0, Math.max(2, b - a), L.axis - 3);
  }
  drawHead(ctx, rowOf("head"));
  drawSleep(ctx, rowOf("sleep"));
  drawMotion(ctx, rowOf("motion"));
  if (rowOf("climate")) drawTemperature(ctx, rowOf("climate"));
  drawFrames(ctx, rowOf("frames"));
  ctx.restore();
  drawAxis(ctx);
  place();
}

function drawNames() {
  const names = $("names");
  names.hidden = !L.gutter;
  if (!L.gutter) return;
  names.replaceChildren(...L.rows.map((row) => {
    const name = el("div", "name", row.name);
    name.style.top = row.y + row.height / 2 + "px";
    return name;
  }));
}

// The sides as /chart draws them; where there is no data at all (the program was not running)
// the row is hatched, unlike the empty crib, which is left empty.
function drawHead(ctx, row) {
  const head = tl.data.head;
  let covered = tl.data.since;
  const hatch = (start, end) => {
    if (end - start < 120 || end < tl.start || start > tl.end) return;
    ctx.save();
    ctx.beginPath();
    ctx.rect(xOf(start), row.y, xOf(end) - xOf(start), row.height);
    ctx.clip();
    ctx.strokeStyle = C.hatch;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = Math.floor(xOf(start) / 6) * 6 - row.height; x < xOf(end) + row.height; x += 6) {
      ctx.moveTo(x, row.y + row.height);
      ctx.lineTo(x + row.height, row.y);
    }
    ctx.stroke();
    ctx.restore();
  };
  for (const [start, end] of head) {
    hatch(covered, start);
    covered = Math.max(covered, end);
  }
  hatch(covered, known());
  // Each pixel column shows the side it has the most of, as the report does per minute: a few
  // seconds of one side in a column of another do not paint over it. The empty crib counts too.
  const x0 = Math.max(L.gutter, Math.floor(xOf(tl.data.since))), x1 = Math.min(L.width, Math.ceil(xOf(known())));
  const columns = Math.max(0, x1 - x0), kinds = HEAD_KINDS.length;
  const sums = new Float32Array(columns * kinds);
  for (const [start, end, side] of head) {
    const k = HEAD_KINDS.indexOf(side);
    if (k < 0 || end <= tl.start || start >= tl.end) continue;
    const a = Math.max(0, xOf(start) - x0), b = Math.min(columns, xOf(end) - x0);
    for (let c = Math.floor(a); c < b; c++) sums[c * kinds + k] += Math.min(b, c + 1) - Math.max(a, c);
  }
  let from = 0, kind = -1;
  const paint = (to) => {
    if (kind >= 0 && SIDES[HEAD_KINDS[kind]]) {
      ctx.fillStyle = SIDES[HEAD_KINDS[kind]];
      ctx.fillRect(x0 + from, row.y, to - from, row.height);
    }
  };
  for (let c = 0; c < columns; c++) {
    let best = -1, most = 0;
    for (let k = 0; k < kinds; k++) {
      if (sums[c * kinds + k] > most) {
        most = sums[c * kinds + k];
        best = k;
      }
    }
    if (best !== kind) {
      paint(c);
      from = c;
      kind = best;
    }
  }
  paint(columns);
}
const HEAD_KINDS = ["left", "right", "center", "unknown", "absent"];

function drawSleep(ctx, row) {
  const sleep = tl.data.sleep;
  const bar = (start, end, fillStyle) => {
    if (end < tl.start || start > tl.end) return;
    const a = xOf(start), b = xOf(end);
    ctx.fillStyle = fillStyle;
    ctx.fillRect(a, row.y, Math.max(1, b - a), row.height);
  };
  for (const [start, end, manual] of sleep.bars) bar(start, end, manual ? C.outside : C.asleep);
  for (const [start, end] of sleep.both) bar(start, end, C.overlap);
}

// A bar a minute, as high as the share of the minute's frames with movement: what sleep is told from.
function drawMotion(ctx, row) {
  const { start, kinds, moving } = tl.data.minutes;
  const first = Math.max(0, Math.floor((tl.start - start) / 60));
  const last = Math.min(kinds.length - 1, Math.ceil((tl.end - start) / 60));
  for (const kind of ["s", "r"]) {
    ctx.fillStyle = kind === "s" ? C.still : C.restless;
    for (let i = first; i <= last; i++) {
      if (kinds[i] !== kind) continue;
      const a = xOf(start + 60 * i), b = xOf(start + 60 * (i + 1));
      const height = Math.max(2, Math.round((row.height * Math.max(0, moving[i])) / 100));
      ctx.fillRect(a, row.y + row.height - height, Math.max(1, b - a - (b - a > 4 ? 1 : 0)), height);
    }
  }
}

function drawTemperature(ctx, row) {
  const series = tl.data.climate;
  let low = Infinity, high = -Infinity;
  for (const one of series) {
    for (const [t, temperature] of one.points) {
      if (t < tl.start - setup.reading_gap || t > tl.end + setup.reading_gap) continue;
      low = Math.min(low, temperature);
      high = Math.max(high, temperature);
    }
  }
  if (low === Infinity) return;
  // The cold limit is drawn when the readings come near it, and what is below it in its colour.
  const colds = [...new Set(series.map((one) => one.cold))].filter((cold) => cold >= low - 1.5 && cold <= high);
  for (const cold of colds) low = Math.min(low, cold);
  if (high - low < 2) {
    const middle = (high + low) / 2;
    low = middle - 1;
    high = middle + 1;
  }
  const y = (temperature) => row.y + row.height - 3 - ((temperature - low) / (high - low)) * (row.height - 6);
  ctx.save();
  ctx.strokeStyle = C.cold;
  ctx.globalAlpha = 0.7;
  ctx.setLineDash([3, 4]);
  ctx.lineWidth = 1;
  for (const cold of colds) {
    ctx.beginPath();
    ctx.moveTo(L.gutter, Math.round(y(cold)) + 0.5);
    ctx.lineTo(L.width, Math.round(y(cold)) + 0.5);
    ctx.stroke();
  }
  ctx.restore();
  const trace = (one) => {
    ctx.beginPath();
    let last = null;
    for (const [t, temperature] of one.points) {
      // A break in the readings is left as a break.
      if (last === null || t - last > setup.reading_gap) ctx.moveTo(xOf(t), y(temperature));
      else ctx.lineTo(xOf(t), y(temperature));
      last = t;
    }
    ctx.stroke();
  };
  ctx.lineWidth = 1.6;
  ctx.lineJoin = "round";
  series.forEach((one, n) => {
    ctx.strokeStyle = C.lines[n % C.lines.length];
    trace(one);
    if (one.cold >= low) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(L.gutter, y(one.cold), plot(), row.y + row.height - y(one.cold));
      ctx.clip();
      ctx.strokeStyle = C.cold;
      ctx.lineWidth = 2.2;
      trace(one);
      ctx.restore();
    }
  });
}

// Where saved frames are: what can be looked at, and the gaps where there is nothing.
function drawFrames(ctx, row) {
  const columns = new Uint8Array(Math.ceil(L.width) + 2);
  const list = tl.frames;
  for (let i = lowerBound(list, tl.start); i < list.length && list[i] <= tl.end; i++) {
    columns[Math.max(0, Math.floor(xOf(list[i])))] = 1;
  }
  ctx.fillStyle = C.frames;
  let run = -1;
  for (let x = 0; x < columns.length; x++) {
    if (columns[x]) {
      if (run < 0) run = x;
    } else if (run >= 0) {
      ctx.fillRect(run, row.y, x - run, row.height);
      run = -1;
    }
  }
}

function drawAxis(ctx) {
  ctx.font = "11.5px " + getComputedStyle(document.body).fontFamily;
  ctx.textBaseline = "top";
  ctx.textAlign = "center";
  ctx.fillStyle = C.label;
  for (const t of ticks()) {
    const label = t % 86400 === 0 ? dayName(t) : clock(t);
    const half = ctx.measureText(label).width / 2;
    const x = Math.min(L.width - half, Math.max(L.gutter + half, xOf(t)));
    ctx.fillText(label, x, L.axis + 3);
  }
}

// The playhead and the hover line are elements over the canvas: they move without a redraw.
function place() {
  const head = $("playhead");
  if (tl.data) {
    const at = cursor ? cursor.t : known();
    const segment = spanAt(tl.data.head, at);
    box.setAttribute("aria-valuemin", tl.data.since);
    box.setAttribute("aria-valuemax", known());
    box.setAttribute("aria-valuenow", at);
    box.setAttribute("aria-valuetext", cursor ? clock(at, true) + (segment ? ", " + segment[3] : "") : T["web.live"]);
  }
  if (!L || !cursor || cursor.t < tl.start || cursor.t > tl.end) {
    head.hidden = true;
    return;
  }
  const x = xOf(cursor.t);
  head.hidden = false;
  head.style.transform = "translateX(" + x + "px)";
  head.style.height = L.axis + 16 + "px";
  const label = $("playhead-time");
  label.textContent = clock(cursor.t, true);
  // The time under the line, kept inside the timeline at its edges.
  const half = label.offsetWidth / 2;
  label.style.transform = "translateX(" + (Math.min(L.width - half, Math.max(L.gutter + half, x)) - x - half) + "px)";
}

function hoverAt(clientX) {
  const line = $("hover");
  if (clientX === null || !tl.data || !L) {
    line.hidden = true;
    readoutAt(null);
    return;
  }
  const x = clientX - box.getBoundingClientRect().left;
  if (x < L.gutter || x > L.width) {
    line.hidden = true;
    readoutAt(null);
    return;
  }
  line.hidden = false;
  line.style.transform = "translateX(" + x + "px)";
  line.style.height = L.axis + "px";
  readoutAt(tOf(x));
}

// What the rows say at a moment: under the pointer, or at the frame shown.
function readoutAt(t) {
  const node = $("readout");
  const at = t !== null ? t : cursor ? cursor.t : null;
  const item = (fillStyle, label, className) => {
    const span = el("span", "item");
    span.append(swatch(fillStyle, className), label);
    return span;
  };
  if (at === null || !tl.data || at > tl.data.now) {
    node.replaceChildren(...legendLines(item));
    return;
  }
  const items = [el("strong", "time", clock(at, t === null))];
  const head = spanAt(tl.data.head, at);
  if (head) items.push(item(SIDES[head[2]], head[3], SIDES[head[2]] ? "" : "hollow"));
  const sleep = tl.data.sleep.list.find((period) => period.start <= at && at < period.end);
  if (sleep) items.push(item(sleep.manual ? C.outside : C.asleep, T["chart.sleep"] + " " + sleep.text));
  else if (head && head[2] !== "absent") items.push(item(null, T["web.awake"], "hollow"));
  const kind = minuteAt(at);
  if (kind === "s" || kind === "r") items.push(item(kind === "s" ? C.still : C.restless, T[kind === "s" ? "web.still" : "web.restless"]));
  tl.data.climate.forEach((series, n) => {
    const reading = readingAt(series.points, at);
    if (reading) items.push(item(C.lines[n % C.lines.length], series.name + " " + reading[1].toFixed(1) + " °C"));
  });
  node.replaceChildren(...items);
}

// While nothing is picked, the readout says what the colours are.
function legendLines(item) {
  if (!tl.data) return [];
  const line = (...items) => {
    const node = el("div", "line key");
    node.append(...items);
    return node;
  };
  const sides = ["left", "right", "center", "unknown"].map((side) => item(SIDES[side], setup.sides[side]));
  const lines = [line(...sides),
    line(item(C.asleep, T["web.asleep_crib"]), item(C.outside, T["web.asleep_outside"]),
      item(C.still, T["web.still"]), item(C.restless, T["web.restless"]))];
  if (tl.data.climate.length) {
    lines.push(line(...tl.data.climate.map((series, n) => item(C.lines[n % C.lines.length], series.name))));
  }
  return lines;
}

/* Going back: a moment on the timeline, a frame or a change back or forth, playing */

// The saved frame nearest to t, if one is near enough to stand for it.
function seek(t, size) {
  if (!tl.data) return;
  stop(false);
  t = Math.min(t, tl.data.now);
  const i = nearest(t);
  if (i >= 0 && Math.abs(tl.frames[i] - t) <= reach()) point({ t: tl.frames[i], i }, size);
  else point({ t: Math.round(t), i: -1 }, size);
}

function point(next, size) {
  if (!cursor) generation++; // a live picture still loading is not put over it
  if (!cursor || cursor.t !== next.t) about = null;
  cursor = next;
  if (cursor.i >= 0) {
    want(savedURL(cursor.t, size));
    loadCaption(cursor.t);
  } else {
    wanted = null;
    about = null;
    $("caption").textContent = "";
    if (!tl.frames.length) blank(T[setup.every ? "web.no_frames_here" : "web.no_frames"]);
    else {
      // The nearest frames before and after.
      const after = lowerBound(tl.frames, cursor.t);
      const near = [after - 1, after].filter((i) => i >= 0 && i < tl.frames.length).map((i) => {
        const at = tl.frames[i];
        return button(fill(T["web.frame_at"], { time: clock(at) }), () => goTo(at));
      });
      blank(fill(T["web.no_frame_near"], { time: clock(cursor.t) }), near);
    }
  }
  drawBadge();
  drawTransport();
  place();
  readoutAt(null);
}

// The full picture once the finger stops.
function settle() {
  if (cursor && cursor.i >= 0) {
    want(savedURL(cursor.t, "full"));
    loadCaption(cursor.t);
  }
}

function goLive() {
  stop(false);
  if (cursor) {
    cursor = null;
    generation++;
  }
  empty.hidden = true;
  showLive();
  drawBadge();
  drawTransport();
  place();
  readoutAt(null);
  if (tl.data && !reachesNow()) loadTimeline("recent");
  else if (tl.data && tl.end < tl.data.now && tl.data.now <= tl.data.until) view(tl.data.now - (tl.end - tl.start), tl.end - tl.start);
}

// After a while away: the live picture, and a range that reaches now.
function backToNow() {
  if (cursor) goLive();
  else if (tl.data && !reachesNow()) loadTimeline("recent");
}

// The range holds now: going past its last frame is going live.
const reachesNow = () => tl.data && tl.data.now <= tl.data.until;

function step(n, size = "full") {
  const list = tl.frames;
  if (!tl.data) return;
  stop(false);
  if (!list.length) {
    if (!cursor && n > 0) return;
    const t = (cursor ? cursor.t : known()) + 60 * n;
    if (t > known() && reachesNow()) goLive();
    else {
      point({ t: Math.max(tl.data.since, Math.min(known(), t)), i: -1 }, size);
      reveal(cursor.t);
    }
    return;
  }
  let i;
  if (!cursor) {
    if (n > 0) return;
    i = list.length + n; // from live: the last saved frames
  } else {
    const from = cursor.i >= 0 ? cursor.i : lowerBound(list, cursor.t) - (n > 0 ? 1 : 0);
    i = from + n;
  }
  if (i >= list.length && reachesNow()) {
    goLive();
    return;
  }
  i = Math.max(0, Math.min(list.length - 1, i));
  point({ t: list[i], i }, size);
  reveal(list[i]);
}

// A minute back or forth: the first frame past it.
function jump(seconds) {
  const list = tl.frames;
  if (!list.length) return;
  const from = cursor ? cursor.t : live.at !== null ? live.at : list[list.length - 1];
  const target = from + seconds;
  let i = seconds > 0 ? lowerBound(list, target) : lowerBound(list, target + 1) - 1;
  if (i >= list.length) return step(1);
  i = Math.max(0, i);
  stop(false);
  point({ t: list[i], i }, "full");
  reveal(list[i]);
}

// Where the night changed: the head turned or left the crib, sleep began or ended.
function findChanges(data) {
  const moments = new Set();
  data.head.forEach(([start, , side], i) => { if (i && side !== data.head[i - 1][2]) moments.add(start); });
  for (const period of data.sleep.list) {
    if (!period.cut_start) moments.add(period.start);
    if (!period.cut_end) moments.add(period.end);
  }
  return [...moments].filter((t) => t > data.since && t <= Math.min(data.until, data.now)).sort((a, b) => a - b);
}

// The next or the previous change, and the first frame after it: the turn itself, the waking up.
function stepChange(direction) {
  if (!tl.data) return;
  const list = tl.changes;
  const from = cursor ? cursor.t : live.at !== null ? live.at : tl.data.now;
  const margin = Math.max(15, 1.5 * setup.every); // the frame shown after a change stands for it
  const target = direction > 0 ? list[lowerBound(list, from + 1)] : list[lowerBound(list, from - margin) - 1];
  if (target === undefined) {
    if (direction > 0 && cursor && reachesNow()) goLive();
    return;
  }
  stop(false);
  const i = lowerBound(tl.frames, target);
  if (i < tl.frames.length && tl.frames[i] - target <= reach()) point({ t: tl.frames[i], i }, "full");
  else point({ t: target, i: -1 }, "full");
  reveal(cursor.t);
}

let speed = Math.min(SPEEDS.length - 1, Math.max(0, Number(localStorage.getItem("speed") ?? 1) || 0));
let playing = false, playAt = 0, lastTick = 0;

function play() {
  const list = tl.frames;
  if (!cursor || !list.length) return;
  if (cursor.t >= list[list.length - 1]) return;
  playing = true;
  playAt = cursor.t;
  lastTick = performance.now();
  drawTransport();
  requestAnimationFrame(tick);
}

function stop(settled = true) {
  if (!playing) return;
  playing = false;
  touched = performance.now();
  drawTransport();
  if (settled) settle();
}

// The night goes by at the chosen speed; frames the server has not drawn in time are skipped,
// so the picture keeps up with the clock, and the line is always at the frame shown.
function tick(now) {
  if (!playing) return;
  const list = tl.frames;
  playAt += ((now - lastTick) / 1000) * SPEEDS[speed];
  lastTick = now;
  let i = Math.max(0, lowerBound(list, playAt + 0.001) - 1);
  // Hours without frames are not waited through: half a second, then the next frame.
  if (i + 1 < list.length && list[i + 1] - list[i] > Math.max(60, 3 * setup.every) && playAt - list[i] > SPEEDS[speed] / 2) {
    i += 1;
    playAt = list[i];
  }
  if (i >= list.length - 1) {
    // The end: live again if the range reaches now, else the last frame.
    playing = false;
    touched = performance.now();
    if (reachesNow()) goLive();
    else {
      point({ t: list[list.length - 1], i: list.length - 1 }, "full");
      reveal(list[list.length - 1]);
    }
    return;
  }
  if (cursor && i !== cursor.i && !busy()) {
    cursor = { t: list[i], i };
    want(savedURL(cursor.t, SPEEDS[speed] > 10 ? "small" : "full"));
    loadCaption(cursor.t);
    drawBadge();
    reveal(cursor.t);
    place();
    readoutAt(null);
  }
  requestAnimationFrame(tick);
}

function drawTransport() {
  const has = tl.frames.length > 0;
  $("prev").disabled = !tl.data || (cursor !== null && cursor.i === 0);
  $("next").disabled = !cursor;
  $("prev-change").disabled = !tl.changes.length;
  $("next-change").disabled = !cursor;
  const playButton = $("play");
  playButton.disabled = !cursor;
  playButton.hidden = !has;
  playButton.innerHTML = playing ? ICONS.pause : ICONS.play;
  playButton.title = T[playing ? "web.pause" : "web.play"];
  playButton.setAttribute("aria-label", playButton.title);
  playButton.classList.toggle("on", playing);
  $("speed").textContent = "x" + SPEEDS[speed];
  $("speed").hidden = !has;
  $("live").hidden = !cursor;
}

/* The part of the range shown: zoom and pan */

function view(start, span) {
  if (!tl.data) return;
  const full = tl.data.until - tl.data.since;
  span = Math.min(full, Math.max(MIN_SPAN, span));
  start = Math.min(tl.data.until - span, Math.max(tl.data.since, start));
  tl.start = start;
  tl.end = start + span;
  draw();
}

// The moment stays where it is on the screen while the span around it changes.
function zoom(factor, anchor, x) {
  if (!tl.data || !L) return;
  const full = tl.data.until - tl.data.since;
  const span = Math.min(full, Math.max(MIN_SPAN, (tl.end - tl.start) * factor));
  view(anchor - ((x - L.gutter) / plot()) * span, span);
}

function zoomButton(factor) {
  if (!tl.data || !L) return;
  let anchor = cursor ? cursor.t : Math.min(tl.data.now, tl.end);
  if (anchor < tl.start || anchor > tl.end) anchor = (tl.start + tl.end) / 2;
  zoom(factor, anchor, xOf(anchor));
}

// Keeps the frame shown in sight as it moves on: the timeline turns a page.
function reveal(t) {
  if (!tl.data || (t >= tl.start && t <= tl.end)) return;
  const span = tl.end - tl.start;
  view(t > tl.end ? t - span * 0.1 : t - span * 0.9, span);
}

/* The timeline under a finger or a mouse */

const pointers = new Map();
let drag = null, pinch = null;

function scrub(clientX, size) {
  const x = Math.min(L.width, Math.max(L.gutter, clientX - box.getBoundingClientRect().left));
  seek(tOf(x), size);
}

box.addEventListener("pointerdown", (event) => {
  if (!tl.data || !L || (event.pointerType === "mouse" && event.button !== 0)) return;
  pointers.set(event.pointerId, { x: event.clientX });
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const middle = (a.x + b.x) / 2 - box.getBoundingClientRect().left;
    pinch = { distance: Math.max(24, Math.abs(a.x - b.x)), span: tl.end - tl.start, t: tOf(middle) };
    drag = null;
    return;
  }
  if (pointers.size > 2) return;
  // A mouse goes back at once; a finger first has to move sideways, as up and down scrolls the page.
  drag = { id: event.pointerId, x: event.clientX, y: event.clientY, moving: event.pointerType === "mouse" };
  if (drag.moving) {
    box.setPointerCapture(event.pointerId);
    hoverAt(null);
    scrub(event.clientX, "small");
  }
});

box.addEventListener("pointermove", (event) => {
  const touch = pointers.get(event.pointerId);
  if (touch) touch.x = event.clientX;
  if (pinch) {
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const middle = (a.x + b.x) / 2 - box.getBoundingClientRect().left;
      const full = tl.data.until - tl.data.since;
      const span = Math.min(full, Math.max(MIN_SPAN, (pinch.span * pinch.distance) / Math.max(24, Math.abs(a.x - b.x))));
      view(pinch.t - ((middle - L.gutter) / plot()) * span, span);
    }
    return;
  }
  if (drag && drag.id === event.pointerId) {
    if (!drag.moving) {
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      if (Math.abs(dy) > 10 && Math.abs(dy) > Math.abs(dx)) {
        drag = null;
        return;
      }
      if (Math.abs(dx) < 8) return;
      drag.moving = true;
      box.setPointerCapture(event.pointerId);
    }
    scrub(event.clientX, "small");
    return;
  }
  if (event.pointerType === "mouse") hoverAt(event.clientX);
});

function release(event) {
  pointers.delete(event.pointerId);
  if (pinch) {
    if (!pointers.size) pinch = null;
    return;
  }
  if (!drag || drag.id !== event.pointerId) return;
  if (event.type === "pointerup") {
    const x = event.clientX - box.getBoundingClientRect().left;
    if (reachesNow() && x >= xOf(known()) - 8) goLive(); // let go at now: the live picture
    else if (drag.moving) settle();
    else scrub(event.clientX, "full"); // a tap
  }
  drag = null;
}
box.addEventListener("pointerup", release);
box.addEventListener("pointercancel", release);
box.addEventListener("pointerleave", (event) => {
  if (event.pointerType === "mouse" && !drag) hoverAt(null);
});
let pointerType = "mouse";
box.addEventListener("pointerdown", (event) => { pointerType = event.pointerType; }, { capture: true });
box.addEventListener("dblclick", (event) => {
  if (!L || pointerType !== "mouse") return; // two quick taps of a finger are two taps
  const x = Math.max(L.gutter, event.clientX - box.getBoundingClientRect().left);
  zoom(1 / 4, tOf(x), x);
});

// A pinch on a trackpad or ctrl and the wheel zoom; a sideways swipe or shift and the wheel pan.
box.addEventListener("wheel", (event) => {
  if (!tl.data || !L) return;
  const scale = event.deltaMode === 1 ? 16 : 1;
  const x = Math.max(L.gutter, event.clientX - box.getBoundingClientRect().left);
  if (event.ctrlKey || event.metaKey) {
    event.preventDefault();
    zoom(Math.exp(event.deltaY * scale * 0.01), tOf(x), x);
  } else if (Math.abs(event.deltaX) > Math.abs(event.deltaY) || event.shiftKey) {
    event.preventDefault();
    const pixels = (event.deltaX || event.deltaY) * scale;
    view(tl.start + (pixels * (tl.end - tl.start)) / plot(), tl.end - tl.start);
  }
}, { passive: false });

// The picture itself: a finger drawn across it goes frame by frame, later to the left as in a
// photo album.
let swipe = null;
viewer.addEventListener("pointerdown", (event) => {
  if (!tl.frames.length || (event.pointerType === "mouse" && event.button !== 0)) return;
  swipe = { id: event.pointerId, x: event.clientX, y: event.clientY, steps: 0, moving: false };
});
viewer.addEventListener("pointermove", (event) => {
  if (!swipe || swipe.id !== event.pointerId) return;
  const dx = event.clientX - swipe.x, dy = event.clientY - swipe.y;
  if (!swipe.moving) {
    if (Math.abs(dy) > 12 && Math.abs(dy) > Math.abs(dx)) {
      swipe = null;
      return;
    }
    if (Math.abs(dx) < 12) return;
    swipe.moving = true;
    viewer.setPointerCapture(event.pointerId);
  }
  const steps = Math.trunc(-dx / 22);
  if (steps !== swipe.steps) {
    step(steps - swipe.steps, "small");
    swipe.steps = steps;
  }
});
for (const type of ["pointerup", "pointercancel"]) {
  viewer.addEventListener(type, (event) => {
    if (swipe && swipe.id === event.pointerId && swipe.moving) settle();
    swipe = null;
  });
}

// A step button held down keeps stepping. A mouse steps on the press; a finger on the tap, as a
// finger put down on the button may be starting to scroll the page.
function holdable(node, action) {
  let timer = null, stepped = false, held = false;
  const again = (delay) => {
    timer = setTimeout(() => {
      held = true;
      action("small");
      again(110);
    }, delay);
  };
  node.addEventListener("pointerdown", (event) => {
    if (event.button > 0 || node.disabled) return;
    held = false;
    stepped = event.pointerType === "mouse";
    if (stepped) action("full");
    again(450);
  });
  const end = () => {
    clearTimeout(timer);
    timer = null;
    if (held) settle();
  };
  node.addEventListener("pointerup", end);
  node.addEventListener("pointerleave", end);
  node.addEventListener("pointercancel", () => {
    end();
    stepped = held = false;
  });
  node.addEventListener("keydown", () => { stepped = held = false; });
  // The tap, or Enter or Space on the focused button; after a press or a hold it has stepped already.
  node.addEventListener("click", () => {
    if (!stepped && !held) action("full");
    stepped = held = false;
  });
}

// Keys by their place on the keyboard, so they work with any layout; + and - by what they type,
// as keyboards have them in different places.
document.addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.ctrlKey || event.metaKey) return;
  const target = event.target;
  if (target.closest && target.closest("input, textarea, select")) return;
  const onButton = target.closest && target.closest("button, summary, a");
  if (event.key === "+" || event.key === "=" || event.key === "-") {
    zoomButton(event.key === "-" ? 4 : 1 / 4);
    return;
  }
  switch (event.code) {
    case "ArrowLeft":
    case "ArrowRight": {
      const forward = event.code === "ArrowRight";
      if (event.altKey) stepChange(forward ? 1 : -1);
      else if (event.shiftKey) jump(forward ? 60 : -60);
      else step(forward ? 1 : -1);
      event.preventDefault();
      break;
    }
    case "BracketLeft":
    case "BracketRight":
      stepChange(event.code === "BracketRight" ? 1 : -1);
      break;
    case "Space":
      if (onButton) return;
      if (playing) stop();
      else play();
      event.preventDefault();
      break;
    case "Escape":
    case "KeyL":
    case "End":
      if (cursor) goLive();
      break;
    case "Home":
      if (tl.data) {
        seek(tl.data.since, "full");
        if (cursor) reveal(cursor.t);
        event.preventDefault();
      }
      break;
    case "Digit0":
      if (tl.data) view(tl.data.since, tl.data.until - tl.data.since);
      break;
    case "KeyP":
      marked.checked = !marked.checked;
      marked.onchange();
      break;
  }
});

/* The range: the last 24 hours or a day */

let asking = 0, timelineTimer = null;
async function loadTimeline(day) {
  const changed = day !== tl.shown || !tl.data;
  // Another range shows the same time of day, so one night can be held against another.
  const keep = changed && cursor ? cursor.t : null;
  tl.day = day;
  const ask = ++asking;
  box.classList.add("busy");
  let data;
  try {
    data = await getJSON("/api/timeline?day=" + encodeURIComponent(day));
  } catch {
    // The range shown stays, with its tab, and is asked for again in a minute.
    if (ask !== asking) return;
    box.classList.remove("busy");
    tl.day = tl.shown;
    tl.pending = null;
    if (tl.data) drawRanges();
    clearTimeout(timelineTimer);
    if (!tl.data || tl.data.now < tl.data.until + 60) timelineTimer = setTimeout(() => loadTimeline(tl.day), 60000);
    return;
  }
  if (ask !== asking) return; // another range was asked for meanwhile
  box.classList.remove("busy");
  const before = tl.data;
  const span = changed ? data.until - data.since : tl.end - tl.start;
  // A view that reached the end follows it as the last 24 hours move on.
  const following = changed || tl.end >= Math.min(before.until, before.now) - 1;
  tl.data = data;
  tl.shown = day;
  tl.frames = [];
  if (data.frames.first !== null) {
    let t = data.frames.first;
    tl.frames.push(t);
    for (const gap of data.frames.steps) tl.frames.push((t += gap));
  }
  tl.changes = findChanges(data);
  tl.start = following ? Math.min(data.until, Math.max(data.now, data.since + span)) - span : tl.start;
  tl.end = tl.start + span;
  view(tl.start, span);
  let target = tl.pending;
  tl.pending = null;
  if (target === null && keep !== null) {
    target = data.since - (data.since % 86400) + (keep % 86400);
    if (target < data.since) target += 86400;
  }
  if (target !== null) {
    if (target >= data.since && target <= known()) {
      seek(target, "full");
      reveal(cursor.t);
    } else goLive();
  } else if (cursor) {
    if (cursor.t < data.since || cursor.t > data.until) goLive();
    else if (cursor.i >= 0) {
      const i = lowerBound(tl.frames, cursor.t);
      cursor.i = tl.frames[i] === cursor.t ? i : -1;
    }
  }
  drawReview();
  drawRanges();
  drawTransport();
  // Left and right per day: when another range is shown, and every few minutes as the day goes on.
  if (changed || daysFor !== day || performance.now() - daysAt > 120000) loadDays(day);
  place();
  readoutAt(null);
  let line = data.empty || "";
  if (!tl.frames.length) line += (line ? "\n" : "") + T[setup.every ? "web.no_frames_here" : "web.no_frames"];
  show($("timeline-note"), line);
  clearTimeout(timelineTimer);
  if (data.now < data.until + 60) timelineTimer = setTimeout(() => loadTimeline(tl.day), 60000);
}

// A sleep or a nap from the lists: on one column the picture is far above them, so it is brought up.
function fromList(t) {
  goTo(t);
  if (window.matchMedia("(max-width: 1080px)").matches) $("viewer-block").scrollIntoView({ block: "start" });
}

// A moment anywhere: in the range shown, or in the day that holds it.
function goTo(t) {
  if (tl.data && t >= tl.data.since && t <= known()) {
    seek(t, "full");
    if (cursor) reveal(cursor.t);
    return;
  }
  tl.pending = t;
  loadTimeline(live.clock !== null && live.clock - t < 86400 ? "recent" : reportDay(t));
}

function drawRanges() {
  const data = tl.data;
  $("tabs").replaceChildren(...data.tabs.map((tab) =>
    button(tab.label, () => loadTimeline(tab.day), "tab" + (tab.day === tl.day ? " active" : ""))));
  const pick = $("pick-day");
  pick.max = reportDay(data.now);
  pick.value = /^\d/.test(tl.day) ? tl.day : "";
}
$("pick-day").onchange = (event) => {
  if (event.target.value) loadTimeline(event.target.value);
};

/* What the range adds up to: the head per side, the days, the sleep */

function drawReview() {
  const data = tl.data;
  $("head-title").textContent = data.title;
  const shares = data.bar.filter((part) => part.share > 0);
  $("shares").hidden = !shares.length;
  $("shares").replaceChildren(...shares.map((part) => {
    const node = el("i");
    node.style.background = SIDES[part.side];
    node.style.flexGrow = part.share;
    return node;
  }));
  $("legend").replaceChildren(...data.legend.map((item) => {
    const line = el("li");
    line.append(swatch(SIDES[item.side]), item.text);
    return line;
  }));
  $("sleep-title").textContent = capital(T["chart.sleep"]);
  show($("sleep-total"), data.sleep.total);
  $("sleeps").replaceChildren(...data.sleep.list.map((period) => {
    const line = el("li");
    const go = button(null, () => fromList(Math.max(period.start, data.since)), period.manual ? "outside" : "");
    go.append(swatch(period.manual ? C.outside : C.asleep), period.text);
    go.onmouseenter = go.onfocus = () => {
      tl.highlight = [period.start, period.end];
      draw();
    };
    go.onmouseleave = go.onblur = () => {
      tl.highlight = null;
      draw();
    };
    line.append(go);
    return line;
  }));
}

let daysAsked = 0, daysFor = null, daysAt = 0;
async function loadDays(day) {
  const ask = ++daysAsked;
  try {
    const result = await getJSON("/api/days?day=" + encodeURIComponent(day));
    if (ask !== daysAsked) return;
    daysFor = day;
    daysAt = performance.now();
    drawDays(result.days);
  } catch {}
}

function drawDays(days) {
  $("days-title").textContent = capital(fill(T["chart.days"], { left: setup.sides.left, right: setup.sides.right }));
  const most = Math.max(1, ...days.map((day) => Math.max(day.left, day.right)));
  $("days").replaceChildren(...days.map((day) => {
    const row = button(null, () => loadTimeline(day.day), "day" + (day.day === tl.day ? " active" : ""));
    const left = el("span", "bar left"), right = el("span", "bar right");
    left.append(el("i"));
    right.append(el("i"));
    left.firstChild.style.width = (100 * day.left) / most + "%";
    right.firstChild.style.width = (100 * day.right) / most + "%";
    row.append(el("span", "amount", day.left_text), left, el("span", "label", day.label), right, el("span", "amount", day.right_text));
    return row;
  }));
}

/* Sleep outside the crib */

// Now by the program's clock, which the times typed in are read by, whatever the browser's is.
const clockNow = () => live.clock !== null
  ? clock(live.clock + Math.floor((performance.now() - live.clockRead) / 1000))
  : pad(new Date().getHours()) + ":" + pad(new Date().getMinutes());
const digits = (value) => value.replace(":", "");

// "To" is now until it is changed by hand.
const addTo = $("add-to");
let toTouched = false;
addTo.oninput = () => { toTouched = true; };
setInterval(() => { if (!toTouched) addTo.value = clockNow(); }, 10000);
addTo.value = clockNow();

$("add-form").onsubmit = (event) => {
  event.preventDefault();
  const from = $("add-from").value, to = addTo.value;
  if (!from || !to) return;
  command("/nap " + from + "-" + to, "naps-notice");
  $("add-from").value = "";
  toTouched = false;
  addTo.value = clockNow();
};

// A delete button asks once more on the first press, as a mistaken tap on a phone is easy.
function deleteButton(data, where) {
  const node = button(T["nap.btn.delete"]);
  let timer = null;
  node.onclick = () => {
    if (timer) {
      clearTimeout(timer);
      press(data, where);
      return;
    }
    node.textContent = T["web.sure"];
    node.classList.add("sure");
    timer = setTimeout(() => {
      timer = null;
      node.textContent = T["nap.btn.delete"];
      node.classList.remove("sure");
    }, 4000);
  };
  return node;
}

let editing = false;
function editRow(item, entry) {
  editing = true;
  const from = el("input"), to = el("input");
  from.type = to.type = "time";
  from.value = entry.start;
  to.value = entry.end;
  const form = el("div", "times");
  form.append(el("span", null, T["web.from"]), from, el("span", null, T["web.to"]), to,
    button(T["web.save"], () => {
      if (!from.value || !to.value) return;
      editing = false;
      press("nap:span:" + entry.id + ":" + digits(from.value) + ":" + digits(to.value), "naps-notice");
    }, "primary"),
    button(T["web.cancel"], () => {
      editing = false;
      drawn.naps = null;
      loadNaps();
    }));
  item.replaceChildren(form);
}

function drawNaps(entries) {
  const open = entries.find((entry) => entry.open);
  $("open-nap").hidden = !open;
  $("fell-asleep").hidden = Boolean(open);
  if (open) {
    $("open-nap-text").textContent = open.text;
    $("open-nap-actions").replaceChildren(
      button(T["nap.btn.wake"], () => press("nap:wake:" + open.id, "naps-notice"), "primary"),
      deleteButton("nap:del:" + open.id, "naps-notice"));
  }
  const items = entries.filter((entry) => !entry.open).map((entry) => {
    const item = el("li");
    const buttons = el("div", "buttons");
    buttons.append(button(T["nap.btn.change"], () => editRow(item, entry)), deleteButton("nap:del:" + entry.id, "naps-notice"));
    // The text finds the nap on the timeline.
    item.append(button(entry.text, () => fromList(entry.started), "find"), buttons);
    return item;
  });
  if (!entries.length) items.push(el("li", "dim", T["web.naps_empty"]));
  $("nap-list").replaceChildren(...items);
}

async function loadNaps() {
  if (editing || document.hidden) return;
  try {
    const naps = await getJSON("/api/naps");
    once("naps", naps.entries, drawNaps);
  } catch {}
}

/* Coming back to the page */

// An old frame left on screen is easy to take for now: after a while away, or a while untouched,
// the page is live again.
let hiddenSince = 0, touched = performance.now();
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    hiddenSince = performance.now();
    stop();
    return;
  }
  if (performance.now() - hiddenSince > 60000) backToNow();
  refresh(false);
  loadNaps();
  if (tl.data && tl.data.now < tl.data.until + 60) loadTimeline(tl.day);
});
for (const type of ["pointerdown", "keydown", "wheel"]) {
  document.addEventListener(type, () => { touched = performance.now(); }, { capture: true, passive: true });
}
setInterval(() => {
  if (!playing && performance.now() - touched > IDLE) backToNow();
}, 15000);

let drawnWidth = 0;
new ResizeObserver(() => {
  if (box.clientWidth !== drawnWidth) {
    drawnWidth = box.clientWidth;
    if (tl.data) draw();
  }
}).observe(box);

// On a phone the speed and the detected points go to the row under the timeline: the way back to
// now fits the thumb's row, and the bar under the picture stays one line, live or not.
const narrow = window.matchMedia("(max-width: 600px)");
const points = document.querySelector(".points");
function arrange() {
  if (narrow.matches) {
    $("zoom-out").before($("speed"));
    document.querySelector(".ranges").append(points);
  } else {
    $("next-change").after($("speed"));
    document.querySelector(".picture-bar").append(points);
  }
}
narrow.addEventListener("change", arrange);
arrange();

/* Words that do not change */

$("marked-label").textContent = T["web.marked"];
$("climate-title").textContent = T["web.climate"];
$("naps-title").textContent = T["web.naps"];
$("fell-asleep").textContent = T["nap.btn.sleep"];
$("fell-asleep").onclick = () => press("nap:sleep", "naps-notice");
$("add-title").textContent = T["web.naps_add"];
$("quick-label").textContent = T["web.naps_just"];
$("quick").replaceChildren(...setup.quick.map((quick) => button(quick.label, () => press(quick.data, "naps-notice"))));
$("time-label").textContent = T["web.naps_time"];
$("from-label").textContent = T["web.from"];
$("to-label").textContent = T["web.to"];
$("add-button").textContent = T["web.add"];
for (const [id, key, icon] of [
  ["prev-change", "web.prev_change", "back"], ["prev", "web.prev", "prev"], ["next", "web.next", "next"],
  ["next-change", "web.next_change", "forward"], ["zoom-out", "web.zoom_out", "out"], ["zoom-in", "web.zoom_in", "in"],
]) {
  $(id).innerHTML = ICONS[icon];
  $(id).title = T[key];
  $(id).setAttribute("aria-label", T[key]);
}
$("speed").title = T["web.speed"];
$("pick-day").title = T["web.pick_day"];
$("pick-day").setAttribute("aria-label", T["web.pick_day"]);
$("live").replaceChildren(el("span", "dot"), T["web.live"]);
$("timeline").setAttribute("aria-label", T["web.hint"]);
$("keys").textContent = T["web.keys"];
$("now-tag").textContent = T["web.live"];

holdable($("prev"), (size) => step(-1, size));
holdable($("next"), (size) => step(1, size));
$("prev-change").onclick = () => stepChange(-1);
$("next-change").onclick = () => stepChange(1);
$("play").onclick = () => (playing ? stop() : play());
$("live").onclick = goLive;
$("speed").onclick = () => {
  speed = (speed + 1) % SPEEDS.length;
  localStorage.setItem("speed", String(speed));
  drawTransport();
};
$("zoom-in").onclick = () => zoomButton(1 / 4);
$("zoom-out").onclick = () => zoomButton(4);

drawTransport();
drawBadge();
readoutAt(null);
refresh();
loadNaps();
loadTimeline("recent");
setInterval(loadNaps, 20000);
