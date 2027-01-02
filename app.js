/* Windcast: static front end. Reads data/ written by web/pipeline (see web/README.md).
   The models give the wind every 6 h; the page interpolates it to every hour (u and v linearly in
   time), which keeps the held-out skill (web/README.md). */
(() => {
"use strict";
const $ = id => document.getElementById(id);
const DATA = "data/";
const VIEWS = ["table", "graph", "map"];
const tz = "Europe/Oslo";
const fmtDay = new Intl.DateTimeFormat("en-GB", { timeZone: tz, weekday: "long", day: "numeric", month: "long" });
const fmtHour = new Intl.DateTimeFormat("en-GB", { timeZone: tz, hour: "2-digit", minute: "2-digit" });
const fmtShort = new Intl.DateTimeFormat("en-GB", { timeZone: tz, weekday: "short", hour: "2-digit", minute: "2-digit" });
const fmtDayShort = new Intl.DateTimeFormat("en-GB", { timeZone: tz, weekday: "short", day: "numeric" });
const fmtDate0 = new Intl.DateTimeFormat("en-GB", { timeZone: tz, weekday: "short", day: "numeric", month: "short" });
const fmtDate = { format: d => fmtDate0.format(d).replace(",", "") };                   // "Tue 15 Dec"
const fmtDayNum = new Intl.DateTimeFormat("en-GB", { timeZone: tz, day: "numeric" });
const fmtRun = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
const dayKey = d => new Intl.DateTimeFormat("en-CA", { timeZone: tz }).format(d);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const store = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage unavailable */ } },
};
const getJSON = async p => { const r = await fetch(DATA + p, { cache: "no-cache" }); if (!r.ok) throw new Error(p + ": " + r.status); return r.json(); };
const esc = t => String(t).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmt = v => (v == null || !isFinite(v)) ? "–" : v.toFixed(1);
const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const D2R = Math.PI / 180;

// model order on the page: the best verified first within each input group
const ORDER = ["dual-gno", "ecmwf-sfno", "ecmwf-mlp", "ecmwf-fno"];
const CFG_COLORS = { "dual-gno": "#eb6834", "ecmwf-sfno": "#c0392b", "ecmwf-mlp": "#e67e22", "ecmwf-fno": "#8e44ad" };

const S = { grid: null, verif: null, index: null, F: null, hours: [], times: [], cfg: null, pix: {}, loc: null,
            view: "table", hour: 0, playing: null, verifScope: store.get("wc-verif") || "station",
            obsIdx: new Map(), hist: new Map(), pastDays: 1,                          // the graph shows the past day
            layers: Object.assign({ particles: true, stations: true }, JSON.parse(store.get("wc-layers") || "{}")) };

// arrow pointing where the wind blows to (direction "from" + 180)
function arrowSvg(dir, cls = "arrow", color = "currentColor") {
  if (dir == null || !isFinite(dir)) return "";
  return `<svg class="${cls}" viewBox="-10 -10 20 20" role="img" aria-label="Wind from ${Math.round(dir)}°"><g transform="rotate(${dir + 180})"><path d="M0 -8 L5 4 L0 1.5 L-5 4 Z" fill="${color}"/></g></svg>`;
}

// ---------- time: model leads (6-hourly) -> hours ----------
function bracket(h) {                                   // indices k, k+1 of the model leads around hour h, weight
  const L = S.F.leads;
  let k = 0; while (k < L.length - 2 && L[k + 1] <= h) k++;
  return [k, Math.min(1, Math.max(0, (h - L[k]) / (L[k + 1] - L[k])))];
}
const isStep = h => S.F.leads.includes(h);
function interpAt(s, L, h) {                           // series s at the leads L -> [speed, dir, spread] at hour h
  let k = 0; while (k < L.length - 2 && L[k + 1] <= h) k++;
  const w = Math.min(1, Math.max(0, (h - L[k]) / (L[k + 1] - L[k])));
  const uv = i => { const sp = s.speed[i], d = s.dir[i] * D2R; return [-sp * Math.sin(d), -sp * Math.cos(d)]; };
  const a = uv(k), b = uv(k + 1), u = a[0] + (b[0] - a[0]) * w, v = a[1] + (b[1] - a[1]) * w;
  return [Math.hypot(u, v), (Math.atan2(-u, -v) / D2R + 360) % 360, s.spread ? s.spread[k] + (s.spread[k + 1] - s.spread[k]) * w : null];
}
function hourly(s) {                                    // series at the model leads -> every hour
  if (!s) return s;
  const out = { speed: [], dir: [], spread: s.spread ? [] : null };
  for (const h of S.hours) {
    const [sp, d, sd] = interpAt(s, S.F.leads, h);
    out.speed.push(sp); out.dir.push(d);
    if (s.spread) out.spread.push(sd);
  }
  return out;
}

// ---------- geometry ----------
const POLY = (a, b) => [1, a, b, a * a, a * b, b * b, a * a * a, a * a * b, a * b * b, b * b * b];
const dot = (A, c) => A.reduce((s, v, k) => s + v * c[k], 0);
function latlon(i, j) { const A = POLY(i / S.grid.height, j / S.grid.width); return [dot(A, S.grid.lat_coef), dot(A, S.grid.lon_coef)]; }
function pixelOf(lat, lon) { const A = POLY((lat - 67) / 5, (lon - 20) / 10); return [dot(A, S.grid.i_coef) * S.grid.height, dot(A, S.grid.j_coef) * S.grid.width]; }
function km(a, b) {
  const dl = (b[0] - a[0]) * D2R, dn = (b[1] - a[1]) * D2R;
  const h = Math.sin(dl / 2) ** 2 + Math.cos(a[0] * D2R) * Math.cos(b[0] * D2R) * Math.sin(dn / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.sqrt(h));
}

// ---------- images of a configuration ----------
async function loadImg(src) { const im = new Image(); im.src = src; await im.decode(); return im; }
function readPixels(im) {
  const c = document.createElement("canvas"); c.width = im.naturalWidth; c.height = im.naturalHeight;
  const x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(im, 0, 0);
  return x.getImageData(0, 0, c.width, c.height).data;
}
function loadConfig(cfg) {
  if (S.pix[cfg]) return S.pix[cfg].ready;
  const arr = new Array(S.F.leads.length).fill(null);
  const ready = Promise.all(S.F.leads.map(async (ld, k) => {
    const im = await loadImg(`${DATA}runs/${S.F.run}/${cfg}/lead_${String(ld).padStart(2, "0")}.webp`);
    arr[k] = readPixels(im);
  }));
  S.pix[cfg] = { arr, ready };
  return ready;
}
function cellSeries(cfg, i, j) {                        // at the model leads
  const p = S.pix[cfg] && S.pix[cfg].arr, k = (i * S.grid.width + j) * 4;
  if (!p || p.some(x => !x)) return undefined;         // still loading
  if (p[0][k] === 0) return null;                       // no forecast here
  return { speed: p.map(a => a[k] * 0.2), dir: p.map(a => a[k + 2] / 255 * 360), spread: null };
}

// ---------- location ----------
function stationById(id) { return S.F.stations.find(s => s.id === id); }
function setStation(st, remember = true) {
  S.loc = { kind: "station", id: st.id, i: st.i, j: st.j, name: st.name, far: 0,
            sub: `${st.municipality}, ${st.county} · weather station, ${Math.round(st.masl)} m above sea level` };
  if (remember) store.set("wc-loc", st.id);
  renderAll();
}
function setCell(i, j) {
  const ll = latlon(i, j);
  let best = null, bd = 1e9;
  for (const st of S.F.stations) { const d = km(ll, [st.lat, st.lon]); if (d < bd) { bd = d; best = st; } }
  S.loc = { kind: "cell", i, j, far: bd, name: `${ll[0].toFixed(3)}° N, ${ll[1].toFixed(3)}° E`,
            sub: `1 km cell · nearest station ${best.name}, ${bd.toFixed(0)} km away` };
  renderAll();
}
// ---------- my location (browser geolocation) ----------
function locate() {
  const btn = $("locate"), msg = $("locate-msg");
  const say = t => { msg.textContent = t; msg.hidden = !t; };
  if (!navigator.geolocation) { say("This browser cannot share its location."); return; }
  btn.setAttribute("aria-busy", "true"); say("Finding your location…");
  navigator.geolocation.getCurrentPosition(pos => {
    btn.removeAttribute("aria-busy");
    const { latitude: la, longitude: lo } = pos.coords;
    const [fi, fj] = pixelOf(la, lo), i = Math.round(fi), j = Math.round(fj);
    if (!(i >= 0 && i < S.grid.height && j >= 0 && j < S.grid.width) || la < 64 || la > 72 || lo < 4 || lo > 34) {
      say(`Your location (${la.toFixed(2)}° N, ${lo.toFixed(2)}° E) is outside the forecast area, Northern Norway.`); return;
    }
    say("");
    const st = nearStation(i, j, 2);                    // within about 2 km: the station itself
    if (st) setStation(st); else setCell(i, j);
    if (S.view === "map") drawMap();
  }, err => {
    btn.removeAttribute("aria-busy");
    say(err.code === err.PERMISSION_DENIED ? "Location access was not allowed. Allow it for this site in the browser to use this button."
      : !window.isSecureContext ? "The browser shares the location only on https:// or localhost pages."
      : "Your location could not be found. Try again, or search a station.");
  }, { enableHighAccuracy: false, timeout: 15000, maximumAge: 600000 });
}
function series(cfg = S.cfg) {
  const raw = S.loc.kind === "station" ? (stationById(S.loc.id).fc[cfg] || null) : cellSeries(cfg, S.loc.i, S.loc.j);
  return raw ? hourly(raw) : raw;
}
function addObs(obs) {                                 // station -> hour key -> [speed, dir]
  for (const [id, rows] of Object.entries(obs || {})) {
    let m = S.obsIdx.get(id); if (!m) S.obsIdx.set(id, m = new Map());
    for (const o of rows) m.set(o[0], [o[1], o[2]]);
  }
}
const hourKey = t => new Date(t).toISOString().slice(0, 13);
function obsOf(id, t) { const m = S.obsIdx.get(id); const o = m && m.get(hourKey(t)); return o ? [hourKey(t), o[0], o[1]] : null; }
function obsAt(t) { return S.loc.kind === "station" ? obsOf(S.loc.id, t) : null; }

// ---------- earlier runs (the past days on the graph) ----------
const runTime = r => Date.UTC(+r.slice(0, 4), +r.slice(4, 6) - 1, +r.slice(6, 8), +r.slice(9, 11));
function earlierRuns() {                                // runs before the shown one, newest first
  const t0 = runTime(S.F.run);
  return [...new Set([...(S.index.runs || []), ...(S.index.archive || [])])].filter(r => runTime(r) < t0).sort().reverse();
}
function loadHist(r) {
  if (!S.hist.has(r)) S.hist.set(r, (async () => {
    const F = await getJSON(`runs/${r}/forecast.json`);
    try { addObs((await getJSON(`runs/${r}/obs.json`)).obs); } catch (e) { /* no observations */ }
    return { run: r, init: runTime(r), leads: F.leads, st: new Map(F.stations.map(s => [s.id, s.fc])) };
  })().catch(e => { console.warn(e); return null; }));
  return S.hist.get(r);
}
function pastStart() { return runTime(S.F.run) - S.pastDays * 86400e3; }
function histNeeded() {                                 // the runs that cover the chosen past days
  const out = [], start = pastStart();
  for (const r of earlierRuns()) { out.push(r); if (runTime(r) <= start) break; }
  return S.pastDays > 0 ? out : [];
}
// the past hours: each hour from the newest earlier run that covers it (its shortest lead)
async function pastSeries(cfg, id) {
  const t0 = runTime(S.F.run), start = Math.max(pastStart(), Math.min(t0, ...histNeeded().map(runTime)));
  const H = await Promise.all(histNeeded().map(loadHist));
  const out = { times: [], speed: [], dir: [] };
  for (let t = start; t < t0; t += 3600e3) {
    out.times.push(new Date(t));
    let v = null;
    for (const h of H) {
      if (!h || h.init > t) continue;
      const fc = h.st.get(id), s = fc && fc[cfg], lead = (t - h.init) / 3600e3;
      if (s && lead <= h.leads[h.leads.length - 1]) { v = interpAt(s, h.leads, lead); break; }
    }
    out.speed.push(v ? v[0] : null); out.dir.push(v ? v[1] : null);
  }
  return out;
}

// ---------- rendering ----------
function renderAll() {
  if (!S.loc) return;
  $("loc-name").textContent = S.loc.name; $("loc-sub").textContent = S.loc.sub;
  const warn = $("loc-warn");
  warn.hidden = !(S.loc.far > 50);
  warn.textContent = "This place is far from every station the models learned from, so the correction is less certain here.";
  renderNow(); renderTable(); renderVerif();
  if (S.view === "graph") renderGraph();
  if (S.view === "map") drawMarks();
}
function nowIndex() {
  const k = S.times.findIndex(t => t.getTime() > Date.now() - 1800e3);
  return k < 0 ? S.times.length - 1 : k;
}
function renderNow() {
  const s = series(), el = $("now");
  if (!s) { el.innerHTML = ""; return; }
  const k = nowIndex();
  const isNow = Math.abs(S.times[k] - Date.now()) < 3600e3;
  el.innerHTML = `
    <div><span class="k">${isNow ? "Now" : "Forecast for"} · ${fmtShort.format(S.times[k])}</span><span class="v">${arrowSvg(s.dir[k], "arrow", css("--accent"))}${fmt(s.speed[k])} m/s</span></div>`;
}
function renderTable() {
  const s = series(), msg = $("tbl-msg");
  if (s === undefined) { $("tbl").innerHTML = ""; msg.hidden = false; msg.textContent = "Loading the forecast for this place…"; return; }
  if (!s) { $("tbl").innerHTML = ""; msg.hidden = false; msg.textContent = S.cfg === "dual-gno" ? "WindCast has no forecast here (outside the MEPS area). Choose another place."
    : "This model has no forecast here: the ECMWF models cover the land only. Choose WindCast or another place."; return; }
  msg.hidden = true;
  const hasObs = S.loc.kind === "station", now = Date.now(), k0 = Math.max(0, nowIndex() - 6);
  let h = `<thead><tr><th>Time</th><th class="c">Wind</th><th class="num">Speed</th>${s.spread ? '<th class="num">Spread</th>' : ""}${hasObs ? '<th class="num">Observed</th>' : ""}</tr></thead><tbody>`;
  const cols = 3 + (s.spread ? 1 : 0) + (hasObs ? 1 : 0);
  let day = "";
  for (let k = k0; k < S.times.length; k++) {
    const t = S.times[k];
    if (dayKey(t) !== day) { day = dayKey(t); h += `<tr class="day"><td colspan="${cols}">${fmtDay.format(t)}</td></tr>`; }
    const o = hasObs ? obsAt(t) : null;
    h += `<tr class="${t.getTime() < now - 1800e3 ? "past" : ""}${isStep(S.hours[k]) ? " step" : ""}"><td>${fmtHour.format(t)}</td>
      <td class="c">${arrowSvg(s.dir[k])}</td>
      <td class="num"><span class="spd">${fmt(s.speed[k])}</span> m/s</td>
      ${s.spread ? `<td class="num muted">±${fmt(s.spread[k])}</td>` : ""}
      ${hasObs ? `<td class="num">${o ? `${fmt(o[1])}${arrowSvg(o[2], "arrow sm")}` : '<span class="muted">–</span>'}</td>` : ""}</tr>`;
  }
  $("tbl").innerHTML = h + "</tbody>";
}
let graphToken = 0;
async function renderGraph() {
  const token = ++graphToken, box = $("chart"), cur = series();
  const isSt = S.loc.kind === "station", all = $("all-models").checked && isSt;
  $("all-wrap").hidden = !isSt || Object.keys(S.F.configs).length < 2;
  if (!cur) { box.innerHTML = `<p class="msg">${cur === undefined ? "Loading…" : "This model has no forecast here."}</p>`; $("legend").innerHTML = ""; return; }
  const cfgs = [S.cfg, ...(all ? Object.keys(S.F.configs).filter(c => c !== S.cfg) : [])];
  // past days (stations only): the earlier runs, loaded on first use
  let past = null;
  if (isSt && S.pastDays > 0 && earlierRuns().length) {
    if (!box.querySelector("svg")) box.innerHTML = `<p class="msg">Loading the past days…</p>`;
    const ps = await Promise.all(cfgs.map(c => pastSeries(c, S.loc.id)));
    if (token !== graphToken) return;                     // a newer render started meanwhile
    past = Object.fromEntries(cfgs.map((c, n) => [c, ps[n]]));
  }
  const np = past ? past[S.cfg].times.length : 0;
  const times = [...(past ? past[S.cfg].times : []), ...S.times], N = times.length;
  const line = c => {                                    // the full series of configuration c (null where missing)
    const s = c === S.cfg ? cur : series(c), p = past && past[c];
    if (!s) return null;
    return { speed: [...(p ? p.speed : []), ...s.speed], dir: [...(p ? p.dir : []), ...s.dir],
             spread: s.spread ? [...new Array(np).fill(null), ...s.spread] : null };
  };
  const s = line(S.cfg), others = cfgs.slice(1).map(c => [c, line(c)]).filter(x => x[1]);
  const W = Math.max(300, box.clientWidth), H = 330, m = { l: 40, r: 12, t: 46, b: 52 };
  const tA = times[0].getTime(), tB = times[N - 1].getTime(), t0 = S.times[0].getTime(), nowT = Date.now();
  const obs = isSt ? times.map(t => obsAt(t)).filter(Boolean).map(o => [new Date(o[0] + ":00:00Z").getTime(), o[1], o[2]]) : [];
  const fin = v => v != null && isFinite(v);
  const vals = [...s.speed, ...obs.map(o => o[1]), ...(s.spread ? s.speed.map((v, k) => fin(s.spread[k]) ? v + s.spread[k] : v) : []), ...others.flatMap(x => x[1].speed)].filter(fin);
  const ymax = Math.max(4, Math.ceil(Math.max(...vals) / 2) * 2 + 1);
  const pw = W - m.l - m.r, pph = pw / Math.max(1, N - 1);      // pixels per hour
  const x = t => m.l + (t - tA) / (tB - tA) * pw, y = v => H - m.b - v / ymax * (H - m.t - m.b);
  const path = arr => { let d = "", pen = false; arr.forEach((v, k) => { if (!fin(v)) { pen = false; return; } d += `${pen ? "L" : "M"}${x(times[k].getTime()).toFixed(1)},${y(v).toFixed(1)}`; pen = true; }); return d; };
  let g = "";
  // the past (before now) lightly shaded
  const nx = Math.min(Math.max(x(nowT), m.l), W - m.r);
  if (nowT > tA) g += `<rect x="${m.l}" y="${m.t}" width="${nx - m.l}" height="${H - m.t - m.b}" fill="var(--past)"/>`;
  // date header: one cell per day above the plot, day lines through it
  const midnight = t => t.getTime() - (+fmtHour.format(t).slice(0, 2) * 60 + t.getMinutes()) * 60e3;
  const days = [];
  for (let k = 0; k < N; k++) { const d = dayKey(times[k]); if (!days.length || days[days.length - 1].key !== d) days.push({ key: d, k0: k, k1: k }); else days[days.length - 1].k1 = k; }
  days.forEach((d, n) => {
    const xa = n ? x(midnight(times[d.k0])) : m.l, xb = n < days.length - 1 ? x(midnight(times[d.k1 + 1])) : W - m.r;   // days split at local midnight, on the "00" label
    const wd = xb - xa, lab = wd > 88 ? fmtDate.format(times[d.k0]) : wd > 44 ? fmtDayShort.format(times[d.k0]) : wd > 16 ? fmtDayNum.format(times[d.k0]) : "";
    g += `<rect x="${xa}" y="4" width="${wd}" height="24" rx="4" fill="${n % 2 ? "var(--day-b)" : "var(--day-a)"}"/>`;
    if (lab) g += `<text class="day-lab" x="${(xa + xb) / 2}" y="20" text-anchor="middle">${lab}</text>`;
    if (n) g += `<line x1="${xa}" x2="${xa}" y1="4" y2="${H - m.b}" stroke="var(--line)"/>`;
  });
  for (let v = 0; v <= ymax; v += ymax > 14 ? 4 : 2) g += `<line x1="${m.l}" x2="${W - m.r}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)" stroke-dasharray="${v ? "2 3" : ""}"/><text x="${m.l - 6}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
  // hour labels and arrows, thinned to the width
  const hs = [3, 6, 12, 24].find(n => n * pph >= 30) || 24, as = [1, 2, 3, 6, 12, 24].find(n => n * pph >= 15) || 24;
  times.forEach((d, k) => {
    const hh = +fmtHour.format(d).slice(0, 2), X = x(d.getTime());
    if (hh % hs === 0) g += `<text x="${X}" y="${H - m.b + 15}" text-anchor="middle">${String(hh).padStart(2, "0")}</text>`;
    if (hh % as === 0 && fin(s.dir[k])) g += `<g transform="translate(${X},${H - m.b + 33}) rotate(${s.dir[k] + 180})"><path d="M0 -6 L4 3 L0 1.1 L-4 3 Z" fill="${k < np ? "var(--muted)" : "var(--accent)"}"/></g>`;
  });
  // start of the shown run, and now
  if (np) g += `<line x1="${x(t0)}" x2="${x(t0)}" y1="${m.t}" y2="${H - m.b}" stroke="var(--accent)" stroke-dasharray="2 3" opacity=".7"/><text x="${x(t0) + 4}" y="${m.t + 22}" class="mark-lab">Run ${fmtRun.format(new Date(t0)).replace(",", "").replace(":00", "")} UTC</text>`;
  if (nowT > tA && nowT < tB) g += `<line x1="${x(nowT)}" x2="${x(nowT)}" y1="${m.t - 10}" y2="${H - m.b}" stroke="var(--fg)" stroke-width="1.2"/><text x="${x(nowT) + 4}" y="${m.t - 2}" class="mark-lab" style="fill:var(--fg)">Now ${fmtHour.format(new Date(nowT))}</text>`;
  if (s.spread) {
    const ks = [...Array(N).keys()].filter(k => fin(s.spread[k]));
    const up = ks.map(k => `${x(times[k].getTime()).toFixed(1)},${y(s.speed[k] + s.spread[k]).toFixed(1)}`), lo = ks.map(k => `${x(times[k].getTime()).toFixed(1)},${y(Math.max(0, s.speed[k] - s.spread[k])).toFixed(1)}`).reverse();
    g += `<path d="M${up.join("L")}L${lo.join("L")}Z" fill="var(--band)"/>`;
  }
  const cut = (arr, a, b) => arr.map((v, k) => (k >= a && k <= b ? v : null));    // a part of a series
  for (const [c, o] of others) g += `<path d="${path(o.speed)}" fill="none" stroke="${CFG_COLORS[c]}" stroke-width="1.5" opacity=".75"/>`;
  if (np) g += `<path d="${path(cut(s.speed, 0, np))}" fill="none" stroke="var(--accent)" stroke-width="2" opacity=".55" stroke-linejoin="round"/>`;
  g += `<path d="${path(cut(s.speed, np, N))}" fill="none" stroke="var(--accent)" stroke-width="2.5" stroke-linejoin="round"/>`;
  for (const o of obs) g += `<circle cx="${x(o[0])}" cy="${y(o[1])}" r="${pph < 3 ? 2.2 : 3}" fill="var(--obs)" stroke="var(--panel)" stroke-width="1.2"/>`;
  S.hours.forEach((hr, k) => { if (isStep(hr)) g += `<circle cx="${x(S.times[k].getTime())}" cy="${y(cur.speed[k])}" r="5.5" fill="var(--accent)" stroke="var(--panel)" stroke-width="2.2"/>`; });   // the model's own forecast times (every 6 h)
  g += `<text x="${m.l - 6}" y="${m.t - 4}" text-anchor="end">m/s</text>`;
  box.innerHTML = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Wind speed, past and forecast">${g}<rect id="hit" x="${m.l}" y="${m.t}" width="${pw}" height="${H - m.t - m.b}" fill="transparent"/><line id="xh" y1="${m.t}" y2="${H - m.b}" stroke="var(--fg)" opacity="0"/></svg><div class="tip" id="gtip" hidden></div>`;
  const short = c => S.F.configs[c].label.split(" · ")[0];   // "WindCast", not its inputs
  let lg = `<span><span class="sw sw-fc"></span>${short(S.cfg)} forecast</span>`;
  if (np) lg += `<span><span class="sw" style="background:var(--accent);opacity:.55"></span>Earlier runs (past)</span>`;
  if (s.spread) lg += `<span><span class="sw" style="background:var(--band);height:10px"></span>Spread (±1 sd)</span>`;
  if (obs.length) lg += `<span><span class="sw" style="background:var(--obs);width:7px;height:7px;border-radius:50%"></span>Observed</span>`;
  for (const [c] of others) lg += `<span><span class="sw" style="background:${CFG_COLORS[c]}"></span>${short(c)}</span>`;
  $("legend").innerHTML = lg;
  const hit = box.querySelector("#hit"), xh = box.querySelector("#xh"), tip = $("gtip");
  const at = e => {
    const r = hit.getBoundingClientRect(), k = Math.max(0, Math.min(N - 1, Math.round((e.clientX - r.left) / r.width * (N - 1))));
    const X = x(times[k].getTime()); xh.setAttribute("x1", X); xh.setAttribute("x2", X); xh.setAttribute("opacity", .35);
    const o = isSt ? obsAt(times[k]) : null, sp = s.spread && fin(s.spread[k]) ? ` ±${fmt(s.spread[k])}` : "";
    tip.innerHTML = `<b>${fmtDate.format(times[k])}, ${fmtHour.format(times[k])}</b>${k < np ? ' <span class="muted">earlier run</span>' : ""}<br>${fmt(s.speed[k])} m/s${sp} ${arrowSvg(s.dir[k], "arrow sm")}${o ? `<br>Observed ${fmt(o[1])} m/s ${arrowSvg(o[2], "arrow sm")}` : ""}` +
      others.map(([c, q]) => `<br><span style="color:${CFG_COLORS[c]}">${S.F.configs[c].label} ${fmt(q.speed[k])}</span>`).join("");
    tip.hidden = false; const tw = tip.offsetWidth; tip.style.left = (X + 12 + tw > W ? X - 12 - tw : X + 12) + "px"; tip.style.top = (m.t + 4) + "px";
  };
  hit.addEventListener("mousemove", at);
  hit.addEventListener("touchstart", e => at(e.touches[0]), { passive: true });
  hit.addEventListener("touchmove", e => at(e.touches[0]), { passive: true });
  hit.addEventListener("mouseleave", () => { tip.hidden = true; xh.setAttribute("opacity", 0); });
}

// ---------- map ----------
// wind speed colours (m/s), a smooth blue -> teal -> green -> yellow -> red -> purple scale
const SPEED_STOPS = [[0, [74, 104, 170]], [2, [62, 128, 182]], [4, [64, 160, 180]], [6, [76, 170, 140]], [8, [110, 182, 92]],
  [10, [176, 196, 72]], [12, [226, 190, 64]], [14, [234, 150, 56]], [17, [222, 98, 60]], [20, [190, 54, 82]], [25, [140, 42, 120]], [32, [96, 40, 120]]];
const LUT = (() => { const t = new Uint8ClampedArray(256 * 3); for (let q = 0; q < 256; q++) { const c = ramp(SPEED_STOPS, q * 0.15); t.set(c.map(Math.round), q * 3); } return t; })();
function ramp(stops, v) {
  if (v <= stops[0][0]) return stops[0][1];
  for (let k = 1; k < stops.length; k++) if (v <= stops[k][0]) {
    const [a, ca] = stops[k - 1], [b, cb] = stops[k], f = (v - a) / (b - a);
    return ca.map((c, i) => c + (cb[i] - c) * f);
  }
  return stops[stops.length - 1][1];
}
// Layers, bottom to top: the OpenStreetMap map (pale; Sweden, Finland, the sea), the forecast colours
// (a canvas in a Leaflet pane, redrawn for each view at screen resolution), Kartverket's grey
// topographic map multiplied over them (coast, relief, roads, names; Norway), then the wind flow, the
// stations and the chosen place on canvases above the map.
const M = { hov: null, map: null, U: null, V: null, FU: null, FV: null, field: -1, raf: 0, rf: false };
const BASE = { kv: "https://cache.kartverket.no/v1/wmts/1.0.0/topograatone/default/webmercator/{z}/{y}/{x}.png",
               osm: "https://tile.openstreetmap.org/{z}/{x}/{y}.png" };
function curPixPair(cfg = S.cfg) { const p = S.pix[cfg]; if (!p) return null; const [k, w] = bracket(S.hour); return p.arr[k] && p.arr[k + 1] ? [p.arr[k], p.arr[k + 1], w, k] : null; }
function frameUV(p) {                                   // packed frame -> u, v (Float32) ; NaN where no data
  const n = p.length / 4, U = new Float32Array(n), V = new Float32Array(n);
  for (let k = 0; k < n; k++) {
    if (p[k * 4] === 0) { U[k] = NaN; V[k] = NaN; continue; }
    const sp = p[k * 4] * 0.2, d = p[k * 4 + 2] / 255 * 2 * Math.PI;
    U[k] = -sp * Math.sin(d); V[k] = -sp * Math.cos(d);
  }
  return [U, V];
}
const uvCache = new Map();
function uvOf(cfg, k, p) { const key = cfg + ":" + k; if (!uvCache.has(key)) { if (uvCache.size > 6) uvCache.delete(uvCache.keys().next().value); uvCache.set(key, frameUV(p)); } return uvCache.get(key); }
function buildField() {                                 // interpolated u, v of the current hour
  const pp = curPixPair(); if (!pp) return false;
  const [pa, pb, w, k] = pp, [Ua, Va] = uvOf(S.cfg, k, pa), [Ub, Vb] = uvOf(S.cfg, k + 1, pb), n = Ua.length;
  if (!M.U || M.U.length !== n) { M.U = new Float32Array(n); M.V = new Float32Array(n); }
  for (let q = 0; q < n; q++) { M.U[q] = Ua[q] + (Ub[q] - Ua[q]) * w; M.V[q] = Va[q] + (Vb[q] - Va[q]) * w; }
  if (M.field !== S.cfg) { M.field = S.cfg; P.landIdx = null; }    // a new model: new particle start cells
  const fp = S.F.area && S.F.area.fill && curPixPair("area");     // the fill of the area, same hour
  if (fp) {
    const [Fa, Ga] = uvOf("area", fp[3], fp[0]), [Fb, Gb] = uvOf("area", fp[3] + 1, fp[1]), nf = Fa.length;
    if (!M.FU || M.FU.length !== nf) { M.FU = new Float32Array(nf); M.FV = new Float32Array(nf); }
    for (let q = 0; q < nf; q++) { M.FU[q] = Fa[q] + (Fb[q] - Fa[q]) * fp[2]; M.FV[q] = Ga[q] + (Gb[q] - Ga[q]) * fp[2]; }
  } else M.FU = null;
  return true;
}
// wind at a fractional cell (fi, fj) into WU, WV: bilinear in u, v; the nearest cell next to a gap;
// false outside the forecast (no allocation: called for every pixel of the view)
let WU = 0, WV = 0;
function windInto(fi, fj) {
  const W = S.grid.width, H = S.grid.height, i = Math.floor(fi), j = Math.floor(fj);
  if (i < 0 || j < 0 || i >= H - 1 || j >= W - 1) return false;
  const q = i * W + j, U = M.U, V = M.V, a = U[q], b = U[q + 1], c = U[q + W], d = U[q + W + 1];
  if (a === a && b === b && c === c && d === d) {
    const x = fj - j, y = fi - i, w00 = (1 - x) * (1 - y), w01 = x * (1 - y), w10 = (1 - x) * y, w11 = x * y;
    WU = a * w00 + b * w01 + c * w10 + d * w11; WV = V[q] * w00 + V[q + 1] * w01 + V[q + W] * w10 + V[q + W + 1] * w11;
    return true;
  }
  const n = Math.round(fi) * W + Math.round(fj);
  if (U[n] !== U[n]) return false;
  WU = U[n]; WV = V[n]; return true;
}
function windAt(fi, fj) { return windInto(fi, fj) ? [WU, WV] : null; }
// the fill at lat / lon into WU, WV (bilinear on its 0.25 deg grid); false where it has none
function fillInto(lat, lon) {
  const f = S.F.area.fill, [h, w] = f.shape, fi = (f.lat[0] - lat) / (f.lat[0] - f.lat[1]) * (h - 1), fj = (lon - f.lon[0]) / (f.lon[1] - f.lon[0]) * (w - 1);
  const i = Math.floor(fi), j = Math.floor(fj);
  if (i < 0 || j < 0 || i >= h - 1 || j >= w - 1) return false;
  const q = i * w + j, U = M.FU, V = M.FV, x = fj - j, y = fi - i, w00 = (1 - x) * (1 - y), w01 = x * (1 - y), w10 = (1 - x) * y, w11 = x * y;
  WU = U[q] * w00 + U[q + 1] * w01 + U[q + w] * w10 + U[q + w + 1] * w11; WV = V[q] * w00 + V[q + 1] * w01 + V[q + w] * w10 + V[q + w + 1] * w11;
  return WU === WU && WV === WV;
}
// the fill is used where WindCast has no forecast, and outside the 1 km grid for the other models
const fillHere = (fi, fj) => !!M.FU && (S.cfg === "dual-gno" || fi < 0 || fj < 0 || fi >= S.grid.height - 85 || fj >= S.grid.width - 1);
const toCell = (lat, lon) => pixelOf(lat, lon);        // [fi, fj], fractional cell indices
const cellLL = (fi, fj) => latlon(fi, fj);
function overlaysSize() {
  const box = $("map"), dpr = Math.min(2, window.devicePixelRatio || 1), w = box.clientWidth, h = box.clientHeight;
  for (const [id, f] of [["c-wind", Math.min(dpr, 1.5)], ["c-particles", dpr], ["c-over", dpr]]) {
    const c = $(id), cw = Math.max(1, Math.round(w * f)), ch = Math.max(1, Math.round(h * f));
    if (c.width !== cw || c.height !== ch) { c.width = cw; c.height = ch; }
  }
  return { w, h, dpr };
}
function drawField() {                                  // the forecast colours for the current view
  const c = $("c-wind"), x = c.getContext("2d"), m = M.map, cw = c.width, ch = c.height, f = cw / $("map").clientWidth;
  const im = x.createImageData(cw, ch), d = im.data;
  if (M.U) {
    const lat = new Float64Array(ch), lon = new Float64Array(cw);           // Web Mercator: lat by row, lon by column
    for (let y = 0; y < ch; y++) lat[y] = m.containerPointToLatLng([0, (y + 0.5) / f]).lat;
    for (let xx = 0; xx < cw; xx++) lon[xx] = m.containerPointToLatLng([(xx + 0.5) / f, 0]).lng;
    const ci = S.grid.i_coef, cj = S.grid.j_coef, H = S.grid.height, W = S.grid.width;
    for (let y = 0; y < ch; y++) {
      if (lat[y] < RECT.s || lat[y] > RECT.n) continue;
      const a = (lat[y] - 67) / 5, a2 = a * a, a3 = a2 * a;
      for (let xx = 0; xx < cw; xx++) {
        if (lon[xx] < RECT.w || lon[xx] > RECT.e) continue;
        const b = (lon[xx] - 20) / 10, b2 = b * b;
        const fi = (ci[0] + ci[1] * a + ci[2] * b + ci[3] * a2 + ci[4] * a * b + ci[5] * b2 + ci[6] * a3 + ci[7] * a2 * b + ci[8] * a * b2 + ci[9] * b2 * b) * H;
        const fj = (cj[0] + cj[1] * a + cj[2] * b + cj[3] * a2 + cj[4] * a * b + cj[5] * b2 + cj[6] * a3 + cj[7] * a2 * b + cj[8] * a * b2 + cj[9] * b2 * b) * W;
        if (!windInto(fi, fj) && !(fillHere(fi, fj) && fillInto(lat[y], lon[xx]))) continue;
        const li = Math.min(255, Math.round(Math.sqrt(WU * WU + WV * WV) / 0.15)) * 3, p = (y * cw + xx) * 4;
        d[p] = LUT[li]; d[p + 1] = LUT[li + 1]; d[p + 2] = LUT[li + 2]; d[p + 3] = 255;
      }
    }
  }
  x.putImageData(im, 0, 0);
}
function placeField() {                                 // the field canvas covers the view (it moves with the map pane)
  const c = $("c-wind"), sz = M.map.getSize();
  c.style.width = sz.x + "px"; c.style.height = sz.y + "px";
  L.DomUtil.setPosition(c, M.map.containerPointToLayerPoint([0, 0]));
}
function redraw(field = true) {                         // after a pan / zoom / resize; the field only when it stopped
  if (!M.map) return;
  overlaysSize(); if (field) { placeField(); drawField(); } drawOver();
  const c = $("c-particles"); c.getContext("2d").clearRect(0, 0, c.width, c.height);
  P.vis = null;
}
function scheduleRedraw(field = true) { M.rf = M.rf || field; if (!M.raf) M.raf = requestAnimationFrame(() => { M.raf = 0; const f = M.rf; M.rf = false; redraw(f); }); }
function drawMap() {
  const t = S.times[S.hour];
  $("lead-out").innerHTML = `${fmtDate.format(t)}<b>${fmtHour.format(t)}</b>`;
  $("lead").value = S.hour;
  const msg = $("map-msg");
  if (!M.map || !buildField()) { msg.hidden = false; msg.textContent = "Loading the map…"; return; }
  msg.hidden = true;
  overlaysSize(); placeField(); drawField(); drawOver();
  startParticles();
  if (Z.full && !$("map-card").hidden) showCard();
}
// moving particles that follow the wind (positions in cells, drawn in screen pixels)
const P = { n: 0, x: null, y: null, age: null, raf: 0, landIdx: null, vis: null };
function visibleCells() {                               // [j0, j1, i0, i1] of the view
  const s = M.map.getSize(), cs = [[0, 0], [s.x, 0], [0, s.y], [s.x, s.y]].map(p => { const ll = M.map.containerPointToLatLng(p); return toCell(ll.lat, ll.lng); });
  return [Math.min(...cs.map(c => c[1])), Math.max(...cs.map(c => c[1])), Math.min(...cs.map(c => c[0])), Math.max(...cs.map(c => c[0]))];
}
function seed(k) {                                      // a start cell with a forecast, inside the view
  const vis = P.vis;
  for (let n = 0; n < 8; n++) {
    const q = P.landIdx[(Math.random() * P.landIdx.length) | 0], j = q % S.grid.width, i = Math.floor(q / S.grid.width);
    if (vis && n < 7 && (j < vis[0] || j > vis[1] || i < vis[2] || i > vis[3])) continue;
    P.x[k] = j + Math.random(); P.y[k] = i + Math.random(); P.age[k] = Math.random() * 80 | 0; return;
  }
}
function startParticles() {
  if (!P.landIdx) { const a = []; for (let q = 0; q < M.U.length; q += 2) if (M.U[q] === M.U[q]) a.push(q); P.landIdx = Uint32Array.from(a.length ? a : [0]); }
  if (!P.n) { P.n = 1800; P.x = new Float32Array(P.n); P.y = new Float32Array(P.n); P.age = new Uint16Array(P.n); for (let k = 0; k < P.n; k++) seed(k); }
  if (!S.layers.particles) { stopParticles(); const c = $("c-particles"); c.getContext("2d").clearRect(0, 0, c.width, c.height); return; }
  if (!P.raf && S.view === "map") P.raf = requestAnimationFrame(stepParticles);
}
function stopParticles() { cancelAnimationFrame(P.raf); P.raf = 0; }
function stepParticles() {
  P.raf = 0;
  if (S.view !== "map" || !M.U || !S.layers.particles || !M.map) return;
  if (!P.vis) {                                         // a new view: start cells in it, the cell size on the screen
    P.vis = visibleCells();
    const ll = M.map.getCenter(), [fi, fj] = toCell(ll.lat, ll.lng), a = cellLL(fi, fj), b = cellLL(fi, fj + 1);
    P.kpx = M.map.latLngToContainerPoint(a).distanceTo(M.map.latLngToContainerPoint(b));   // px per cell
    for (let k = 0; k < P.n; k++) seed(k);
  }
  const c = $("c-particles"), x = c.getContext("2d"), dpr = c.width / $("map").clientWidth, m = M.map;
  x.globalCompositeOperation = "destination-in"; x.fillStyle = "rgba(0,0,0,.92)"; x.fillRect(0, 0, c.width, c.height);
  x.globalCompositeOperation = "source-over"; x.strokeStyle = "rgba(255,255,255,.7)"; x.lineWidth = 1.1 * dpr;
  x.beginPath();
  const K = 0.12 / Math.max(0.3, Math.sqrt(P.kpx || 1)), W = S.grid.width;   // cells per frame per m/s
  const scr = (fi, fj) => { const p = m.latLngToContainerPoint(cellLL(fi - 0.5, fj - 0.5)); return [p.x * dpr, p.y * dpr]; };
  for (let k = 0; k < P.n; k++) {
    const j = P.x[k] | 0, i = P.y[k] | 0, q = i * W + j, u = M.U[q];
    if (u !== u || P.age[k] > 90) { seed(k); continue; }
    const nx = P.x[k] + u * K, ny = P.y[k] - M.V[q] * K;
    const a = scr(P.y[k], P.x[k]), b = scr(ny, nx);
    x.moveTo(a[0], a[1]); x.lineTo(b[0], b[1]);
    P.x[k] = nx; P.y[k] = ny; P.age[k]++;
    if (nx < 0 || ny < 0 || nx >= W || ny >= S.grid.height) seed(k);
  }
  x.stroke();
  P.raf = requestAnimationFrame(stepParticles);
}
function drawScale() {
  const c = $("scale"), x = c.getContext("2d");
  for (let i = 0; i < c.width; i++) { const col = ramp(SPEED_STOPS, 25 * i / (c.width - 1)); x.fillStyle = `rgb(${col.map(Math.round).join(",")})`; x.fillRect(i, 0, 1, c.height); }
  $("scale-ticks").innerHTML = [0, 5, 10, 15, 20, 25].map(v => `<span style="left:${v / 25 * 100}%">${v}</span>`).join("");
}
function drawMarks() { drawOver(); }
const locLL = () => S.loc.kind === "station" ? (st => [st.lat, st.lon])(stationById(S.loc.id)) : cellLL(S.loc.i, S.loc.j);
function drawOver() {                                   // stations and the chosen place
  if (!M.map || !S.F) return;
  const cv = $("c-over"), c = cv.getContext("2d"), dpr = cv.width / Math.max(1, $("map").clientWidth), m = M.map;
  c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, cv.width, cv.height); c.setTransform(dpr, 0, 0, dpr, 0, 0);
  const a = m.latLngToContainerPoint([RECT.n, RECT.w]), b = m.latLngToContainerPoint([RECT.s, RECT.e]), sz = m.getSize();
  c.beginPath(); c.rect(0, 0, sz.x, sz.y); c.rect(a.x, a.y, b.x - a.x, b.y - a.y);   // cover all but the rectangle
  c.fillStyle = css("--panel"); c.fill("evenodd");
  if (S.layers.stations) drawStations(c, m);
  if (S.loc) {
    const p = m.latLngToContainerPoint(locLL());
    c.beginPath(); c.arc(p.x, p.y, 10, 0, 7); c.lineWidth = 4; c.strokeStyle = "#fff"; c.stroke();
    c.lineWidth = 2.5; c.strokeStyle = css("--mark"); c.stroke();
  }
}
// Stations: the size grows with the zoom. With an observation for the hour shown: filled with the
// observed speed (the map's colours); without one: a small light ring. Names from zoom 8, where they do not overlap; the station under the mouse is larger.
function drawStations(c, m) {
  const t = S.times[S.hour], z = m.getZoom(), R = Math.max(2.4, Math.min(6, 2.4 + (z - 5) * 0.75));
  const pts = S.F.stations.map(st => ({ st, p: m.latLngToContainerPoint([st.lat, st.lon]), o: obsOf(st.id, t) }));
  c.lineJoin = "round"; c.lineCap = "round";
  for (const { st, p, o } of pts) if (!o) {
    const r = R * (st.id === M.hov ? 1.5 : 0.85);
    c.beginPath(); c.arc(p.x, p.y, r, 0, 7); c.fillStyle = "rgba(255,255,255,.45)"; c.fill();
    c.lineWidth = 1.2; c.strokeStyle = "rgba(20,35,46,.8)"; c.stroke();
  }
  for (const { st, p, o } of pts) if (o) {
    const r = R * (st.id === M.hov ? 1.5 : 1);
    c.beginPath(); c.arc(p.x, p.y, r, 0, 7);
    c.fillStyle = `rgb(${ramp(SPEED_STOPS, o[1]).map(Math.round).join(",")})`; c.fill();
    c.lineWidth = 1.6; c.strokeStyle = "#fff"; c.stroke();
    c.lineWidth = 0.8; c.strokeStyle = "rgba(20,35,46,.6)"; c.beginPath(); c.arc(p.x, p.y, r + 1.2, 0, 7); c.stroke();
  }
  if (z < 8) return;
  c.font = `600 11px ${css("--font-body")}`; c.textBaseline = "middle"; c.lineWidth = 3;
  const boxes = [], sel = S.loc && S.loc.kind === "station" ? S.loc.id : null;
  pts.sort((u, v) => (v.st.id === sel) - (u.st.id === sel) || (v.st.id === M.hov) - (u.st.id === M.hov));
  for (const { st, p } of pts) {
    const w = c.measureText(st.name).width, x0 = p.x + R + 5, y0 = p.y, b = [x0 - 2, y0 - 8, x0 + w + 2, y0 + 8];
    if (b[2] < 0 || b[0] > m.getSize().x || boxes.some(q => b[0] < q[2] && b[2] > q[0] && b[1] < q[3] && b[3] > q[1])) continue;
    boxes.push(b);
    c.strokeStyle = "rgba(255,255,255,.9)"; c.strokeText(st.name, x0, y0); c.fillStyle = "#14232e"; c.fillText(st.name, x0, y0);
  }
}
const fin = v => v != null && isFinite(v);
function redrawOver() { if (!M.ro) M.ro = requestAnimationFrame(() => { M.ro = 0; drawOver(); }); }   // stations only (hover)
function nearStation(i, j, tol) {                       // in cells (my location)
  let best = null, bd = tol;
  for (const st of S.F.stations) { const d = Math.hypot(st.i - i, st.j - j); if (d < bd) { bd = d; best = st; } }
  return best;
}
function stationAtPoint(pt, tol = 10) {                 // in screen pixels (clicks, hover)
  if (!S.layers.stations) return null;
  let best = null, bd = tol;
  for (const st of S.F.stations) { const d = M.map.latLngToContainerPoint([st.lat, st.lon]).distanceTo(pt); if (d < bd) { bd = d; best = st; } }
  return best;
}
function showCard() {
  const s = series(), k = S.hour;
  $("card-name").textContent = S.loc.name;
  $("card-val").innerHTML = s ? `${fmtShort.format(S.times[k])}: <b>${fmt(s.speed[k])} m/s</b> ${arrowSvg(s.dir[k], "arrow sm")}` : (s === undefined ? "Loading…" : "No forecast from this model here");
  $("map-card").hidden = false;
}
function hover(e) {
  if (!inRect(e.latlng)) { $("map-tip").hidden = true; if (M.hov) { M.hov = null; redrawOver(); } return; }
  const tip = $("map-tip"), st = stationAtPoint(e.containerPoint), [fi, fj] = toCell(e.latlng.lat, e.latlng.lng);
  if ((st ? st.id : null) !== M.hov) { M.hov = st ? st.id : null; redrawOver(); }
  const w = !M.U ? null : windAt(fi, fj) || (fillHere(fi, fj) && fillInto(e.latlng.lat, e.latlng.lng) ? [WU, WV] : null);
  if (!w && !st) { tip.hidden = true; return; }
  tip.innerHTML = (st ? `<b>${st.name}</b><br>` : `<b>${e.latlng.lat.toFixed(2)}° N, ${e.latlng.lng.toFixed(2)}° E</b><br>`) +
    (w ? `Forecast ${Math.hypot(w[0], w[1]).toFixed(1)} m/s ${arrowSvg((Math.atan2(-w[0], -w[1]) / D2R + 360) % 360, "arrow sm")}` : "No forecast from this model here");
  const o = st && obsOf(st.id, S.times[S.hour]);
  if (o) tip.innerHTML += `<br>Observed ${fmt(o[1])} m/s ${arrowSvg(o[2], "arrow sm")}`;
  tip.hidden = false;
  const bw = $("map").clientWidth;
  tip.style.left = Math.min(e.containerPoint.x + 14, bw - 200) + "px"; tip.style.top = Math.max(e.containerPoint.y - 54, 4) + "px";
}
function clickMap(e) {
  if (!inRect(e.latlng)) return;
  const st = stationAtPoint(e.containerPoint);
  if (st) setStation(st);
  else {
    const [fi, fj] = toCell(e.latlng.lat, e.latlng.lng), i = Math.round(fi), j = Math.round(fj);
    if (i < 0 || j < 0 || i >= S.grid.height || j >= S.grid.width) return;
    setCell(i, j);
  }
  if (Z.full) showCard();
}
// The map shows a lat / lon rectangle around all the stations (a true rectangle in Web Mercator;
// forecast.json "area", set in web/pipeline/area.py); everything outside it is covered. Where
// WindCast has no forecast in it (east of about 29-31 E south of 70 N), the map shows the fill of
// the run (area/lead_LL.webp, the IFS + AIFS mean).
const RECT = { s: 64.8, n: 71.4, w: 11.0, e: 31.8 };
function setArea() { const b = S.F.area && S.F.area.box; if (b) [RECT.s, RECT.n, RECT.w, RECT.e] = b; }
const inRect = ll => ll.lat >= RECT.s && ll.lat <= RECT.n && ll.lng >= RECT.w && ll.lng <= RECT.e;
function gridBounds() { return L.latLngBounds([RECT.s, RECT.w], [RECT.n, RECT.e]); }
function initLeaflet() {
  const m = L.map("lmap", { zoomControl: false, attributionControl: true, zoomAnimation: false, keyboard: false,
                            scrollWheelZoom: false, dragging: !L.Browser.mobile, zoomSnap: 0.25, zoomDelta: 0.5, minZoom: 4, maxZoom: 13,
                            preferCanvas: true });
  const b = gridBounds(), tb = b.pad(0.05);
  L.tileLayer(BASE.osm, { maxZoom: 13, bounds: tb, className: "osm-under", attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' }).addTo(m);
  m.createPane("field").style.zIndex = 250; m.getPane("field").appendChild($("c-wind"));
  m.createPane("kv").style.zIndex = 260; m.getPane("kv").classList.add("kv-pane");
  L.tileLayer(BASE.kv, { pane: "kv", maxZoom: 13, bounds: tb, attribution: '© <a href="https://www.kartverket.no/">Kartverket</a>' }).addTo(m);
  m.attributionControl.setPrefix(false);
  m.fitBounds(b); m.setMaxBounds(b); m.options.maxBoundsViscosity = 1;
  const fitZoom = () => m.setMinZoom(Math.max(2, m.getBoundsZoom(b)));   // no zooming out past the rectangle
  fitZoom(); m.on("resize", fitZoom);
  m.on("move", () => scheduleRedraw(false));             // the field moves with the map; stations, flow follow
  m.on("moveend zoomend resize", () => scheduleRedraw(true));
  m.on("click", clickMap);
  m.on("mousemove", hover);
  m.on("mouseout", () => { $("map-tip").hidden = true; if (M.hov) { M.hov = null; redrawOver(); } });
  M.map = m;
}
function initMap() {
  $("lead").addEventListener("input", e => { stop(); S.hour = +e.target.value; drawMap(); });
  const stepBy = n => { stop(); S.hour = Math.max(0, Math.min(S.hours.length - 1, S.hour + n)); drawMap(); };
  $("step-back").addEventListener("click", () => stepBy(-1));
  $("step-fwd").addEventListener("click", () => stepBy(1));
  document.addEventListener("keydown", e => {                 // ← / → step the hour (unless typing or on the slider)
    if (S.view !== "map" || e.altKey || e.ctrlKey || e.metaKey || /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName)) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); stepBy(e.key === "ArrowLeft" ? -1 : 1); }
  });
  for (const b of document.querySelectorAll("[data-layer]")) {
    b.checked = !!S.layers[b.dataset.layer];
    b.addEventListener("change", () => {
      S.layers[b.dataset.layer] = b.checked; store.set("wc-layers", JSON.stringify(S.layers)); mapHint();
      if (M.U) drawMap();
    });
  }
  $("play").addEventListener("click", () => (S.playing ? stop() : play()));
  drawScale();
  mapHint();
  initZoom();
}

// ---------- full view, zoom ----------
const Z = { full: false };
function ensureMap() {                                  // Leaflet needs a visible box: made on the first view of the map
  if (M.map || !window.L) return !!M.map;
  initLeaflet(); return true;
}
function setFull(on) {
  Z.full = on;
  $("view-map").classList.toggle("full", on); document.body.classList.toggle("map-open", on);
  $("map-card").hidden = true;
  $("map-full").setAttribute("aria-label", on ? "Close the full map" : "Open the full map"); $("map-full").title = $("map-full").getAttribute("aria-label");
  $("map-full-icon").setAttribute("d", on ? "M5 5l10 10M15 5L5 15" : "M3 8V3h5M12 3h5v5M17 12v5h-5M8 17H3v-5");
  if (!M.map) return;
  M.map.invalidateSize();
  if (on) { M.map.scrollWheelZoom.enable(); M.map.dragging.enable(); }
  else { M.map.scrollWheelZoom.disable(); if (L.Browser.mobile) M.map.dragging.disable(); }
  redraw(); if (M.U) drawMap();
}
function initZoom() {
  const box = $("map");
  $("map-full").addEventListener("click", () => setFull(!Z.full));
  $("zoom-in").addEventListener("click", () => M.map && M.map.zoomIn());
  $("zoom-out").addEventListener("click", () => M.map && M.map.zoomOut());
  $("zoom-reset").addEventListener("click", () => M.map && M.map.fitBounds(gridBounds()));
  $("card-go").addEventListener("click", () => { setFull(false); location.hash = "table"; });
  const typing = () => /^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName);
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && Z.full) setFull(false);
    if (S.view !== "map" || !M.map || typing() || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "+" || e.key === "=") M.map.zoomIn();
    if (e.key === "-" || e.key === "_") M.map.zoomOut();
  });
  // on the page the wheel scrolls the page; with Ctrl / ⌘ (or a trackpad pinch) it zooms the map. The full view zooms with the wheel.
  let wheelTip = 0;
  box.addEventListener("wheel", e => {
    if (Z.full || !M.map) return;
    if (!e.ctrlKey && !e.metaKey) {
      const t = $("map-wheel"); t.hidden = false; clearTimeout(wheelTip); wheelTip = setTimeout(() => { t.hidden = true; }, 1300); return;
    }
    e.preventDefault(); $("map-wheel").hidden = true;
    M.map.setZoomAround(M.map.mouseEventToContainerPoint(e), M.map.getZoom() - e.deltaY * 0.01);
  }, { passive: false, capture: true });
  new ResizeObserver(() => { if (M.map) { M.map.invalidateSize(); scheduleRedraw(); } }).observe(box);
}
function play() {
  $("play-icon").setAttribute("d", "M5 4 H8.5 V16 H5 Z M11.5 4 H15 V16 H11.5 Z"); $("play").setAttribute("aria-label", "Pause");
  S.playing = setInterval(() => { S.hour = (S.hour + 1) % S.hours.length; drawMap(); }, reduceMotion() ? 1200 : 350);
}
function stop() {
  if (!S.playing) return;
  clearInterval(S.playing); S.playing = null;
  $("play-icon").setAttribute("d", "M6 4 L16 10 L6 16 Z"); $("play").setAttribute("aria-label", "Play");
}

function mapHint() {
  $("map-hint").textContent = "Click anywhere on the map to get the forecast for that 1 km cell. Use ← and → to step through the hours." +
    (S.layers.stations ? " Dots are the 99 weather stations the models learned from. Where a station has an observation for the hour shown, its dot has the observed speed (same colours); rings are stations without one. Zoom in for their names." : "");
}
// day ticks and a now mark under the time slider
function renderTimeline() {
  const n = S.hours.length - 1, pos = k => `calc(9px + (100% - 18px) * ${k / n})`;
  let h = "", first = n;
  S.times.forEach((t, k) => {
    if (k && dayKey(t) !== dayKey(S.times[k - 1])) { first = Math.min(first, k); h += `<span class="tl-day" style="left:${pos(k)}"><i></i>${fmtDayShort.format(t)}</span>`; }
  });
  const t0 = S.times[0].getTime(), nk = (Date.now() - t0) / 3600e3;
  if (nk >= 0 && nk <= n) h += `<span class="tl-now" style="left:${pos(nk)}" title="Now"></span>`;
  $("timeline").innerHTML = (first / n > 0.12 ? `<span class="tl-day first" style="left:${pos(0)}">${fmtDayShort.format(S.times[0])}</span>` : "") + h;
}
// ---------- model, run, verification ----------
function meanChange(c) { const v = S.verif && S.verif.configs[c]; return v ? v.change_pct.reduce((a, b) => a + b, 0) / v.change_pct.length : null; }
function fillModels() {
  const sel = $("model");
  const ids = ORDER.filter(c => S.F.configs[c]).concat(Object.keys(S.F.configs).filter(c => !ORDER.includes(c)));
  sel.innerHTML = ids.map(c => `<option value="${c}">${S.F.configs[c].label}</option>`).join("");
  sel.hidden = ids.length < 2;                            // one model: its name, no choice
  $("model-name").hidden = !sel.hidden;
  $("model-name").textContent = S.F.configs[ids[0]].label;
  const saved = store.get("wc-model");
  S.cfg = S.F.configs[saved] ? saved : ids[0];
  sel.value = S.cfg;
  noteModel();
}
function noteModel() {
  const c = S.F.configs[S.cfg], ch = meanChange(S.cfg);
  $("model-note").textContent = (ch != null ? `${Math.abs(ch).toFixed(1)} % lower error than IFS + AIFS. ` : "") +
    (c.coverage < 0.99 ? `Covers ${Math.round(c.coverage * 100)} % of the land on the map (the MEPS area).` : "") +
    (S.cfg === "dual-gno" ? " Over the sea it is not checked against observations: all its stations are on land." : "");
  $("scale-note").hidden = c.coverage >= 0.99;
  $("scale-note").textContent = "No forecast from this model here";
}
async function setModel(cfg) {
  S.cfg = cfg; store.set("wc-model", cfg); noteModel();
  renderVerif(); renderAll();
  if (S.view === "map") drawMap();
  await loadConfig(cfg);
  renderAll(); if (S.view === "map") drawMap();
}
// table label: the model name, and its input forecasts in small type below ("name · inputs")
function verifLabel(lab) {
  const [name, inputs] = lab.split(" · ");
  return esc(name.replace(/ \(.*\)$/, "")) + (inputs ? `<span class="vt-in">${esc(inputs)}</span>` : "");
}
function renderVerif() {
  const v = S.verif; if (!v) return;
  const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
  const st = S.loc && S.loc.kind === "station" && v.stations ? v.stations[S.loc.id] : null;
  const one = st && S.verifScope !== "all";              // this station's numbers
  const rows = [["IFS + AIFS mean · reference", null, one ? st.reference : mean(v.rmse_reference)]];
  for (const c of ORDER) if (v.configs[c] && S.F.configs[c]) rows.push([(S.F.configs[c] || { label: c }).label, c, one ? st[c] : mean(v.configs[c].rmse)]);
  const r2 = x => Math.round(x * 100) / 100;          // the change is computed from the RMSE as shown
  const ref = r2(rows[0][2]);
  const seg = st ? `<div class="seg verif-scope" role="group" aria-label="Which stations">` +
    `<button type="button" data-scope="station" aria-pressed="${one}">${esc(S.loc.name)}</button>` +
    `<button type="button" data-scope="all" aria-pressed="${!one}">All ${v.n_stations} stations</button></div>` : "";
  const note = one
    ? `Mean over forecast times 0 to 66 h at ${esc(S.loc.name)}, ${v.period}, ${st.n.toLocaleString("en-GB")} observations. Predicted by the models trained without this station.`
    : `Mean over forecast times 0 to 66 h, ${v.n_stations} stations, ${v.period}. Each station is predicted by models trained without it. The hourly values between the 6-hourly model times are interpolated; they keep almost all of the improvement.` +
      (S.loc && S.loc.kind !== "station" ? " Choose a station to see its own numbers." : "");
  $("verif").innerHTML = seg + `<div class="tbl"><table class="vt"><thead><tr><th>Model</th><th class="num">RMSE</th><th class="num">Change</th></tr></thead><tbody>` +
    rows.map(([lab, c, m]) => { lab = verifLabel(lab); if (m == null) return `<tr><td>${lab}</td><td class="num">–</td><td class="num">–</td></tr>`;
      m = r2(m); const ch = (m / ref - 1) * 100;
      return `<tr class="${c === S.cfg ? "sel" : ""}"><td>${lab}</td><td class="num">${m.toFixed(2)} m/s</td><td class="num">${c ? (ch > 0 ? "+" : "") + ch.toFixed(1) + " %" : "–"}</td></tr>`; }).join("") +
    `</tbody></table></div><p class="hint">${note}</p>`;
  for (const b of $("verif").querySelectorAll("[data-scope]"))
    b.addEventListener("click", () => { S.verifScope = b.dataset.scope; store.set("wc-verif", S.verifScope); renderVerif(); });
}
async function loadRun(run) {
  stop();
  S.F = await getJSON(`runs/${run}/forecast.json`);
  setArea();
  try { addObs((await getJSON(`runs/${run}/obs.json`)).obs); } catch (e) { /* no observations yet */ }
  const t0 = new Date(S.F.valid[0]).getTime(), last = S.F.leads[S.F.leads.length - 1];
  S.hours = Array.from({ length: last + 1 }, (_, h) => h);
  S.times = S.hours.map(h => new Date(t0 + h * 3600e3));
  S.pix = {}; uvCache.clear();
  $("lead").max = S.hours.length - 1;
  renderTimeline();
  S.hour = Math.min(nowIndex(), S.hours.length - 1);
  $("stations").innerHTML = S.F.stations.map(s => `<option value="${s.name}">${s.municipality}</option>`).join("");
  fillModels();
  renderVerif();
  if (!S.loc || S.loc.kind === "station") {
    const st = stationById(S.loc ? S.loc.id : store.get("wc-loc")) || S.F.stations.find(s => s.name === "Tromsø") || S.F.stations[0];
    setStation(st, false);
  } else renderAll();
  $("foot").textContent = `Run ${fmtRun.format(new Date(S.F.init))} UTC, made ${fmtRun.format(new Date(S.F.created))} UTC. Times are Norwegian time. ` +
    `Observations: MET Norway (Frost). Input forecasts: ECMWF open data (IFS, AIFS), MET Norway (MEPS, AROME-Arctic). ECMWF and MET Norway data are licensed under CC BY 4.0. ` +
    `Base map: Kartverket (CC BY 4.0), and © OpenStreetMap contributors outside Norway.`;
  if (S.view === "map") drawMap();
  const fill = S.F.area && S.F.area.fill ? loadConfig("area").catch(e => { console.error(e); delete S.F.area.fill; }) : null;
  await loadConfig(S.cfg); await fill;
  renderAll(); if (S.view === "map") drawMap();
}

// ---------- tabs ----------
function show(v) {
  S.view = v;
  for (const n of VIEWS) { $("view-" + n).hidden = n !== v; $("tab-" + n).setAttribute("aria-selected", n === v); }
  if (v !== "map") { stop(); stopParticles(); }
  if (v === "graph") renderGraph();
  if (v === "map") { ensureMap(); if (M.map) M.map.invalidateSize(); drawMap(); }
}
document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => { location.hash = b.dataset.view; }));
window.addEventListener("hashchange", () => { const v = location.hash.slice(1); if (VIEWS.includes(v)) show(v); });
window.addEventListener("resize", () => { if (S.view === "graph" && S.loc) renderGraph(); });

// ---------- boot ----------
async function boot() {
  [S.grid, S.index] = await Promise.all([getJSON("static/grid.json"), getJSON("runs/index.json")]);
  try { S.verif = await getJSON("static/verification.json"); } catch (e) { S.verif = null; }
  initMap();
  $("run").innerHTML = S.index.runs.map((r, k) => {
    const d = new Date(`${r.slice(0, 4)}-${r.slice(4, 6)}-${r.slice(6, 8)}T${r.slice(9, 11)}:00Z`);
    return `<option value="${r}">${fmtRun.format(d)} UTC${k === 0 ? " (latest)" : ""}</option>`;
  }).join("");
  $("run").addEventListener("change", e => loadRun(e.target.value));
  $("model").addEventListener("change", e => setModel(e.target.value));
  $("all-models").addEventListener("change", () => { if (S.loc) renderGraph(); });
  $("locate").addEventListener("click", locate);
  $("q").addEventListener("change", e => {
    const st = S.F.stations.find(s => s.name.toLowerCase() === e.target.value.trim().toLowerCase());
    if (st) { setStation(st); e.target.value = ""; }
  });
  const v0 = location.hash.slice(1);
  await loadRun(S.index.latest);
  show(VIEWS.includes(v0) ? v0 : "table");
}
boot().catch(e => { $("loc-name").textContent = "The forecast could not be loaded"; $("loc-sub").textContent = "Reload the page to try again."; console.error(e); });
})();
