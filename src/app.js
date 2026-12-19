import './no-network.js'; // strict rule: nothing leaves this computer
import { numberPeople, label, humanOK, sfOK, available, candidate, vote } from './identity.js';
let epoch = 0, revision = 0, lastFrame = -1, undo = null;
const $ = (id) => document.getElementById(id);
{ const b = document.querySelector('meta[name=build]')?.content; const el = document.getElementById('buildStamp'); if (el && b) el.textContent = '· build ' + b; } // which copy of the app is running
const video = $('v'), ov = $('ov'), g = ov.getContext('2d'), stats = $('stats'), stage = $('stage');

// ---- workers: one per engine, started on first use -------------------------------------------------------------------
const ENGINES = {
  tiny:  { file: 'video-worker.js', models: 'public/face-models',  label: 'face-api tiny' },
  human: { file: 'human-worker.js', models: 'public/human-models', label: 'Human BlazeFace+Mesh' },
  yunet: { file: 'yunet-worker.js', models: 'public/yunet-models', label: 'YuNet (small faces)' },
  motion: { file: 'human-worker.js', models: 'public/human-models', label: 'Motion + Human', worker: 'human' }, // same detector; movement switches it on
};
const workerOf = (n) => ENGINES[n].worker || n;
let nextId = 1; const pending = new Map(); const eng = {};
function engine(name) {
  if (eng[name]) return eng[name];
  const w = new Worker(new URL('./' + ENGINES[name].file, import.meta.url), { type: 'module' });
  w.onmessage = ({ data }) => { const p = pending.get(data.id); if (!p) return; pending.delete(data.id); data.ok ? p.res(data) : p.rej(new Error(data.error)); };
  w.onerror = (e) => {
    const error = new Error(e.message || 'Worker stopped');
    stats.textContent = name + ' worker error: ' + error.message;
    for (const [id,p] of pending) if (p.worker === w) { pending.delete(id); p.rej(error); }
    if (eng[name]?.w === w) delete eng[name];
    w.terminate();
  };
  const e = eng[name] = { w, ready: null, backend: '' };
  e.ready = call(w, { type: 'init', modelUrl: new URL(ENGINES[name].models, document.baseURI).pathname }).then((r) => { e.backend = r.backend; return e; });
  return e;
}
const call = (w, msg, transfer = []) => new Promise((res, rej) => { const id = nextId++; pending.set(id, { worker:w, res, rej }); w.postMessage({ id, ...msg }, transfer); });

let ready = false, backend = '', cur = '';
async function useEngine(name) {
  if (cur) { flushTracks(); resetScene(); }
  ready = false; cur = name; stats.textContent = 'loading ' + ENGINES[name].label + '…'; boxes = [];
  try { const e = await engine(workerOf(name)).ready; if (cur === name) { ready = true; backend = e.backend; stats.textContent = 'ready (' + backend + ')'; } }
  catch (err) { stats.textContent = 'model load failed: ' + err.message; }
}
$('engine').onchange = () => useEngine($('engine').value);

// ---- state -------------------------------------------------------------------------------------------------------
let boxes = [];          // what is drawn (smoothed), normalized 0..1 of the video frame
let busy = false;        // one detection in flight at a time; frames that arrive meanwhile are skipped
let nTargets = -1, detMs = 0, detFps = 0, lastDone = 0, vidFps = 0, lastVf = 0, lag = 0;
useEngine($('engine').value); // (after the state above: useEngine resets `boxes`)

// ---- detection loop: one callback per DECODED video frame (not a timer) ---------------------------------------------
// ---- movement detection (engine "Motion + Human"): a cheap look at how much of the picture changed; faces are only searched for
// while something moves (and for 1.5 s after), so a still scene costs almost nothing. A paused / stepped frame is always searched.
const MW = 96, MH = 54, mc = document.createElement('canvas'); mc.width = MW; mc.height = MH; const mg = mc.getContext('2d', { willReadFrequently: true });
let prevM = null, motion = 0, lastMoveAt = 0, motionBoxes = [];
function motionCheck() {
  mg.drawImage(video, 0, 0, MW, MH); const d = mg.getImageData(0, 0, MW, MH).data, cur = new Uint8Array(MW * MH), mask = new Uint8Array(MW * MH); let n = 0;
  for (let i = 0, j = 0; i < d.length; i += 4, j++) { cur[j] = (d[i] * 3 + d[i + 1] * 6 + d[i + 2]) / 10; if (prevM && Math.abs(cur[j] - prevM[j]) > 14) { mask[j] = 1; n++; } }
  prevM = cur; motion = n / cur.length; if (motion > 0.004) lastMoveAt = performance.now();
  // where is it moving? joined areas of changed pixels become boxes (shown on the video). An area covering most of the picture is camera movement: not boxed.
  const seen = new Uint8Array(MW * MH), boxes2 = [];
  for (let y = 0; y < MH; y++) for (let x = 0; x < MW; x++) {
    const k = y * MW + x; if (!mask[k] || seen[k]) continue;
    let x0 = x, x1 = x, y0 = y, y1 = y, cnt = 0; const st = [k]; seen[k] = 1;
    while (st.length) { const p = st.pop(), px = p % MW, py = (p / MW) | 0; cnt++; if (px < x0) x0 = px; if (px > x1) x1 = px; if (py < y0) y0 = py; if (py > y1) y1 = py;
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) { const nx = px + dx, ny = py + dy; if (nx < 0 || ny < 0 || nx >= MW || ny >= MH) continue; const q = ny * MW + nx; if (mask[q] && !seen[q]) { seen[q] = 1; st.push(q); } } }
    const w = x1 - x0 + 1, h = y1 - y0 + 1; if (cnt >= 5 && w * h < MW * MH * 0.6) boxes2.push({ x: x0 / MW, y: y0 / MH, w: w / MW, h: h / MH });
  }
  motionBoxes = boxes2.sort((a, b) => b.w * b.h - a.w * a.h).slice(0, 14);
}
const motionGate = () => cur !== 'motion' || video.paused || performance.now() - lastMoveAt < 1500;
// ---- video enhancement: Lanczos-3 upscaling of each frame (on the GPU) before faces are searched for ------------------------------------------------
const lz = { c: null, gl: null, prog: null, tex: null, loc: null, failed: false };
function lzInit() {
  const c = document.createElement('canvas'), gl = c.getContext('webgl', { premultipliedAlpha: false, preserveDrawingBuffer: true, antialias: false }); if (!gl) throw new Error('no WebGL');
  const sh = (t, src) => { const o = gl.createShader(t); gl.shaderSource(o, src); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); return o; };
  const p = gl.createProgram();
  gl.attachShader(p, sh(gl.VERTEX_SHADER, 'attribute vec2 a; varying vec2 uv; void main(){ uv = a * 0.5 + 0.5; gl_Position = vec4(a, 0.0, 1.0); }'));
  gl.attachShader(p, sh(gl.FRAGMENT_SHADER, `precision highp float; varying vec2 uv; uniform sampler2D tex; uniform vec2 src;
    float lw(float x){ x = abs(x); if (x < 1e-4) return 1.0; if (x >= 3.0) return 0.0; float px = 3.14159265 * x; return 3.0 * sin(px) * sin(px / 3.0) / (px * px); }
    void main(){ vec2 pos = uv * src - 0.5, base = floor(pos), f = pos - base; vec4 acc = vec4(0.0); float ws = 0.0;
      for (int j = -2; j <= 3; j++) { float wy = lw(float(j) - f.y);
        for (int i = -2; i <= 3; i++) { float w = lw(float(i) - f.x) * wy; acc += w * texture2D(tex, (base + vec2(float(i), float(j)) + 0.5) / src); ws += w; } }
      gl_FragColor = vec4(clamp(acc.rgb / ws, 0.0, 1.0), 1.0); }`));
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); gl.useProgram(p);
  const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const a = gl.getAttribLocation(p, 'a'); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 2, gl.FLOAT, false, 0, 0);
  const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true); Object.assign(lz, { c, gl, prog: p, tex, loc: gl.getUniformLocation(p, 'src'), max: Math.min(4096, gl.getParameter(gl.MAX_TEXTURE_SIZE), gl.getParameter(gl.MAX_RENDERBUFFER_SIZE)) });
}
/** the video frame, scaled up by `factor` with Lanczos-3 (a canvas), or null if that is not possible (then the normal path is used) */
function lanczosFrame(factor) {
  if (lz.failed) return null;
  try {
    if (!lz.gl) lzInit();
    const sw = video.videoWidth, sh = video.videoHeight; let k = factor; const big = Math.max(sw, sh) * k; if (big > lz.max) k = lz.max / Math.max(sw, sh); if (k < 1.05) return null;
    const dw = Math.round(sw * k), dh = Math.round(sh * k), gl = lz.gl; if (lz.c.width !== dw || lz.c.height !== dh) { lz.c.width = dw; lz.c.height = dh; }
    gl.viewport(0, 0, dw, dh); gl.bindTexture(gl.TEXTURE_2D, lz.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video); gl.uniform2f(lz.loc, sw, sh); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    return lz.c;
  } catch (e) { lz.failed = true; toast('Video enhance is not available here (' + (e?.message || e) + '). Detection continues without it.'); return null; }
}
let detOn = true; // "Stop detection" button
async function detect(now, meta) {
  if (!detOn || !ready || video.readyState < 2) return;
  if (cur === 'motion') { try { motionCheck(); } catch { /* ignore */ } if (!motionGate()) return; } else prevM = null;
  if (busy) return;
  busy = true;
  const frameTime = meta?.mediaTime ?? video.currentTime;
  let token = epoch;
  const t0 = performance.now();
  try {
    const size = +$('size').value;
    const tiled = Math.abs(+$('tiles').value) > 1, fw = (video.paused ? 0 : tiled ? Math.max(1920, +$('fw').value) : +$('fw').value) || video.videoWidth, k = Math.min(1, fw / video.videoWidth); // tiles enlarge parts of the frame: shrinking it first threw away the small faces they are for // frame width sent to the detector (small faces need more pixels)
    snapFrame(); // the same frame the detector sees: faces are cut out of THIS picture (the video has moved on by the time the result is back)
    if (sceneChanged() || frameTime < lastFrame - .01 || frameTime - lastFrame > 1 && lastFrame >= 0) {
      flushTracks(); boxes = []; token = ++epoch;
    }
    const ef = +$('enh').value || 1, big = ef > 1 ? lanczosFrame(ef) : null; // Lanczos-3 enlarged frame (Video enhance), else the plain frame
    const bmp = big ? await createImageBitmap(big) : await createImageBitmap(video, { resizeWidth: Math.round(video.videoWidth * k), resizeHeight: Math.round(video.videoHeight * k) });
    const r = await call(eng[workerOf(cur)].w, { type: 'detect', bitmap: bmp, opts: { epoch: token, inputSize: size, minConfidence: +$('conf').value, tiles: +$('tiles').value, minFace: +$('minface').value } }, [bmp]);
    if (epoch !== token || !detOn) return;
    detMs = r.ms; nTargets = r.targets ?? -1; const t1 = performance.now();
    if (lastDone) detFps = 0.8 * detFps + 0.2 * (1000 / (t1 - lastDone));
    lastDone = t1; lag = t1 - t0;
    lastFrame = frameTime;
    boxes = track(boxes, r.faces, $('smooth').checked);
    sfaceTick(); identify(); capture(); refreshLabels();
  } catch (e) { stats.textContent = 'detect failed: ' + e.message; }
  finally { busy = false; }
}

let tidCount = 0;
const lost = [];
function resetScene() {
  epoch++; scenePixels = null; lastFrame = -1; boxes = []; lost.length = 0;
  clearTimeout(pauseRegTimer); pauseRegAt = -1; pausedKey = '';
  refreshLabels();
}
function invalidateEdits() {
  $('review').replaceChildren(); revision++; undo = null; saveQueue.length = 0;
  for (const b of boxes) if (b.cap) b.cap.done = false;
}
function switchSource() {
  invalidateEdits(); resetScene(); clearTimeout(cleanTimer);
  for (const set of Object.values(diag)) set.clear();
  Object.assign(autoStat,{added:0,updated:0,skipped:0}); dirty = false;
  $('addHint').textContent = 'Uncertain matches show a question mark. Double-click a photo to review it.';
}
function fresh(n, blocked = new Set()) {
  return { x:n.x, y:n.y, w:n.w, h:n.h, lm:n.lm, score:n.score, yaw:n.yaw, pitch:n.pitch,
    stale:!!n.stale, tid:++tidCount, pid:null, tries:0, nextTry:0, verifyAt:0, blocked,
    state:{ id:null }, peers:new Set() };
}
function restartTrack(t, blocked) {
  t.state.cancelled = true;
  const b = fresh(t, blocked);
  boxes[boxes.indexOf(t)] = b;
  refreshLabels();
  return b;
}
function track(old, next, smooth) {
  const now = performance.now(), pairs = [];
  next.forEach((n,j) => old.forEach((o,i) => {
    const size = Math.max(n.w,n.h), ratio = n.w*n.h / Math.max(1e-6,o.w*o.h);
    const d = Math.hypot(o.x+o.w/2-n.x-n.w/2,o.y+o.h/2-n.y-n.h/2) / size;
    if (d < .75 && ratio > .4 && ratio < 2.5) pairs.push({d,i,j});
  }));
  pairs.sort((a,b) => a.d-b.d);
  const used = new Set(), got = new Map();
  for (const pair of pairs) if (!used.has(pair.i) && !got.has(pair.j)) {
    used.add(pair.i); got.set(pair.j,pair);
  }
  const out = next.map((n,j) => {
    const pair = got.get(j);
    if (!pair) return fresh(n);
    const {i,d} = pair, o = old[i];
    const ambiguous = pairs.some(p => p !== pair && (p.i === i || p.j === j) && p.d < d+.16);
    if (o.stale && !n.stale || d > .55 || ambiguous && (o.pid || o.upid)) {
      finalize(o); return fresh(n);
    }
    // Smooth the rectangle only. Recognition always uses the actual detection.
    const a = smooth ? .6 : 1;
    const display = o.display || o;
    return {...o,...n,stale:!!n.stale,display:{
      x:display.x+(n.x-display.x)*a,y:display.y+(n.y-display.y)*a,
      w:display.w+(n.w-display.w)*a,h:display.h+(n.h-display.h)*a }};
  });
  old.forEach((o,i) => { if (!used.has(i)) { finalize(o); lost.push({t:o,at:now}); } });
  while (lost.length && now-lost[0].at >= 250) lost.shift();
  // Remember simultaneous track IDs even when queued recognition finishes after they leave.
  for (const b of out) if (!b.stale) for (const other of out) if (b !== other && !other.stale) b.peers.add(other.state);
  return out;
}

// ---- people (the face library) ------------------------------------------------------------------------------------------
const LS = 'fdo.people.v1', LSET = 'fdo.settings.v1', NOPHOTO = 'data:image/svg+xml,' + encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48"><rect width="48" height="48" fill="#333"/><circle cx="24" cy="19" r="8" fill="#666"/><rect x="10" y="30" width="28" height="12" rx="6" fill="#666"/></svg>');
// default = PRIVATE: nothing about faces is stored on disk unless the user turns "Remember" on
let opts = { remember: false, thumbs: false, history: false };
try { opts = { ...opts, ...JSON.parse(localStorage.getItem(LSET) || '{}') }; } catch { /* defaults */ }
let people = []; if (opts.remember) { try { people = JSON.parse(localStorage.getItem(LS) || '[]'); } catch { people = []; } } else localStorage.removeItem(LS);
// Registered faces are grouped PER VIDEO PLAY ("<video name> - <date>", then (1), (2) when the same video is played again). A group never matches, merges
// with or changes the people of another group. Only the current group is searched when a face is recognised.
const LG = 'fdo.groups.v1'; let groups = [], curGroup = null; const collapsed = new Set();
if (opts.remember) { try { groups = JSON.parse(localStorage.getItem(LG) || '[]'); } catch { groups = []; } } else localStorage.removeItem(LG);
if (!Array.isArray(groups)) groups = [];
if (people.some((p) => !p.g || !groups.some((g) => g.id === p.g))) { if (!groups.some((g) => g.id === 'g0')) groups.push({ id: 'g0', title: 'Earlier faces', base: 'Earlier faces', at: 0 }); for (const p of people) if (!p.g || !groups.some((g) => g.id === p.g)) p.g = 'g0'; }
const groupPeople = (g = curGroup) => people.filter((p) => p.g === g);
function newGroup(name) {
  const d = new Date().toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' }), base = `${String(name || 'Video').replace(/\.[A-Za-z0-9]{1,5}$/, '')} - ${d}`, n = groups.filter((g) => g.base === base).length;
  const g = { id: 'g' + Date.now().toString(36) + Math.random().toString(36).slice(2, 5), title: n ? `${base} (${n})` : base, base, at: Date.now() }; for (const o of groups) collapsed.add(o.id); groups.push(g); curGroup = g.id; return g;
}
const strict = () => +$('strict').value;
$('strict').oninput = () => {
  $('strictValue').textContent = strict().toFixed(2);
  for (const b of boxes) {
    vote(b,null); b.human = b.sface = null; b.nextTry = b.verifyAt = b.sfNext = 0;
  }
  refreshLabels();
};
const fmt = (t) => { t = Math.max(0, Math.round(t || 0)); const h = Math.floor(t / 3600), m = Math.floor(t % 3600 / 60), s = t % 60; return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(s).padStart(2, '0'); };
const dayText = (ts) => { if (!ts) return ''; const d = new Date(ts), n = new Date(); const same = d.toDateString() === n.toDateString(); const y = new Date(n - 864e5).toDateString() === d.toDateString(); return same ? 'Today, ' + d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : y ? 'Yesterday' : d.toLocaleDateString([], { day: 'numeric', month: 'short' }); };

// ---- recent videos (history): file name, size, where you stopped. Never the video itself. -------------------------------------
const LH = 'fdo.history.v1', HMAX = 30;
let history = []; if (opts.history) { try { history = JSON.parse(localStorage.getItem(LH) || '[]'); } catch { history = []; } } else localStorage.removeItem(LH);
const sessionFiles = new Map(); // video id -> File, this session only (lets a click reopen it at once)
let curVid = null, histDirty = false;
const vidId = (f) => `${f.name}|${f.size}|${f.lastModified}`;
function saveHistory() {
  histDirty = false;
  if (!opts.history) { localStorage.removeItem(LH); return; }
  try { localStorage.setItem(LH, JSON.stringify(history.map((h) => ({ ...h, thumb: opts.thumbs ? h.thumb : '' })))); } catch { /* storage full */ }
}
// file handles (Chromium only) let a saved video reopen without asking again; kept in this app's own local database
const idb = () => new Promise((res, rej) => { const r = indexedDB.open('fdo-handles', 1); r.onupgradeneeded = () => r.result.createObjectStore('h'); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
const idbDo = async (mode, fn) => { const d = await idb(); return new Promise((res, rej) => { const t = d.transaction('h', mode), q = fn(t.objectStore('h')); t.oncomplete = () => res(q?.result); t.onerror = () => rej(t.error); }); };
const handleSave = (id, h) => idbDo('readwrite', (st) => st.put(h, id));
const handleGet = (id) => idbDo('readonly', (st) => st.get(id));
const handleDel = (id) => idbDo('readwrite', (st) => st.delete(id));
function renderHistory() {
  const box = $('history'); box.textContent = ''; const q = $('histSearch').value.trim().toLowerCase();
  const list = history.filter((h) => !q || h.name.toLowerCase().includes(q));
  if (!list.length) { const d = document.createElement('div'); d.className = 'hint'; d.style.padding = '4px 6px'; d.textContent = history.length ? 'No match.' : 'Videos you play appear here.'; box.append(d); }
  for (const h of list) {
    const c = document.createElement('div'); c.className = 'vid' + (h === curVid ? ' active' : '');
    const th = document.createElement('div'); th.className = 'th'; if (h.thumb) th.style.backgroundImage = `url(${h.thumb})`;
    th.style.setProperty('--p', h.done ? '100%' : (h.duration ? Math.min(100, h.pos / h.duration * 100) : 0) + '%');
    const du = document.createElement('i'); du.textContent = h.duration ? fmt(h.duration) : ''; th.append(du);
    const mid = document.createElement('div'); const row = document.createElement('div'); row.className = 'row';
    const nm = document.createElement('b'); nm.textContent = h.name; nm.title = h.name;
    const x = document.createElement('button'); x.className = 'x'; x.textContent = '×'; x.title = 'Remove from list';
    x.onclick = (e) => { e.stopPropagation(); history = history.filter((q2) => q2 !== h); sessionFiles.delete(h.id); handleDel(h.id).catch(() => {}); saveHistory(); renderHistory(); };
    row.append(nm, x);
    const s1 = document.createElement('small'); s1.textContent = h === curVid ? `Playing now · ${fmt(h.pos)} of ${fmt(h.duration)}` : h.done ? `${dayText(h.last)} · finished` : `${dayText(h.last)} · stopped at ${fmt(h.pos)}`;
    const s2 = document.createElement('small'); const n = h.seen.length; s2.textContent = `${n} ${n === 1 ? 'person' : 'people'} seen`;
    mid.append(row, s1, s2); c.append(th, mid); c.onclick = () => openEntry(h); box.append(c);
  }
}
$('histSearch').oninput = renderHistory;
$('histClear').onclick = () => { if (!history.length || !confirm('Remove all videos from the list? (The videos themselves are not touched.)')) return; for (const h of history) handleDel(h.id).catch(() => {}); history = history.filter((h) => h === curVid); sessionFiles.clear(); if (curVid) sessionFiles.set(curVid.id, curFile); saveHistory(); renderHistory(); };
let curFile = null;
async function pickVideo() { // -> { file, handle? } or null
  if (window.showOpenFilePicker) {
    try { const [h] = await showOpenFilePicker({ types: [{ description: 'Video', accept: { 'video/*': ['.mp4', '.m4v', '.mov', '.webm', '.mkv'] } }] }); return { file: await h.getFile(), handle: h }; }
    catch (e) { return null; }
  }
  return new Promise((res) => { const i = $('file'); i.onchange = () => { res(i.files[0] ? { file: i.files[0] } : null); i.onchange = (ev) => load(ev.target.files[0]); }; i.click(); });
}
async function openEntry(h) {
  if (h === curVid) return;
  let file = sessionFiles.get(h.id);
  if (!file && opts.history && window.showOpenFilePicker) { // a saved handle: ask permission, then open
    try { const fh = await handleGet(h.id); if (fh && (await fh.requestPermission({ mode: 'read' })) === 'granted') file = await fh.getFile(); } catch { /* fall back to asking */ }
  }
  if (!file) {
    $('histHint').textContent = `Select "${h.name}" to continue where you stopped.`;
    const r = await pickVideo(); if (!r) return;
    if (r.file.name !== h.name || r.file.size !== h.size) { if (!confirm('This is a different file from the one in the list. Open it anyway?')) return; }
    file = r.file; if (r.handle && opts.history) handleSave(vidId(file), r.handle).catch(() => {});
    if (r.file.name === h.name && r.file.size === h.size) { h.id = vidId(file); }
  }
  load(file);
}
setInterval(() => { if (histDirty) saveHistory(); }, 3000);
video.addEventListener('timeupdate', () => { if (curVid && video.currentTime > 0) { curVid.pos = video.currentTime; histDirty = true; } });
let looping = false;
const restart = () => { if (looping) return; looping = true;
  flushTracks(); boxes = []; video.currentTime = 0; video.play().catch(() => {}); setTimeout(() => { looping = false; }, 800); };
video.addEventListener('timeupdate', () => { if ($('loop').checked && !live && video.duration > 1 && !video.paused && video.currentTime >= video.duration - 0.12 && !slowOn) restart(); });
video.addEventListener('ended', () => { if ($('loop').checked && !live && hasSource()) { flushTracks(); boxes = []; video.currentTime = 0; video.play().catch(() => {}); return; } if (curVid) { curVid.done = true; curVid.pos = 0; saveHistory(); renderHistory(); } });
setInterval(() => { if (curVid && !video.paused) { const el = $('history').querySelector('.vid.active small'); if (el) el.textContent = `Playing now · ${fmt(curVid.pos)} of ${fmt(curVid.duration)}`; } }, 1000);
function markSeen(pid) { // a person was recognised (or added) in the video that is playing now
  const p = people.find((q) => q.id === pid && q.g === curGroup); if (!p) return;
  p.last = Date.now(); p.videos = p.videos || [];
  if (curVid && !p.videos.includes(curVid.id)) { p.videos.push(curVid.id); histDirty = true; peopleDirty = true; }
  if (curVid && !curVid.seen.includes(pid)) { curVid.seen.push(pid); histDirty = true; renderHistory(); }
}
let peopleDirty = false; setInterval(() => { if (peopleDirty) { peopleDirty = false; savePeople(); } }, 4000);
const newPersonId = () => 'p' + Array.from(crypto.getRandomValues(new Uint32Array(4)),n => n.toString(16).padStart(8,'0')).join('');
const personLabel = pid => {
  const p = people.find(x => x.id === pid && x.g === curGroup);
  return p ? label(p) : '';
};
function savePeople() {
  numberPeople(groups, people);
  if (opts.remember) {
    try { localStorage.setItem(LS, JSON.stringify(opts.thumbs ? people : people.map((p) => ({ ...p, thumb: p.thumb && opts.thumbs ? p.thumb : '' })))); } catch { $('addHint').textContent = 'Could not save (storage full).'; }
  } else localStorage.removeItem(LS);
  if (opts.remember) { try { localStorage.setItem(LG, JSON.stringify(groups)); } catch { /* storage full */ } } else localStorage.removeItem(LG);
  engine('human').ready.then((e) => call(e.w, { type: 'library', library: groupPeople().map((p) => ({ id: p.id, embeddings: p.embeddings })) })).catch(() => {});
}
const cardRefs = new Map(); // person id -> { card, sm }
function statusText(p) {
  const now = boxes.some((b) => !b.stale && b.pid === p.id), n = p.embeddings.length + (p.sf?.length || 0), v = (p.videos || []).length;
  const far = (p.far ? ' · far (small)' : '') + (p.locked ? ' · locked' : '');
  return `${now ? '● Seen now · ' : p.last ? 'Last seen ' + dayText(p.last) + ' · ' : ''}${n} sample${n === 1 ? '' : 's'}${v ? ` · in ${v} video${v === 1 ? '' : 's'}` : ''}${far}`;
}
function updateStatus() { for (const p of people) { const r = cardRefs.get(p.id); if (!r) continue; const now = boxes.some((b) => !b.stale && b.pid === p.id); r.card.classList.toggle('seen', now); r.sm.textContent = statusText(p); } }
let lastVisible = '';
function refreshLabels() {
  const key = boxes.map(b => b.stale ? '' : b.pid).join('|');
  if (key !== lastVisible) { lastVisible = key; updateStatus(); }
  if (video.paused) draw();
}
let selPid = null; // the person whose card is selected (Space opens it)
function renderPeople() {
  const ae = document.activeElement, ac = ae?.closest?.('#people .card');
  const keep = ac ? { pid: ac.dataset.pid, input: ae.tagName === 'INPUT', start: ae.selectionStart, end: ae.selectionEnd, val: ae.value } : null; // a refresh must not steal the name you are typing
  const box = $('people'); box.textContent = ''; cardRefs.clear(); const q = $('peopleSearch').value.trim().toLowerCase();
  $('peopleCount').textContent = `${people.length} ${people.length === 1 ? 'person' : 'people'} · ${groups.length} video${groups.length === 1 ? '' : 's'}`;
  const order = [...groups].sort((x, y) => (y.id === curGroup) - (x.id === curGroup) || y.at - x.at);
  for (const g of order) {
    const list = people.filter((p) => p.g === g.id), isCur = g.id === curGroup, open = !collapsed.has(g.id);
    const head = document.createElement('div'); head.className = 'ghead' + (isCur ? ' cur' : ''); head.style.cssText = 'display:flex;gap:6px;align-items:center;margin:8px 0 4px;font-weight:600;font-size:12px;cursor:pointer;opacity:' + (isCur ? 1 : .85);
    const t = document.createElement('span'); t.style.flex = '1'; t.style.overflow = 'hidden'; t.style.textOverflow = 'ellipsis'; t.style.whiteSpace = 'nowrap'; t.textContent = `${open ? '▾' : '▸'} ${g.title}${isCur ? ' (playing)' : ''} · ${list.length}`; t.title = g.title;
    const gx = document.createElement('button'); gx.className = 'x'; gx.textContent = '×'; gx.title = 'Delete this video\'s faces';
    gx.onclick = (ev) => { ev.stopPropagation(); if (!confirm(`Delete "${g.title}" and its ${list.length} faces?`)) return; invalidateEdits(); if (curGroup === g.id) resetScene(); const gone = new Set(list.map((p) => p.id)); people = people.filter((p) => p.g !== g.id); groups = groups.filter((x) => x !== g); if (curGroup === g.id) curGroup = null; for (const b of boxes) if (gone.has(b.pid)) b.pid = null; for (const h of history) h.seen = h.seen.filter((id) => !gone.has(id)); savePeople(); saveHistory(); renderPeople(); renderHistory(); };
    head.onclick = () => { if (collapsed.has(g.id)) collapsed.delete(g.id); else collapsed.add(g.id); renderPeople(); };
    head.append(t, gx); box.append(head); if (!open) continue;
    list.forEach((p, i) => {
      if (q && !label(p).toLowerCase().includes(q)) return;
      const c = document.createElement('div'); c.className = 'card' + (p.id === selPid ? ' sel' : ''); c.tabIndex = 0; c.dataset.pid = p.id; c.title = 'Space: open and magnify';
      c.onfocus = () => { selPid = p.id; box.querySelectorAll('.card.sel').forEach((e) => e.classList.remove('sel')); c.classList.add('sel'); };
      c.onclick = (e) => { if (!e.target.closest('input,button')) c.focus(); };
      const im = document.createElement('img'); im.src = p.thumb || NOPHOTO; im.alt = ''; im.ondblclick = () => openDetail(p.id);
      const mid = document.createElement('div'); const inp = document.createElement('input'); inp.placeholder = `Face ${p.num}`; inp.value = p.name || ''; inp.maxLength = 60;
      inp.onchange = () => { p.name = inp.value.trim(); savePeople(); refreshLabels(); };
      const sm = document.createElement('small'); sm.textContent = statusText(p);
      mid.append(inp, sm);
      const x = document.createElement('button'); x.className = 'x'; x.textContent = '×'; x.title = 'Delete this person';
      x.onclick = () => { forgetPerson(p); people = people.filter((q2) => q2 !== p); for (const b of boxes) if (b.pid === p.id) b.pid = null; for (const h of history) h.seen = h.seen.filter((id) => id !== p.id); savePeople(); saveHistory(); renderPeople(); renderHistory(); };
      c.append(im, mid, x); box.append(c); cardRefs.set(p.id, { card: c, sm });
    });
  }
  if (keep) { const c = box.querySelector(`.card[data-pid="${keep.pid}"]`); if (c) { if (keep.input) { const i = c.querySelector('input'); i.value = keep.val; i.focus(); try { i.setSelectionRange(keep.start, keep.end); } catch { /* ignore */ } } else c.focus({ preventScroll: true }); } }
  updateStatus();
}
$('peopleSearch').oninput = renderPeople;

// ---- detail view: the photo magnified + the data of one person ---------------------------------------------------------------
const detail = $('detail'); let detailPid = null;
function comparePhoto() {
  const q = people.find(p => p.id === $('dMergeWith').value);
  $('dCompare').hidden = !q || $('dMergeRow').style.display === 'none';
  $('dCompare').src = q?.thumb || NOPHOTO;
  $('dCompare').title = q ? label(q) : '';
  $('dMerge').disabled = !q;
}
$('dMergeWith').onchange = comparePhoto;
function openDetail(pid) {
  const p = people.find((q) => q.id === pid); if (!p) return;
  detailPid = pid; selPid = pid;
  $('dImg').src = p.thumb || NOPHOTO; $('dName').value = p.name || ''; $('dName').placeholder = `Face ${p.num}`;
  const vids = (p.videos || []).map((id) => history.find((h) => h.id === id)?.name || 'a video');
  const now = boxes.some((b) => !b.stale && b.pid === p.id);
  $('dInfo').textContent = [`Face ${p.num}`, now ? 'Seen now' : p.last ? 'Last seen ' + dayText(p.last) : '', vids.join(', ')].filter(Boolean).join(' · ');
  $('dMergeWith').replaceChildren(new Option('Choose a face…',''));
  for (const q of groupPeople(p.g)) if (q !== p && !q.locked && !distinct.has(dkey(p.id,q.id))) {
    $('dMergeWith').add(new Option(label(q), q.id));
  }
  $('dMergeRow').style.display = !p.locked && $('dMergeWith').length > 1 ? 'flex' : 'none';
  comparePhoto();
  $('dLock').checked = !!p.locked;
  $('dUndo').hidden = undo?.a !== p;
  $('dSplit').disabled = !now || !autoOn();
  $('dSplit').dataset.tid = boxes.find(b => !b.stale && b.pid === pid)?.tid || '';
  renderSamples(p);
  if (!detail.open) detail.showModal();
}
function stepDetail(d) { const i = people.findIndex((q) => q.id === detailPid); if (i < 0 || !people.length) return; openDetail(people[(i + d + people.length) % people.length].id); }
$('dName').onchange = () => { const p = people.find((q) => q.id === detailPid); if (p) { p.name = $('dName').value.trim(); savePeople(); renderPeople(); refreshLabels(); } };
$('dClose').onclick = () => detail.close();
const distinct = new Set();
const dkey = (a,b) => JSON.stringify([a,b].sort());
function forgetPerson(p) {
  invalidateEdits();
  for (const t of [...boxes]) if (t.pid === p.id || t.upid === p.id) restartTrack(t);
}
function renderSamples(p) {
  const list = $('dSamples'); list.replaceChildren();
  const total = p.embeddings.length + (p.sf?.length || 0);
  $('dCount').textContent = `Review Samples (${total})`;
  for (const key of ['embeddings','sf']) (p[key] || []).forEach((sample,i) => {
    const row = document.createElement('div'), remove = document.createElement('button');
    const photo = previews.get(sample);
    if (photo) { const img = new Image(); img.src = photo; img.alt = ''; row.append(img); }
    const title = (key === 'sf' ? 'SFace ' : 'Human ') + (i+1);
    row.append(document.createTextNode(title + (i ? '' : ' · reference') + (photo ? '' : ' · no preview')));
    remove.textContent = 'Remove'; remove.disabled = !!p.locked || total <= 1;
    remove.onclick = () => {
      const index = p[key].indexOf(sample);
      if (index < 0 || p.locked || !confirm('Remove ' + title + ' from ' + label(p) + '?')) return;
      invalidateEdits(); p[key].splice(index,1);
      savePeople(); renderPeople(); openDetail(p.id);
    };
    row.append(remove); list.append(row);
  });
}
// Previews stay in memory, even when recognition data is saved.
const previews = new WeakMap();
$('dLock').onchange = () => {
  const p = people.find(p => p.id === detailPid); if (!p) return;
  $('review').replaceChildren(); p.locked = $('dLock').checked; savePeople(); renderPeople(); openDetail(p.id);
};
$('dSplit').onclick = () => {
  const t = boxes.find(b => !b.stale && b.pid === detailPid && b.tid === +$('dSplit').dataset.tid);
  if (!t || !autoOn()) { $('dInfo').textContent = 'Pause on the face and reopen its card.'; return; }
  const blocked = new Set(t.blocked); blocked.add(t.pid);
  const b = restartTrack(t, blocked); b.separate = true; pauseRegAt = -1;
  detail.close(); pausedKey = ''; schedulePausedReg();
  $('addHint').textContent = 'Recording the visible face separately. The previous record is unchanged.';
};
$('dMerge').onclick = () => {
  const a = people.find(p => p.id === detailPid), b = people.find(p => p.id === $('dMergeWith').value);
  if (!a || !b || a === b || a.g !== b.g || a.locked || b.locked || distinct.has(dkey(a.id,b.id))
    || boxes.some(t => t.pid === a.id) && boxes.some(t => t.pid === b.id)) {
    $('dInfo').textContent = 'These records cannot be merged.'; return;
  }
  if (!confirm('Merge ' + label(b) + ' into ' + label(a) + '?')) return;
  invalidateEdits();
  undo = {a,b,original:{...a},index:people.indexOf(b), entries:history.filter(h => h.seen.includes(b.id)).map(h => [h,h.seen.includes(a.id)]),
    tracks:boxes.filter(t => t.pid === b.id).map(t => t.tid), added:[]};
  for (const q of groupPeople(a.g)) if (distinct.has(dkey(b.id,q.id)) && !distinct.has(dkey(a.id,q.id))) {
    distinct.add(dkey(a.id,q.id)); undo.added.push(dkey(a.id,q.id));
  }
  a.embeddings = [...a.embeddings,...b.embeddings]; a.sf = [...(a.sf || []),...(b.sf || [])];
  a.videos = [...new Set([...(a.videos || []),...(b.videos || [])])]; a.name ||= b.name;
  a.last = Math.max(a.last || 0,b.last || 0);
  if (!a.thumb) a.thumb = b.thumb;
  for (const [h] of undo.entries) h.seen = [...new Set(h.seen.map(id => id === b.id ? a.id : id))];
  for (const t of boxes) if (t.pid === b.id) t.pid = t.state.id = a.id;
  people.splice(undo.index,1);
  savePeople(); saveHistory(); renderPeople(); renderHistory(); refreshLabels(); openDetail(a.id);
};
$('dUndo').onclick = () => {
  if (!undo || undo.a.id !== detailPid) return;
  const {a,b,original,index,entries,tracks,added} = undo;
  invalidateEdits(); Object.assign(a,original); people.splice(index,0,b);
  for (const [h,hadA] of entries) h.seen = [...new Set([...h.seen.filter(id => hadA || id !== a.id),b.id])];
  for (const k of added) distinct.delete(k);
  for (const t of boxes) if (t.pid === a.id) {
    if (tracks.includes(t.tid)) t.pid = t.state.id = b.id;
    else restartTrack(t);
  }
  savePeople(); saveHistory(); renderPeople(); renderHistory(); refreshLabels(); openDetail(a.id);
};
$('dDel').onclick = () => { const p = people.find((q) => q.id === detailPid); if (!p || !confirm('Delete this person?')) return; forgetPerson(p); people = people.filter((q) => q !== p); for (const b of boxes) if (b.pid === p.id) b.pid = null; for (const h of history) h.seen = h.seen.filter((id) => id !== p.id); detail.close(); savePeople(); saveHistory(); renderPeople(); renderHistory(); };
detail.addEventListener('close', () => { const c = $('people').querySelector(`.card[data-pid="${detailPid}"]`); if (c) c.focus({ preventScroll: true }); });

// ---- keyboard: Space = play / pause the video; with a person's card selected, Space opens that person ----------------------------------
// ---- speed. 0.5x and up: the browser's own playback rate. Slower (0.10 / 0.15 / 0.25x): the app plays the video itself, one real frame
// at a time with a pause between frames. (Mac/Safari video only goes down to 0.5x, so this works the same on every system.)
let speed = 1, slowOn = false, slowRun = false, slowToken = 0, rateSelf = false;
const isSlow = () => speed < 0.5;
function markSpeed() { $('speed').value = String(speed); document.querySelectorAll('#speedbar button').forEach((b) => b.classList.toggle('on', +b.dataset.s === speed)); }
function setSpeed(r) {
  speed = r; markSpeed(); slowToken++; slowRun = false;
  rateSelf = true; video.playbackRate = isSlow() ? 1 : r; rateSelf = false;
  if (isSlow()) { if (!video.paused) { video.pause(); slowOn = true; slowLoop(); } else if (slowOn) slowLoop(); }
  else if (slowOn) { slowOn = false; video.play().catch(() => {}); }
}
async function slowLoop() {
  const my = ++slowToken; slowOn = true; slowRun = true;
  if (video.readyState < 1) await new Promise((r) => video.addEventListener('loadedmetadata', r, { once: true })); // (duration not known yet)
  if (video.currentTime >= video.duration - 0.01 && !$('loop').checked) { slowOn = false; slowRun = false; flushTracks(); return; }
  if (video.currentTime >= video.duration - 0.01) video.currentTime = 0;
  while (my === slowToken && slowOn) {
    const t0 = performance.now(), target = Math.min(video.duration || 1e9, video.currentTime + frameDur);
    await new Promise((res) => { video.addEventListener('seeked', res, { once: true }); video.currentTime = target; });
    if (my !== slowToken || !slowOn) break;
    if (target >= (video.duration || 0) - 0.01) { if ($('loop').checked) { await new Promise((res) => { video.addEventListener('seeked', res, { once: true }); video.currentTime = 0; }); continue; } slowOn = false; break; }
    await new Promise((r) => setTimeout(r, Math.max(30, frameDur / speed * 1000 - (performance.now() - t0))));
  }
  if (my === slowToken) { slowRun = false; if (!slowOn) flushTracks(); }
}
function slowPause() { slowOn = false; slowToken++; slowRun = false; flushTracks(); }
// loop: the video starts again by itself; detection, recognition and recording just carry on (each pass also recognises people saved in the pass before)
const applyLoop = () => { video.loop = false; }; // (the browser's own loop attribute stops playback in some engines; the app restarts the video itself, see 'ended')
$('loop').onchange = () => { applyLoop(); $('loop').blur(); };
video.addEventListener('loadedmetadata', applyLoop);
$('speed').onchange = () => { setSpeed(+$('speed').value); $('speed').blur(); };
document.querySelectorAll('#speedbar button').forEach((b) => { b.onclick = () => { setSpeed(+b.dataset.s); b.blur(); }; });
// the video's own play button / speed menu: keep everything in step
video.addEventListener('play', () => { if (isSlow() && !live) { video.pause(); if (!slowOn) slowLoop(); } });
video.addEventListener('ratechange', () => { if (rateSelf) return; const r = video.playbackRate; if (isSlow() && r !== 1) { /* menu picked a normal speed */ } if ([0.5, 1, 1.25, 1.5, 2].includes(r) || r !== 1) { speed = r; slowOn = false; slowToken++; slowRun = false; $('speed').value = [0.5, 1].includes(r) ? String(r) : '1'; document.querySelectorAll('#speedbar button').forEach((b) => b.classList.toggle('on', +b.dataset.s === r)); } });
video.addEventListener('loadedmetadata', () => { rateSelf = true; video.playbackRate = isSlow() ? 1 : speed; rateSelf = false; });
// ---- frame stepping: ← → = one frame; hold = faster and faster -----------------------------------------------------------------
let frameDur = 1 / 30, holdN = 0;
if (video.requestVideoFrameCallback) { let lastM = null; const f = (_, md) => { if (lastM !== null && md.mediaTime > lastM && md.mediaTime - lastM < 0.2) frameDur = md.mediaTime - lastM; lastM = md.mediaTime; video.requestVideoFrameCallback(f); }; video.requestVideoFrameCallback(f); }
function stepFrames(dir, repeat) {
  if (!hasSource() || live) return;
  if (slowOn) slowPause();
  if (!video.paused) video.pause();
  holdN = repeat ? holdN + 1 : 0;
  const n = holdN < 4 ? 1 : holdN < 10 ? 2 : holdN < 20 ? 4 : holdN < 35 ? 8 : 16; // a quick press = 1 frame; holding speeds up
  const t = video.currentTime + dir * n * frameDur;
  video.currentTime = Math.min(Math.max(0, t), video.duration || t);
}
function togglePlay() { if (!hasSource()) return;
  if (isSlow() && !live) { if (slowOn) slowPause(); else slowLoop(); return; }
  if (video.paused) video.play().catch(() => {}); else video.pause(); }
// ---- zoom the video (+ / - keys, buttons, trackpad pinch or Ctrl+wheel; drag to move when zoomed; 0 = reset). The face boxes zoom with the picture. ----
let zoom = 1, zx = 0, zy = 0; const wrapEl = $('wrap'), stageEl = $('stage');
function applyZoom() {
  const w = wrapEl.offsetWidth, h = wrapEl.offsetHeight, mx = (zoom - 1) * w / 2, my = (zoom - 1) * h / 2;
  zx = Math.max(-mx, Math.min(mx, zx)); zy = Math.max(-my, Math.min(my, zy)); if (zoom <= 1) { zx = 0; zy = 0; }
  wrapEl.style.transform = zoom === 1 ? '' : `translate(${zx}px, ${zy}px) scale(${zoom})`; stageEl.classList.toggle('zoomed', zoom > 1); $('zVal').textContent = Math.round(zoom * 100) + '%';
}
function setZoom(z, px = 0, py = 0) { z = Math.max(1, Math.min(8, z)); const k = z / zoom; zx = px - (px - zx) * k; zy = py - (py - zy) * k; zoom = z; applyZoom(); }
$('zIn').onclick = () => setZoom(zoom * 1.25); $('zOut').onclick = () => setZoom(zoom / 1.25); $('zVal').onclick = () => setZoom(1);
stageEl.addEventListener('wheel', (e) => { if (!e.ctrlKey) return; e.preventDefault(); const r = stageEl.getBoundingClientRect(); setZoom(zoom * Math.exp(-e.deltaY * 0.01), e.clientX - (r.left + r.width / 2), e.clientY - (r.top + r.height / 2)); }, { passive: false });
let pan = null, panMoved = false;
stageEl.addEventListener('pointerdown', (e) => { if (zoom <= 1 || e.button !== 0 || e.target.closest('#speedbar, #region, #toast')) return; const r = video.getBoundingClientRect(); if (e.target === video && e.clientY > r.bottom - 60) return; pan = { x: e.clientX, y: e.clientY, zx, zy }; panMoved = false; });
addEventListener('pointermove', (e) => { if (!pan) return; const dx = e.clientX - pan.x, dy = e.clientY - pan.y; if (!panMoved && Math.hypot(dx, dy) < 4) return; panMoved = true; stageEl.classList.add('panning'); zx = pan.zx + dx; zy = pan.zy + dy; applyZoom(); });
addEventListener('pointerup', () => { if (pan) { pan = null; stageEl.classList.remove('panning'); setTimeout(() => { panMoved = false; }, 0); } });
stageEl.addEventListener('click', (e) => { if (panMoved) { e.stopPropagation(); e.preventDefault(); } }, true); // a drag must not pause / play the video
new ResizeObserver(applyZoom).observe(stageEl);
addEventListener('keydown', (e) => {
  const t = e.target, typing = t instanceof HTMLElement && (t.matches('input:not([type=checkbox]):not([type=range]), textarea, select') || t.isContentEditable);
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (detail.open) { // the detail view is open
    if (e.key === ' ' && t.closest?.('button,summary,input')) return;
    if (e.key === ' ' && !typing) { e.preventDefault(); detail.close(); }
    else if ((e.key === 'ArrowRight' || e.key === 'ArrowLeft') && !typing) { e.preventDefault(); stepDetail(e.key === 'ArrowRight' ? 1 : -1); }
    return;
  }
  if (document.querySelector('dialog[open]') || typing) return;
  if (e.key === '+' || e.key === '=') { e.preventDefault(); setZoom(zoom * 1.25); return; }
  if (e.key === '-' || e.key === '_') { e.preventDefault(); setZoom(zoom / 1.25); return; }
  if (e.key === '0') { e.preventDefault(); setZoom(1); return; }
  if ((e.key === 'ArrowRight' || e.key === 'ArrowLeft') && !(t instanceof HTMLElement && t.matches('input[type=range], select'))) { e.preventDefault(); stepFrames(e.key === 'ArrowRight' ? 1 : -1, e.repeat); return; }
  const card = t instanceof HTMLElement ? t.closest('#people .card') : null;
  if (card && (e.key === ' ' || e.key === 'Enter')) { e.preventDefault(); openDetail(card.dataset.pid); return; }
  if (card && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) { e.preventDefault(); const cs = [...$('people').querySelectorAll('.card')], i = cs.indexOf(card), n = cs[i + (e.key === 'ArrowDown' ? 1 : -1)]; if (n) n.focus(); return; }
  if (e.key === ' ' && !(t instanceof HTMLElement && t.closest('button, a, label, aside'))) { e.preventDefault(); togglePlay(); } // (a focused button keeps its own Space)
});
addEventListener('keyup', (e) => { holdN = 0; if (e.key === ' ' && e.target === video) e.preventDefault(); });
$('delAll').onclick = () => { if (!people.length || !confirm('Delete all saved people?')) return; switchSource(); distinct.clear(); people = []; groups = groups.filter((g) => g.id === curGroup); for (const b of boxes) b.pid = null; for (const h of history) h.seen = []; savePeople(); saveHistory(); renderPeople(); renderHistory(); };

function thumbOf(canvas, f) { // a square crop of the face (a little wider than the box), up to 256 px: shown small in the list, magnified in the detail view
  const W = canvas.width, H = canvas.height, side = Math.max(f.w * W, f.h * H) * 1.15, cx = (f.x + f.w / 2) * W, cy = (f.y + f.h / 2) * H;
  const out = Math.max(96, Math.min(256, Math.round(side)));
  const t = document.createElement('canvas'); t.width = t.height = out;
  const sd = Math.min(side, W, H), sx = Math.min(Math.max(0, cx - sd / 2), W - sd), sy = Math.min(Math.max(0, cy - sd / 2), H - sd); // kept inside the picture: no black bars
  t.getContext('2d').drawImage(canvas, sx, sy, sd, sd, 0, 0, out, out);
  return t.toDataURL('image/jpeg', 0.88);
}
function updateAddButton() {
  const can = hasSource() && video.readyState >= 2 && (video.paused || video.ended);
  $('addFaces').disabled = !can;
}
for (const t of ['play', 'pause', 'ended', 'loadeddata', 'seeked']) video.addEventListener(t, updateAddButton);
$('addFaces').onclick = async () => {
  const token = epoch, rev = revision; if (!curGroup) return; const btn = $('addFaces'); btn.disabled = true; $('addHint').textContent = 'Reading faces…';
  try {
    const c = document.createElement('canvas'); c.width = video.videoWidth; c.height = video.videoHeight; c.getContext('2d').drawImage(video, 0, 0);
    const e = await engine('human').ready;
    const bmp = await createImageBitmap(c);
    const r = await call(e.w, { type: 'embed', bitmap: bmp, minConfidence: +$('conf').value }, [bmp]);
    if (token !== epoch || rev !== revision || !curGroup) return updateAddButton();
    let added = 0, known = 0;
    const extra = new Map();
    for (const f of r.faces) {
      extra.set(f,await verifyCrop(verificationCrop(f,c)));
      if (token !== epoch || rev !== revision || !curGroup) return updateAddButton();
    }
    // two faces in the same frame are always two different people: a person can be matched by ONE face only (the closest);
    // any other face that resembles the same person is added as a separate, new person
    const used = new Set();
    for (const f of [...r.faces].sort((x, y) => (y.match.sim || 0) - (x.match.sim || 0))) {
      const m = f.match;
      const t = boxes.filter(b => !b.stale && Math.hypot(b.x+b.w/2-f.x-f.w/2,b.y+b.h/2-f.y-f.h/2) < .35*Math.max(f.w,f.h))[0];
      if (t?.pid && !used.has(t.pid)) { used.add(t.pid); known++; continue; }
      const sf = extra.get(f), sm = sf && sfMatch(sf), id = candidate(m,sm,strict());
      if (!id && (humanOK(m,strict()) || sfOK(sm,strict()))) continue;
      if (id && !used.has(id) && groupPeople().some(p => p.id === id) && (!t || allowed(t,id))) {
        used.add(id); known++; if (t) vote(t,id,lastFrame); continue;
      }
      const np = {id:newPersonId(),name:'',embeddings:[f.embedding],thumb:thumbOf(c,f),videos:[],last:0,g:curGroup};
      if (sf) { np.sf = [{e:sf,q:0}]; previews.set(np.sf[0],np.thumb); }
      previews.set(f.embedding,np.thumb); people.push(np); used.add(np.id); added++; markSeen(np.id);
      if (t) bindTrack(t,np.id);
    }
    for (const a of used) for (const b of used) if (a !== b) distinct.add(dkey(a,b));
    dirty = true;
    savePeople(); renderPeople(); refreshLabels();
    $('addHint').textContent = r.faces.length ? `${added} new, ${known} already known. Type a name under a face.` : 'No clear face found in this frame.';
  } catch (err) { $('addHint').textContent = 'Failed: ' + err.message; }
  updateAddButton();
};
// ---- settings / privacy ---------------------------------------------------------------------------------------------------
const dlg = $('settings');
$('gear').onclick = () => { $('optRemember').checked = opts.remember; $('optThumbs').checked = opts.thumbs; $('optHistory').checked = opts.history; $('optThumbs').disabled = !(opts.remember || opts.history); $('wipeMsg').textContent = ''; dlg.showModal(); };
$('settingsClose').onclick = () => dlg.close();
function saveOpts() { try { localStorage.setItem(LSET, JSON.stringify(opts)); } catch { /* ignore */ } savePeople(); saveHistory(); if (!opts.history) { try { indexedDB.deleteDatabase('fdo-handles'); } catch { /* none */ } } }
$('optRemember').onchange = (e) => { opts.remember = e.target.checked; $('optThumbs').disabled = !(opts.remember || opts.history); saveOpts(); };
$('optHistory').onchange = (e) => { opts.history = e.target.checked; $('optThumbs').disabled = !(opts.remember || opts.history); saveOpts(); };
$('optThumbs').onchange = (e) => { opts.thumbs = e.target.checked; saveOpts(); };
/** remove EVERYTHING this tool keeps: people, settings, browser storage, caches; and the faces held in memory */
$('wipe').onclick = async () => {
  if (!confirm('Remove all data?\n\nThis deletes every saved person and setting, clears this tool\'s storage and caches, and closes the video. It cannot be undone.')) return;
  const done = [];
  switchSource(); distinct.clear(); people = []; groups = []; curGroup = null; localStorage.removeItem(LG); history = []; curVid = null; curFile = null; sessionFiles.clear(); for (const b of boxes) b.pid = null; boxes = []; renderPeople(); renderHistory(); done.push('people and video list in memory');
  try { const e = await engine('human').ready; await call(e.w, { type: 'library', library: [] }); done.push('face data in the recognition engine'); } catch { /* worker not running */ }
  try { localStorage.clear(); sessionStorage.clear(); done.push('saved people and settings'); } catch { /* blocked */ }
  try { for (const k of await caches.keys()) await caches.delete(k); done.push('caches'); } catch { /* none */ }
  try { for (const d of (await indexedDB.databases?.()) || []) if (d.name) indexedDB.deleteDatabase(d.name); done.push('local databases'); } catch { /* none */ }
  try { for (const r of await navigator.serviceWorker?.getRegistrations?.() || []) await r.unregister(); } catch { /* none */ }
  opts = { remember: false, thumbs: false, history: false }; $('optRemember').checked = false; $('optHistory').checked = false; $('optThumbs').checked = false; $('optThumbs').disabled = true;
  stopCapture(); if (url) { URL.revokeObjectURL(url); url = ''; } video.removeAttribute('src'); video.load(); $('drop').classList.remove('hide'); updateAddButton();
  $('addHint').textContent = 'All data removed.'; $('wipeMsg').textContent = 'Removed: ' + done.join(', ') + '.';
};

$('wipe2').onclick = () => $('wipe').click();

// ---- export / import of the database (a file YOU choose; contains face data, so keep it private) ----------------------------
$('exportDb').onclick = () => {
  if (!people.length) { $('addHint').textContent = 'Nothing to export yet.'; return; }
  if (!confirm('The exported file contains numeric face data' + (opts.thumbs ? ' and small photos' : '') + ' of the people in this database.\n\nKeep it private. Save it now?')) return;
  const data = { format: 'fdo-people-v1', exported: new Date().toISOString(), people: people.map((p) => ({ id: p.id, name: p.name || '', group:p.g, num:p.num, locked:!!p.locked, embeddings: p.embeddings, sf: (p.sf || []).map((x) => ({ e: x.e })), thumb: opts.thumbs ? p.thumb || '' : '' })) };
  const a = document.createElement('a'); const u = URL.createObjectURL(new Blob([JSON.stringify(data)], { type: 'application/json' }));
  a.href = u; a.download = 'face-database.json'; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(u), 2000);
  $('addHint').textContent = 'Exported to the file you chose. It is not uploaded anywhere.';
};
$('importDb').onclick = () => $('importFile').click();
$('importFile').onchange = async (e) => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return;
  try {
    const d = JSON.parse(await f.text()); if (d.format !== 'fdo-people-v1' || !Array.isArray(d.people)) throw new Error('not a face database file');
    let n = 0; const imported = new Map(); const newGroupKeep = (nm) => { const keep = curGroup; const g = newGroup(nm); curGroup = keep; return g.id; };
    for (const p of d.people.slice(0, 500)) {
      const emb = (Array.isArray(p.embeddings) ? p.embeddings : []).filter((v) => Array.isArray(v) && v.length >= 64 && v.length <= 4096 && v.every((x) => typeof x === 'number')).slice(0, 8);
      const sfi = (Array.isArray(p.sf) ? p.sf : []).filter((x) => Array.isArray(x?.e) && x.e.length === 128 && x.e.every((v) => typeof v === 'number')).slice(0, 10).map((x) => ({ e: x.e, q: 0 }));
      if ((!emb.length && !sfi.length) || people.some((q) => q.id === p.id) || people.length >= 500) continue;
      if (!imported.has(p.group)) imported.set(p.group,newGroupKeep('Imported'));
      const impG = imported.get(p.group);
      const num = Number.isSafeInteger(p.num) && p.num > 0 && p.num < 1000000 && !groupPeople(impG).some(x => x.num === p.num) ? p.num : undefined;
      people.push({ id: typeof p.id === 'string' && /^[a-zA-Z0-9_-]{1,40}$/.test(p.id) ? p.id : newPersonId(), num, locked:!!p.locked, name: String(p.name || '').slice(0, 60), g: impG, embeddings: emb, sf: sfi, thumb: typeof p.thumb === 'string' && p.thumb.startsWith('data:image/') ? p.thumb : '', videos: [], last: 0 }); n++;
    }
    savePeople(); renderPeople(); $('addHint').textContent = `Imported ${n} ${n === 1 ? 'person' : 'people'}.`;
  } catch (err) { $('addHint').textContent = 'Import failed: ' + err.message; }
};

savePeople(); renderPeople(); renderHistory(); // (sends the saved library to the recognition worker)

// SFace averages aligned observations within one uninterrupted track.
const cosine = (a, b) => { let t = 0; for (let i = 0; i < a.length; i++) t += a[i] * b[i]; return t; };
function sfMean(b) { if (!b.sf || !b.sf.n) return null; let t = 0; for (const v of b.sf.sum) t += v * v; t = Math.sqrt(t) || 1; return Array.from(b.sf.sum, (v) => v / t); }
function sfMatch(mean, skip) { // best / runner-up person by SFace
  let best = null, bs = -1, second = -1;
  for (const p of groupPeople()) { if (!p.sf?.length || p === skip) continue; let t = -1; for (const e of p.sf) t = Math.max(t, cosine(mean, e.e)); if (t > bs) { second = bs; bs = t; best = p; } else if (t > second) second = t; }
  return best ? { p: best, sim: bs, second: Math.max(0, second) } : null;
}
// Cleanup only removes unusable data. Similarities are suggestions for human review.
let dirty = false, cleanBusy = false;
async function cleanup(manual) {
  if (cleanBusy || !ready || !curGroup || (!manual && !dirty)) return;
  const group = curGroup, rev = revision, current = () => group === curGroup && rev === revision;
  const library = groupPeople().map(p => ({id:p.id, embeddings:p.embeddings.slice()}));
  cleanBusy = true; dirty = false; $('cleanBtn').disabled = true;
  try {
    const e = await engine('human').ready;
    const result = await call(e.w,{type:'audit',library});
    if (!current()) return;
    let removed = 0;
    for (const o of result.outliers) {
      const p = groupPeople().find(p => p.id === o.id);
      if (p && !p.locked && p !== undo?.a && o.index > 0 && p.embeddings[o.index] === library.find(x => x.id === o.id).embeddings[o.index]) {
        p.embeddings.splice(o.index,1); removed++;
      }
    }
    const empty = groupPeople().filter(p => !p.name && !p.locked && !p.embeddings.length && !p.sf?.length && !boxes.some(b => b.pid === p.id));
    if (empty.length) {
      people = people.filter(p => !empty.includes(p));
      for (const h of history) h.seen = h.seen.filter(id => !empty.some(p => p.id === id));
      saveHistory(); renderHistory();
    }
    if (removed || empty.length) { savePeople(); renderPeople(); }
    if (manual) {
      const list = groupPeople().filter(p => !p.locked);
      const {pairs} = await call(e.w,{type:'pairs',library:list.map(({id,embeddings}) => ({id,embeddings})),min:Math.max(.65,strict()-.1)});
      if (!current()) return;
      const review = $('review'); review.replaceChildren();
      const ids = new Set(pairs.map(([a,b]) => dkey(a,b)));
      for (let i=0;i<list.length;i++) for (const b of list.slice(i+1)) {
        const a = list[i], key = dkey(a.id,b.id);
        if (distinct.has(key) || !(ids.has(key) || a.sf?.some(x => b.sf?.some(y => cosine(x.e,y.e) >= .5)))) continue;
        const button = document.createElement('button');
        button.textContent = `Review ${label(a)} / ${label(b)}`;
        button.onclick = () => { openDetail(a.id); $('dMergeWith').value = b.id; comparePhoto(); };
        review.append(button);
      }
      $('addHint').textContent = `Removed ${removed} outliers and ${empty.length} empty records. ${review.childElementCount} possible duplicates. No automatic merges.`;
    }
  } catch (err) { dirty = true; if (manual) $('addHint').textContent = 'Clean-up failed: ' + err.message; }
  finally { cleanBusy = false; $('cleanBtn').disabled = false; }
}
let cleanTimer = 0;
for (const event of ['pause','ended']) video.addEventListener(event, () => {
  clearTimeout(cleanTimer);
  cleanTimer = setTimeout(() => { if (!slowRun && video.paused) cleanup(false); }, 1500);
});
$('cleanBtn').onclick = () => cleanup(true);

function allowed(b,id) {
  return (!b.separate || b.state.id === id) && available(b,id,boxes,people,curGroup) &&
    ![...b.peers].some(peer => peer.id === id);
}
function bindTrack(b,id) {
  if (b.stale || !available(b,id,boxes,people,curGroup) || [...b.peers].some(peer => peer.id === id)) return false;
  b.pid = b.state.id = id; b.upid = null; b.separate = false;
  b.verifyAt = performance.now() + 900;
  for (const peer of b.peers) if (peer.id) distinct.add(dkey(id,peer.id));
  markSeen(id); refreshLabels(); return true;
}
function observe(t,kind,match,time) {
  if (!t || t.stale) return;
  t[kind] = match;
  const id = candidate(t.human,t.sface,strict());
  const current = kind === 'human' ? (humanOK(match,strict()) && match.id) : (sfOK(match,strict()) && match.p.id);
  if (t.pid) {
    const mine = kind === 'human' ? match?.sims?.[t.pid] : null;
    const known = people.find(p => p.id === t.pid);
    if (current && current !== t.pid) { restartTrack(t); return; }
    if (kind === 'human' && match && known?.embeddings.length) {
      if ((mine || 0) < .3 || (mine || 0) < strict() - .08 && t.misses && t.missFrame !== time) {
        restartTrack(t); return;
      }
      t.misses = (mine || 0) < strict() - .08; t.missFrame = time;
      if (t.misses) t.verifyAt = performance.now()+150;
    }
    return;
  }
  if (id && id === current && allowed(t,id)) {
    if (vote(t,id,time) && bindTrack(t,id)) t.state.confirmed = true;
    else t.nextTry = performance.now()+120;
  } else if (current || !id || !match) vote(t,null);
  refreshLabels();
}
let sfBusy = false;
async function sfaceTick() {
  if (cur !== 'yunet' || sfBusy || !snap.width || !eng.yunet) return;
  const now = performance.now(), W = snap.width, H = snap.height, time = lastFrame, rev = revision;
  const b = boxes.filter((q) => q.lm && !q.stale && q.sfFrame !== time && now >= (q.sfNext || 0) && Math.min(q.w * W, q.h * H) >= 9).sort((p, q) => (p.sf?.n ? 1 : 0) - (q.sf?.n ? 1 : 0) || (p.sfNext || 0) - (q.sfNext || 0))[0]; // faces that have no features yet go first
  if (!b) return;
  const px = Math.min(b.w * W, b.h * H); b.sfFrame = time; b.sfNext = now + (b.pid ? 550 : 180); sfBusy = true;
  try {
    const side = Math.min(Math.max(b.w * W, b.h * H) * 2.6, W, H), cx = (b.x + b.w / 2) * W, cy = (b.y + b.h / 2) * H;
    const sx = Math.min(Math.max(0, cx - side / 2), W - side), sy = Math.min(Math.max(0, cy - side / 2), H - side);
    const lm = b.lm.map((v, i) => (i % 2 ? v * H - sy : v * W - sx));
    const bmp = await createImageBitmap(snap, Math.round(sx), Math.round(sy), Math.round(side), Math.round(side));
    const r = await call(eng.yunet.w, { type: 'sface', bitmap: bmp, lm: lm.map((v) => v) }, [bmp]);
    const t = boxes.find((q) => q.tid === b.tid); if (!t) { sfBusy = false; return; }
    if (t.stale || rev !== revision) return;
    if (t.sf?.n && cosine(r.emb,sfMean(t)) < .18) { restartTrack(t); return; }
    const wgt = Math.min(1, px / 45) * Math.max(0.2, t.score) * Math.max(0.3, 1 - Math.abs(t.yaw || 0) / 1.2);
    t.sf ||= { sum: new Float32Array(128), n: 0 }; for (let i = 0; i < 128; i++) t.sf.sum[i] += wgt * r.emb[i]; t.sf.n++;
    observe(t,'sface',sfMatch(r.emb),time);
  } catch { /* retry on a new frame */ }
  finally { sfBusy = false; }
}
// Align by five landmarks for the face quality check.
const TPL = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];
function alignedCrop(src, lm, size = 192) {
  const k = size / 112; let scx = 0, scy = 0, dcx = 0, dcy = 0;
  for (let i = 0; i < 5; i++) { scx += lm[2 * i] / 5; scy += lm[2 * i + 1] / 5; dcx += TPL[i][0] * k / 5; dcy += TPL[i][1] * k / 5; }
  let re = 0, im = 0, den = 0;
  for (let i = 0; i < 5; i++) { const sx = lm[2 * i] - scx, sy = lm[2 * i + 1] - scy, dx = TPL[i][0] * k - dcx, dy = TPL[i][1] * k - dcy; re += sx * dx + sy * dy; im += sx * dy - sy * dx; den += sx * sx + sy * sy; }
  re /= den || 1; im /= den || 1;
  const c = document.createElement('canvas'); c.width = c.height = size; const x = c.getContext('2d', { willReadFrequently: true });
  x.setTransform(re, im, -im, re, dcx - (re * scx - im * scy), dcy - (im * scx + re * scy)); x.imageSmoothingQuality = 'high'; x.drawImage(src, 0, 0);
  return c;
}
let fiqaOn = true;
function pushStack(b, qv) {
  if (!b.lm || b.stale || cur !== 'yunet') return; const c = b.cap; c.stack ||= [];
  if (c.stack.length >= 8 && qv <= Math.min(...c.stack.map((x) => x.q))) return;
  const lmPx = b.lm.map((v, i) => (i % 2 ? v * snap.height : v * snap.width));
  try {
    const it = { q: qv, cv: alignedCrop(snap, lmPx) }; c.stack.push(it); c.stack.sort((p, q) => q.q - p.q); c.stack.length = Math.min(c.stack.length, 8);
    if (eng.yunet && fiqaOn) createImageBitmap(it.cv).then((bm) => call(eng.yunet.w, { type: 'quality', bitmap: bm }, [bm])).then((r) => { it.fq = r.score; it.q = qv * (0.4 + 1.2 * Math.max(0, Math.min(1, r.score))); c.stack.sort((p, q) => q.q - p.q); }).catch(() => { fiqaOn = false; }); // learned quality score (eDifFIQA): reorders the kept frames
  } catch { /* skip */ }
}
// ---- auto-capture: keep the SHARPEST picture of every face while the video plays ---------------------------------------------
const snap = document.createElement('canvas'), snapG = snap.getContext('2d', { willReadFrequently: true });
// Reset on a hard cut even if the next shot puts a different face in exactly the same place.
const scene = document.createElement('canvas');
scene.width = 24; scene.height = 16;
const sceneG = scene.getContext('2d',{willReadFrequently:true});
let scenePixels = null;
function sceneChanged() {
  sceneG.drawImage(snap,0,0,24,16);
  const pixels = sceneG.getImageData(0,0,24,16).data, prev = scenePixels;
  scenePixels = pixels;
  if (!prev) return false;
  let changed = 0;
  for (let i=0;i<pixels.length;i+=4) {
    const delta = Math.abs(pixels[i]-prev[i])+Math.abs(pixels[i+1]-prev[i+1])+Math.abs(pixels[i+2]-prev[i+2]);
    if (delta > 135) changed++;
  }
  return changed > 24*16*.6;
}
function snapFrame() { const k = Math.min(1, 1920 / video.videoWidth), w = Math.round(video.videoWidth * k), h = Math.round(video.videoHeight * k); if (snap.width !== w || snap.height !== h) { snap.width = w; snap.height = h; } snapG.drawImage(video, 0, 0, w, h); }
const qc = document.createElement('canvas'); qc.width = qc.height = 96; const qg = qc.getContext('2d', { willReadFrequently: true });
const squareOf = (b, grow) => { const W = snap.width, H = snap.height, side = Math.min(Math.max(b.w * W, b.h * H) * grow, W, H), cx = (b.x + b.w / 2) * W, cy = (b.y + b.h / 2) * H; return { sx: Math.min(Math.max(0, cx - side / 2), W - side), sy: Math.min(Math.max(0, cy - side / 2), H - side), side }; }; // (the square is slid inside the frame, never padded with black)
/** how good is this face picture? sharpness (variance of the Laplacian, on a fixed 96 px crop so faces compare fairly) x size x confidence x facing the camera */
function faceQuality(b) {
  const { sx, sy, side } = squareOf(b, 1.35); qg.clearRect(0, 0, 96, 96); qg.drawImage(snap, sx, sy, side, side, 0, 0, 96, 96);
  const d = qg.getImageData(0, 0, 96, 96).data, y = new Float32Array(96 * 96);
  for (let i = 0, j = 0; i < d.length; i += 4, j++) y[j] = 0.3 * d[i] + 0.59 * d[i + 1] + 0.11 * d[i + 2];
  let s = 0, s2 = 0, n = 0;
  for (let r = 1; r < 95; r++) for (let c = 1; c < 95; c++) { const k = r * 96 + c, l = 4 * y[k] - y[k - 1] - y[k + 1] - y[k - 96] - y[k + 96]; s += l; s2 += l * l; n++; }
  const lap = s2 / n - (s / n) ** 2, px = Math.min(b.w * snap.width, b.h * snap.height);
  const size = Math.min(1, px / 90), pose = Math.max(0.25, 1 - Math.hypot(b.yaw || 0, (b.pitch || 0) * 0.8) / 0.9);
  return { q: Math.log(1 + lap) * size * (0.5 + 0.5 * Math.min(1, b.score)) * pose, px };
}
function cropCanvas(b, grow = 1.4) { const { sx, sy, side } = squareOf(b, grow), c = document.createElement('canvas'), n = Math.round(Math.min(256, Math.max(160, side))); c.width = c.height = n; c.getContext('2d').drawImage(snap, sx, sy, side, side, 0, 0, n, n); return c; }
const autoOn = () => $('autoCap').checked && !!curGroup && people.length < 500;
const autoStat = { added: 0, updated: 0, skipped: 0 };
setInterval(() => {
  $('diag').textContent = diag.tracks.size ? `Tracks ${diag.tracks.size} · saved ${autoStat.added} · updated ${autoStat.updated} · too small ${diag.small.size} · unclear ${autoStat.skipped}` : '';
}, 1000);
const diag = { tracks: new Set(), small: new Set(), low: new Set() };
// Keep the original target coordinates: a wide crop near the edge is not centered.
function verificationCrop(b, source = snap) {
  const W = source.width, H = source.height, size = Math.max(b.w*W,b.h*H);
  const side = Math.min(size*2.6,W,H), cx = (b.x+b.w/2)*W, cy = (b.y+b.h/2)*H;
  const sx = Math.min(Math.max(0,cx-side/2),W-side), sy = Math.min(Math.max(0,cy-side/2),H-side);
  const wide = document.createElement('canvas');
  wide.width = wide.height = Math.round(Math.min(256,Math.max(160,side)));
  wide.getContext('2d').drawImage(source,sx,sy,side,side,0,0,wide.width,wide.height);
  return {wide, target:{cx:(cx-sx)/side,cy:(cy-sy)/side,size:size/side}, time:lastFrame};
}
async function verifyCrop(crop) {
  if (!crop?.target) return null;
  try {
    const e = await engine('yunet').ready;
    const bitmap = await createImageBitmap(crop.wide);
    const {emb} = await call(e.w,{type:'verify',bitmap,...crop.target},[bitmap]);
    return emb || null;
  } catch (err) {
    if (!verifyCrop.warned) console.warn('Secondary face verification unavailable',err.message);
    verifyCrop.warned = true;
    return null;
  }
}
const bestOf = (b,m) => ({ npx:m.px, q:m.q, canvas:cropCanvas(b), ...verificationCrop(b) });
function registerPaused() {
  if (!autoOn() || !video.paused || !snap.width || live) return; let n = 0;
  for (const b of boxes) {
    if (b.cap?.done || b.stale || Math.min(b.w * snap.width, b.h * snap.height) < 20) continue;
    const c = b.cap || (b.cap = { seen: 0, best: null, done: false, doneQ: 0 }), m = faceQuality(b);
    c.seen = Math.max(c.seen, 3); if (!c.best || m.q > c.best.q * 0.9) c.best = bestOf(b, m); // (the still frame is preferred unless an earlier one was clearly sharper)
    pushStack(b, m.q); c.done = false; c.doneQ = 0; b.pausedReg = true; finalize(b); n++;
  }
  if (n) $('addHint').textContent = `Paused: registering ${n} face${n === 1 ? '' : 's'} from this frame…`;
}
let pauseRegTimer = 0, pauseRegAt = -1;
const schedulePausedReg = () => { clearTimeout(pauseRegTimer); if (slowRun || !hasSource()) return; const t = video.currentTime; // wait until the paused detection passes and face readings are done (~2.5 s)
  pauseRegTimer = setTimeout(() => { if (video.paused && Math.abs(video.currentTime - t) < 1e-3 && pauseRegAt !== t) { pauseRegAt = t; registerPaused(); } }, 2500); };
video.addEventListener('pause', schedulePausedReg); video.addEventListener('seeked', () => { if (video.paused) schedulePausedReg(); }); video.addEventListener('play', () => { clearTimeout(pauseRegTimer); pauseRegAt = -1; });
function capture() { // every detection: look at each face that is big enough, remember its best picture
  if (!autoOn() || !snap.width) return;
  for (const b of boxes) {
    diag.tracks.add(b.tid);
    if (Math.min(b.w * snap.width, b.h * snap.height) < (cur === 'yunet' ? 10 : 16)) { diag.small.add(b.tid); continue; }
    if (b.score < 0.35) { diag.low.add(b.tid); continue; }
    if (b.stale) continue; // (a remembered tile box: old position, the crop would miss the face)
    const c = b.cap || (b.cap = { seen: 0, best: null, done: false, doneQ: 0 });
    if (c.time === lastFrame) continue;
    c.time = lastFrame; c.seen++; const m = faceQuality(b);
    if (!c.best || m.q > c.best.q * 1.03) {
      c.other = c.best; c.best = bestOf(b,m);
    } else if (!c.done && !c.other) c.other = verificationCrop(b);
    pushStack(b, m.q);
    if (!c.done && (b.separate || c.seen >= (cur === 'yunet' ? 8 : 4)) &&
        (cur !== 'yunet' || b.sf?.n >= 2 || c.seen >= 16)) finalize(b);
    else if (c.done && c.best.q > c.doneQ * 1.2 && c.seen % 8 === 0) finalize(b); // a clearly sharper picture of the same track later: update the entry
  }
}
const saveQueue = []; let saving = false;
function finalize(t) {
  const c = t.cap;
  if (!autoOn() || !c?.best || t.state.cancelled || (!t.separate && c.seen < 3)) return;
  if (c.done && c.best.q <= c.doneQ * 1.15) return;
  c.done = true; c.doneQ = c.best.q;
  saveQueue.push({group:curGroup, rev:revision, track:t, best:c.best, other:c.other, sf:sfMean(t),
    readings:t.sf?.n || 0, quality:c.stack?.[0]?.fq, paused:t.pausedReg});
  if (!saving) drainSaves();
}
function flushTracks() { for (const b of boxes) finalize(b); lost.length = 0; }
async function drainSaves() {
  saving = true;
  try {
    while (saveQueue.length) {
      try { await commitFace(saveQueue.shift()); }
      catch (err) { autoStat.skipped++; console.warn('Face capture failed',err.message); }
    }
  } finally { saving = false; }
}
async function commitFace({group,rev,track,best,other,sf,readings=0,quality,paused}) {
  const valid = () => group === curGroup && rev === revision && !track.state.cancelled && autoOn();
  if (!valid()) return;
  const e = await engine('human').ready;
  async function look(cv) {
    const bitmap = await createImageBitmap(cv);
    const {faces} = await call(e.w,{type:'embed',bitmap,minConfidence:.25,minFaceScore:.35},[bitmap]);
    const centered = faces.filter(f => Math.hypot(f.x+f.w/2-.5,f.y+f.h/2-.5) < .23);
    return centered.length === 1 ? centered[0] : null;
  }
  const secondary = sf ? null : verifyCrop(best);
  let cv = best.canvas, f = await look(cv);
  if (!f && valid()) { cv = best.wide; f = await look(cv); }
  // Human and Tiny normally have no landmarks. Read a second descriptor before
  // creating a record, even on the first sighting, so later angles can match it.
  if (!sf && valid()) { sf = await secondary; if (sf) readings = 1; }
  if (!valid()) return;
  const h = f?.match;
  let s = sf && sfMatch(sf), id = candidate(h,s,strict()), corroborated = false;
  if (other && other.time !== best.time && !track.separate && readings < 2 &&
      (!sf || (id && sfOK(s,strict())))) {
    const extra = await verifyCrop(other);
    if (!valid()) return;
    if (extra) {
      const second = sfMatch(extra);
      if (!sf) {
        sf = extra; readings = 1; s = second; id = candidate(h,s,strict());
      } else if (sfOK(second,strict())) {
        if (second.p.id !== id) { autoStat.skipped++; return; }
        corroborated = cosine(sf,extra) >= .40;
        if (corroborated) readings = 2;
      }
    }
  }
  const liveTrack = boxes.find(b => b.tid === track.tid);
  const t = liveTrack || track;
  const known = track.state.id;
  const px = best.npx, q = best.q;
  const usable = px >= 20 && !(quality < .2) && (f || sf && (readings >= 2 || paused || px >= 40));
  if (!usable) { autoStat.skipped++; if (liveTrack?.cap && !known) liveTrack.cap.done = false; return; }
  const photo = () => f ? thumbOf(cv,f) : best.canvas.toDataURL('image/jpeg',.88);
  let p = groupPeople().find(p => p.id === known);
  if (p) {
    // Track continuity never authorizes a database change by itself.
    if (id !== known || !allowed(t,id) || p.locked || p === undo?.a) return;
    const human = humanOK(h,strict()) && h.id === known && h.sim >= Math.max(.72,strict());
    const face = sfOK(s,strict()) && s.p === p && (readings >= 2 || human) && s.sim >= .52;
    if ((!human && !face) || (f && !human) || (sf && !face)) return;
    if (!t.state.confirmed && best.time === t.state.created) return;
    const image = photo();
    if (human && p.embeddings.length < 8 && h.sim < .97) {
      p.embeddings.push(f.embedding); previews.set(f.embedding,image);
    }
    if (face && p.sf.length < 10 && s.sim < .92) {
      const sample = {e:sf,q}; p.sf.push(sample); previews.set(sample,image);
    }
    if (!p.thumb || q > (p.q || 0)*1.15) { p.thumb = image; p.q = q; p.far = px < 30; }
    autoStat.updated++;
  } else {
    // A later track may already be showing the same person by the time this save
    // finishes. Only actual overlap on the source frames proves they were distinct.
    if (!liveTrack && id && !t.separate && !t.blocked.has(id) &&
        ![...t.peers].some(peer => peer.id === id) && boxes.some(b => b.pid === id)) return;
    if (id && allowed(t,id)) {
      // A single best crop can suggest a match, never confirm it or update its samples.
      if (liveTrack && !t.stale) {
        if ((corroborated || vote(t,id,best.time)) && bindTrack(t,id)) t.state.confirmed = true;
        else { t.nextTry = 0; refreshLabels(); }
      } else if (!liveTrack && corroborated) {
        t.state.id = id;
        for (const peer of t.peers) if (peer.id) distinct.add(dkey(id,peer.id));
        markSeen(id);
      }
      return;
    }
    if (!t.separate && !id && (t.upid || humanOK(h,strict()) || sfOK(s,strict()))) {
      autoStat.skipped++; return;
    }
    p = {id:newPersonId(), name:'', g:group, embeddings:f?[f.embedding]:[],
      sf:sf?[{e:sf,q}]:[], thumb:photo(), q, videos:[],last:0,far:px<30};
    for (const sample of [...p.embeddings,...p.sf]) previews.set(sample,p.thumb);
    people.push(p); autoStat.added++; track.state.id = p.id; track.state.created = best.time;
    for (const peer of t.peers) if (peer.id) distinct.add(dkey(p.id,peer.id));
    if (liveTrack) bindTrack(t,p.id);
  }
  dirty = true; markSeen(p.id); savePeople(); renderPeople(); refreshLabels();
  $('addHint').textContent = `Recorded ${autoStat.added} new faces · ${autoStat.updated} verified updates.`;
}

let idBusy = false;
async function identify() {
  if (idBusy || !ready || !groupPeople().length) return;
  const now = performance.now(), time = lastFrame, rev = revision;
  const b = boxes.filter(q => !q.stale && !q.separate && q.hFrame !== time && q.w * snap.width >= 28 &&
    now >= (q.pid ? q.verifyAt : q.nextTry))
    .sort((a,b) => (a.lastCheck || 0)-(b.lastCheck || 0))[0];
  if (!b) return;
  b.hFrame = time; b.lastCheck = now; b.nextTry = now + 350; b.verifyAt = now + 1000;
  idBusy = true;
  try {
    // the crop comes from the frame the boxes were found in (snap). The live video has moved on by now, so a crop from it could hold
    // the neighbour's face; and the worker is told where the asked-for face sits in the crop (it used to take the biggest face).
    const SW = snap.width, SH = snap.height, src = snap;
    const check = cur !== 'yunet' && groupPeople().some(p => p.sf?.length) ? verificationCrop(b) : null;
    const side = Math.max(b.w * SW, b.h * SH) * 1.7, cx = (b.x + b.w / 2) * SW, cy = (b.y + b.h / 2) * SH;
    const sx = Math.max(0, Math.round(cx - side / 2)), sy = Math.max(0, Math.round(cy - side / 2));
    const sw = Math.min(SW - sx, Math.round(side)), sh = Math.min(SH - sy, Math.round(side));
    const bmp = await createImageBitmap(src, sx, sy, sw, sh);
    const e = await engine('human').ready;
    const r = await call(e.w, { type: 'identify', bitmap: bmp, cx: (cx - sx) / sw, cy: (cy - sy) / sh }, [bmp]);
    if (rev !== revision || !boxes.some(q => q.tid === b.tid)) return;
    const emb = check && (!b.pid || !humanOK(r.match,strict()) || r.match.id !== b.pid)
      ? await verifyCrop(check) : null;
    const t = boxes.find(q => q.tid === b.tid);
    if (rev !== revision || !t || t.stale) return;
    const sm = emb && sfMatch(emb);
    if (check) t.sface = sm;
    if (sm && sfOK(sm,strict())) {
      t.human = r.match;
      if (t.pid === sm.p.id && candidate(r.match,sm,strict()) === t.pid) t.misses = false;
      else if (t.pid && humanOK(r.match,strict()) && r.match.id !== sm.p.id) restartTrack(t);
      else observe(t,'sface',sm,time);
    } else observe(t,'human',r.match,time);
  } catch { /* retry on another frame */ }
  finally { idBusy = false; }
}

// ---- drawing: every video frame --------------------------------------------------------------------------------------
function fit() { // keep the canvas pixel size equal to the shown size (sharp lines, no scaling)
  const w = Math.round(video.clientWidth * devicePixelRatio), h = Math.round(video.clientHeight * devicePixelRatio);
  if (ov.width !== w || ov.height !== h) { ov.width = w; ov.height = h; }
}
function draw() {
  fit(); g.clearRect(0, 0, ov.width, ov.height);
  const W = ov.width, H = ov.height; g.lineWidth = Math.max(2, W / 400); g.strokeStyle = '#ff4d4f'; g.fillStyle = '#ff4d4f';
  g.font = `${Math.round(12 * devicePixelRatio)}px system-ui`;
  if (cur === 'motion' && motionBoxes.length && !video.paused) { // movement areas
    g.save(); g.strokeStyle = '#f5c542'; g.lineWidth = Math.max(1, W / 700); g.setLineDash([5, 4]);
    for (const m of motionBoxes) g.strokeRect(m.x * W, m.y * H, m.w * W, m.h * H);
    g.restore();
  }
  const tNow = performance.now(), held = video.paused ? [] : lost.filter((l) => tNow - l.at < 350 && !boxes.some((b) => b.tid === l.t.tid)).map((l) => l.t); // a face missed by ONE detection stays drawn for a moment (no blinking)
  for (const item of [...boxes,...held]) {
    const b = item.display || item;
    g.strokeRect(b.x * W, b.y * H, b.w * W, b.h * H);
    if ($('score').checked) g.fillText(item.score.toFixed(2), b.x * W + 3, b.y * H - 5);
    const name = item.stale || !boxes.includes(item) ? '' : item.pid ? personLabel(item.pid) : item.upid && allowed(item,item.upid) ? personLabel(item.upid) + ' ?' : 'Detecting…';
    if (name) { // small text just under the box (above it when the box is at the bottom edge): never on top of the face
      g.save(); g.font = `600 ${Math.round(11 * devicePixelRatio)}px system-ui`; g.fillStyle = '#fff'; g.shadowColor = 'rgba(0,0,0,.9)'; g.shadowBlur = 3 * devicePixelRatio;
      const below = (b.y + b.h) * H + 14 * devicePixelRatio < H; g.textBaseline = below ? 'top' : 'bottom';
      g.fillText(name, Math.max(2, b.x * W), below ? (b.y + b.h) * H + 3 * devicePixelRatio : b.y * H - 3 * devicePixelRatio); g.restore();
    }
  }
}
// detection also runs while the video is PAUSED (a few passes per picture, so tiles / small-face searches can finish); it stops only with the Stop button
let pausedKey = '', pausedPasses = 0;
setInterval(() => {
  if (!detOn || !ready || !hasSource() || !video.paused || slowRun || video.readyState < 2) return;
  const key = video.currentTime.toFixed(3) + '|' + cur + '|' + $('tiles').value + '|' + $('size').value + '|' + $('conf').value + '|' + $('enh').value + '|' + $('fw').value; if (key !== pausedKey) { pausedKey = key; pausedPasses = 0; }
  if (pausedPasses >= 8) return; pausedPasses++; detect();
}, 350);
$('detToggle').onclick = () => {
  detOn = !detOn; $('detToggle').textContent = detOn ? 'Stop detection' : 'Start detection'; $('detToggle').classList.toggle('on', !detOn);
  if (!detOn) { flushTracks(); resetScene(); stats.textContent = 'detection stopped'; } else { pausedKey = ''; detect(); }
};
function onFrame(now, meta) {
  if (lastVf) vidFps = 0.8 * vidFps + 0.2 * (1000 / (now - lastVf)); lastVf = now;
  draw(); detect(now, meta);
  video.requestVideoFrameCallback(onFrame);
}
video.requestVideoFrameCallback(onFrame);
video.addEventListener('seeking', () => { if (slowRun) return; flushTracks(); resetScene(); }); // (clear the old boxes at once)
video.addEventListener('seeked', () => { if (video.paused) detect(); });
video.addEventListener('pause', () => { if (slowRun) return; flushTracks(); detect(); });
video.addEventListener('ended', () => flushTracks());
setInterval(() => { if (ready && detOn) stats.textContent = (cur === 'motion' ? `movement ${(motion * 100).toFixed(1)}% ${motionGate() ? '(face search ON)' : '(idle)'} · ` : '') + `video ${vidFps.toFixed(0)} fps · detect ${detFps.toFixed(0)} fps (${detMs.toFixed(0)} ms, lag ${lag.toFixed(0)} ms) · ${boxes.length} face${boxes.length === 1 ? '' : 's'}${nTargets >= 0 ? ` · ${nTargets} people/vehicles` : ''} · ${backend}`; }, 500);
new ResizeObserver(() => { fit(); draw(); }).observe(video);

// ---- loading a video ---------------------------------------------------------------------------------------------------
let url = '';
function load(file, handle) {
  if (!file || !file.type.startsWith('video/')) return;
  const id = vidId(file); let e = history.find((h) => h.id === id);
  if (!e) { e = { id, name: file.name, size: file.size, duration: 0, pos: 0, last: 0, done: false, thumb: '', seen: [] }; history.unshift(e); history = history.slice(0, HMAX); }
  else { history = [e, ...history.filter((h) => h !== e)]; if (e.done) { e.done = false; e.pos = 0; } }
  stopCapture(); switchSource(); e.last = Date.now(); curVid = e; curFile = file; sessionFiles.set(id, file); newGroup(file.name); savePeople(); renderPeople();
  if (handle && opts.history) handleSave(id, handle).catch(() => {});
  if (url) URL.revokeObjectURL(url); setZoom(1);
  boxes = []; url = URL.createObjectURL(file); video.src = url; $('drop').classList.add('hide');
  const resume = e.pos > 3 ? e.pos : 0;
  video.addEventListener('loadedmetadata', () => { e.duration = video.duration; if (resume && resume < video.duration - 3) video.currentTime = resume; saveHistory(); renderHistory(); }, { once: true });
  video.addEventListener('loadeddata', () => { // a small picture for the list (kept in memory; saved only if "Save small photos" is on)
    if (e.thumb) return; try { const c = document.createElement('canvas'); c.width = 96; c.height = 54; c.getContext('2d').drawImage(video, 0, 0, 96, 54); e.thumb = c.toDataURL('image/jpeg', 0.6); renderHistory(); } catch { /* ignore */ }
  }, { once: true });
  saveHistory(); renderHistory(); video.play().catch(() => {});
}
// ---- capture a window (e.g. Safari / Edge playing a video) -----------------------------------------------------------------------
// The browser plays the video; this app only LOOKS at that window on this computer through the system's screen-capture picker.
// The app itself connects to nothing. Nothing of the capture is recorded or stored: frames are analysed and thrown away.
let live = false, stream = null;
const hasSource = () => !!video.getAttribute('src') || !!video.srcObject;
let capV = null, cropRaf = 0;
function toast(msg, ms = 9000) { const t = $('toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.remove('show'), ms); }
function closePicker() { $('region')?.remove(); }
function stopCapture() {
  if (!stream && !live) { closePicker(); return; }
  natRun = false; natCv?.remove(); natCv = null; cancelAnimationFrame(cropRaf); document.getElementById('cropCv')?.remove(); closePicker();
  flushTracks(); stream?.getTracks().forEach((t) => t.stop()); stream = null; live = false; delete video.dataset.live; capV?.remove(); capV = null; video.pause(); video.srcObject = null;
  $('capture').textContent = 'Capture a window…'; $('speed').disabled = false; updateAddButton();
  if (!video.getAttribute('src')) { boxes = []; $('drop').classList.remove('hide'); }
}
/** step 2: the user draws a rectangle round the video area of the captured window (or takes the whole window) */
function pickRegion() {
  closePicker();
  const o = document.createElement('div'); o.id = 'region';
  o.innerHTML = '<div id="regionBar"><b>Draw a rectangle around the video area</b> <button id="rgUse" disabled>Use this area</button> <button id="rgAll">Use whole window</button> <button id="rgCancel">Cancel</button></div><div id="regionBox"></div>';
  $('wrap').append(o);
  const box = o.querySelector('#regionBox'); let a = null, f = null;
  const pt = (e) => { const r = video.getBoundingClientRect(); return { x: Math.min(Math.max(0, (e.clientX - r.left) / r.width), 1), y: Math.min(Math.max(0, (e.clientY - r.top) / r.height), 1) }; };
  o.onpointerdown = (e) => { if (e.target.closest('#regionBar')) return; o.setPointerCapture(e.pointerId); a = pt(e); f = null; box.style.display = 'none'; };
  o.onpointermove = (e) => {
    if (!a || !(e.buttons & 1)) return; const b = pt(e);
    f = { x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.abs(a.x - b.x), h: Math.abs(a.y - b.y) };
    Object.assign(box.style, { display: 'block', left: f.x * 100 + '%', top: f.y * 100 + '%', width: f.w * 100 + '%', height: f.h * 100 + '%' });
    $('rgUse').disabled = f.w * video.videoWidth < 64 || f.h * video.videoHeight < 64;
  };
  o.onpointerup = () => { a = null; };
  $('rgUse').onclick = () => { if (f) applyRegion(f); };
  $('rgAll').onclick = () => { closePicker(); video.srcObject = stream; video.play().catch(() => {}); startedMsg(); };
  $('rgCancel').onclick = stopCapture;
}
function startedMsg() { $('addHint').textContent = 'Capturing. Play your video in that window. Faces are recorded as they appear. Nothing is saved from the capture itself.'; toast('Capturing. Play the video in the other window.', 4000); }
/** the chosen rectangle is cut out of every captured frame in a hidden canvas; the app then treats that canvas like a video */
function applyRegion(f) {
  closePicker();
  if (!capV.videoWidth) { toast('The captured window has no picture yet. Try again.'); pickRegion(); return; }
  const cv = document.createElement('canvas'), g = cv.getContext('2d'), k = Math.min(1, 1920 / (f.w * capV.videoWidth));
  const sx = f.x * capV.videoWidth, sy = f.y * capV.videoHeight, sw = f.w * capV.videoWidth, sh = f.h * capV.videoHeight;
  cv.width = Math.round(sw * k); cv.height = Math.round(sh * k);
  (function loop() { if (!capV) return; g.drawImage(capV, sx, sy, sw, sh, 0, 0, cv.width, cv.height); cropRaf = requestAnimationFrame(loop); })();
  cv.style.cssText = 'position:fixed;left:0;top:0;width:2px;height:2px;opacity:0;pointer-events:none'; cv.id = 'cropCv'; document.body.append(cv); // in the page, invisible (keeps frames flowing in every engine)
  g.drawImage(capV, sx, sy, sw, sh, 0, 0, cv.width, cv.height);
  video.srcObject = cv.captureStream(30); video.play().catch(() => {}); startedMsg();
}
// ---- native capture (the Mac / Windows app): the app's own Rust side takes pictures of the chosen window ---------------------------
// Two commands only (list_windows, capture_window). They talk to this app's own program, never to a network.
const tauriInvoke = window.__TAURI_INTERNALS__?.invoke?.bind(window.__TAURI_INTERNALS__);
let natRun = false, natCv = null;
function winPicker(list) {
  return new Promise((resolve) => {
    const d = document.createElement('dialog'); d.id = 'winPick'; d.style.width = '560px';
    d.innerHTML = '<div style="display:grid;gap:8px"><b>Choose the window that plays the video</b><div class="hint">Start the video in Safari or Edge first. This app only looks at the window you pick, on this computer.</div><div id="winList" style="display:grid;gap:6px;max-height:50vh;overflow:auto"></div><div style="display:flex;justify-content:space-between"><button id="winRefresh">Refresh list</button><button id="winCancel">Cancel</button></div></div>';
    document.body.append(d);
    const fill = (items) => { const box = d.querySelector('#winList'); box.textContent = ''; if (!items.length) box.textContent = winNote || 'No windows found. Open the browser window, then press Refresh.';
      for (const w of items) { const b = document.createElement('button'); b.style.textAlign = 'left'; b.textContent = `${w.app || 'App'}: ${w.title || '(no title)'}  [${w.width}×${w.height}]`; b.onclick = () => { d.close(); resolve(w); }; box.append(b); } };
    fill(list);
    d.querySelector('#winRefresh').onclick = async () => { try { fill(await listWins()); } catch { /* keep */ } };
    d.querySelector('#winCancel').onclick = () => { d.close(); resolve(null); };
    d.addEventListener('close', () => { d.remove(); resolve(null); });
    d.showModal();
  });
}
let winNote = '';
const listWins = async () => {
  const r = await tauriInvoke('list_windows'), list = (r.windows || []).filter((w) => !/Face Detect Overlay/i.test(w.title + ' ' + w.app));
  winNote = !r.allowed ? 'macOS has not given this app the Screen Recording permission yet. Open System Settings > Privacy & Security > Screen Recording, switch "Face Detect Overlay" on (remove and re-add it if it is already listed), restart the app, and try again.'
    : list.length ? '' : `No suitable windows found (${r.total} seen). Open the browser window (not minimized), then press Refresh.`;
  return list;
};
async function nativeStream() {
  const w = await winPicker(await listWins()); if (!w) return null;
  natCv = document.createElement('canvas'); natCv.style.cssText = 'position:fixed;left:0;top:0;width:2px;height:2px;opacity:0;pointer-events:none'; document.body.append(natCv);
  const g2 = natCv.getContext('2d'); let first = true, errors = 0; natRun = true;
  const grab = async () => {
    const raw = await tauriInvoke('capture_window', { id: w.id, maxWidth: 1600 });
    const bmp = await createImageBitmap(new Blob([raw instanceof ArrayBuffer ? raw : new Uint8Array(raw)], { type: 'image/jpeg' }));
    if (natCv.width !== bmp.width || natCv.height !== bmp.height) { natCv.width = bmp.width; natCv.height = bmp.height; }
    g2.drawImage(bmp, 0, 0); bmp.close();
  };
  await grab(); // first picture now (a permission or window problem shows up here)
  (async function loop() {
    while (natRun) {
      const t0 = performance.now();
      try { await grab(); errors = 0; } catch (e) { if (++errors > 5) { toast('The window was closed or can no longer be seen.'); stopCapture(); return; } }
      await new Promise((r) => setTimeout(r, Math.max(8, 55 - (performance.now() - t0)))); // about 15-18 pictures a second
    }
  })();
  return natCv.captureStream(30);
}
async function startCapture() {
  if (live) { stopCapture(); return; }
  if (tauriInvoke) {
    try {
      const st = await nativeStream(); if (!st) return;
      await beginCapture(st); return;
    } catch (e) { natRun = false; natCv?.remove(); toast(String(e?.message || e).includes('empty') || String(e).includes('Screen') ? 'No picture from that window. On a Mac: System Settings > Privacy & Security > Screen Recording, switch Face Detect Overlay on, then restart the app.' : 'Could not capture: ' + (e?.message || e), 14000); return; }
  }
  if (!navigator.mediaDevices?.getDisplayMedia) { toast('This Mac app cannot capture another window (its web engine has no screen capture). Open the video file instead.', 14000); return; }
  try {
    toast('Choose the Safari window to capture…', 6000);
    const st = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 30 }, audio: false });
    await beginCapture(st);
  } catch (e) { toast(e?.name === 'NotAllowedError' ? 'Capture was cancelled or not allowed. On a Mac: System Settings > Privacy & Security > Screen Recording, switch this app on, then restart it.' : 'Could not start capture (' + (e?.name || 'error') + ').', 14000); }
}
async function beginCapture(st) {
  {
    if (url) { URL.revokeObjectURL(url); url = ''; } flushTracks(); video.pause(); video.removeAttribute('src'); video.load();
    video.dataset.live = '1'; slowPause(); switchSource(); stream = st; live = true; curVid = null; newGroup('Window capture'); savePeople(); renderPeople(); boxes = []; speed = 1; markSpeed(); rateSelf = true; video.playbackRate = 1; rateSelf = false; $('speed').disabled = true;
    capV = document.createElement('video'); capV.muted = true; capV.playsInline = true; capV.style.cssText = 'position:fixed;left:0;top:0;width:2px;height:2px;opacity:0;pointer-events:none'; document.body.append(capV); capV.srcObject = st; await capV.play().catch(() => {}); // (kept in the page, invisible: some engines do not decode a video that is not in the page)
    video.srcObject = st; await video.play().catch(() => {});
    st.getVideoTracks()[0].addEventListener('ended', stopCapture);
    $('drop').classList.add('hide'); $('capture').textContent = 'Stop capture';
    for (let i = 0; i < 30 && !video.videoWidth; i++) await new Promise((r) => setTimeout(r, 100));
    pickRegion();
  }
}
$('capture').onclick = startCapture;
async function openDialog() { const r = await pickVideo(); if (r) load(r.file, r.handle); }
$('open').onclick = openDialog;
$('file').onchange = (e) => load(e.target.files[0]);
$('drop').onclick = openDialog;
for (const t of ['dragenter', 'dragover']) addEventListener(t, (e) => { e.preventDefault(); stage.classList.add('over'); });
for (const t of ['dragleave', 'drop']) addEventListener(t, (e) => { e.preventDefault(); stage.classList.remove('over'); });
addEventListener('drop', async (e) => {
  const it = e.dataTransfer.items?.[0]; let handle = null;
  if (opts.history && it?.getAsFileSystemHandle) { try { handle = await it.getAsFileSystemHandle(); } catch { /* none */ } }
  load(handle?.kind === 'file' ? await handle.getFile() : e.dataTransfer.files[0], handle?.kind === 'file' ? handle : null);
});
