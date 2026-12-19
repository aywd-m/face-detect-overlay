// Second engine: Human (BlazeFace detector + FaceMesh). FaceMesh gives every face a "is this really a face" score, which
// rejects posters, statues and patterns; Human also tracks faces between detections, so most frames cost very little.
// Small faces: with tiles < 0 ("Cycle N x N") every call also searches ONE tile of the frame, enlarged, and the faces each
// tile found are remembered for a few calls (same idea as video-worker.js). The whole frame uses one Human instance
// (keeps its between-frame tracking); tiles use a second instance with the tracking cache off (each tile is a new picture).
// Same messages as video-worker.js:  { id, type:'init', modelUrl } | { id, type:'detect', bitmap, opts:{ minConfidence, tiles, minFace } }
import './no-network.js'; // strict rule: nothing leaves this computer (must stay the first import)
import { Human } from './vendor/human.esm.js';

let main = null, tileH = null, descH = null, baseUrl = '', backend = '';
let library = []; // [{ id, embeddings: number[][] }]  (sent by the page)
const off = { enabled: false };
const TILE_SIDE = 512; // a tile is enlarged to this size on its longer side before the detector sees it

const make = (modelUrl, cacheSensitivity) => new Human({
  backend: 'webgl', modelBasePath: modelUrl + '/', debug: false, async: true, cacheSensitivity,
  filter: { enabled: false }, gesture: off, body: off, hand: off, object: off, segmentation: off,
  face: {
    enabled: true, detector: { modelPath: 'blazeface.json', rotation: false, maxDetected: 30, minConfidence: 0.4, return: false },
    mesh: { enabled: true, modelPath: 'facemesh.json' }, attention: off, iris: off, description: off, emotion: off, antispoof: off, liveness: off,
  },
});

function iou(a, b) {
  const x = Math.max(a.x, b.x), y = Math.max(a.y, b.y), x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x2 - x) * Math.max(0, y2 - y);
  // overlap over the UNION, or over the SMALLER box (a tile finds the same face a little bigger/smaller: nested boxes)
  return Math.max(i / (a.w * a.h + b.w * b.h - i || 1), i / (Math.min(a.w * a.h, b.w * b.h) || 1) * 0.8);
}
function nms(boxes, thr) {
  const out = [];
  for (const b of [...boxes].sort((p, q) => Number(!!p.stale) - Number(!!q.stale) || q.score - p.score)) if (!out.some((k) => iou(k, b) > thr)) out.push(b);
  return out;
}

// Human is given real pixels (a 4D float tensor read with getImageData) instead of an ImageBitmap / canvas: the browser
// engines (Chrome, the Mac app's WebKit) prepare those differently, a tensor is the same everywhere.
let pixCanvas = null;
function pixels(src, w, h) {
  if (!pixCanvas || pixCanvas.width !== w || pixCanvas.height !== h) pixCanvas = new OffscreenCanvas(w, h);
  const g = pixCanvas.getContext('2d', { willReadFrequently: true });
  g.drawImage(src, 0, 0, w, h);
  const { data } = g.getImageData(0, 0, w, h), f = new Float32Array(w * h * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) { f[j] = data[i]; f[j + 1] = data[i + 1]; f[j + 2] = data[i + 2]; }
  return f;
}
async function detectPix(h, src, w, hh) {
  const t = h.tf.tensor4d(pixels(src, w, hh), [1, hh, w, 3], 'float32');
  try { return await h.detect(t); } finally { t.dispose(); }
}
const mem = new Map(); let memKey = '', tileIdx = 0, seq = 0, tileCanvas = null;
const toFaces = (r, minConf, ox, oy, sx, sy, keep = () => true) => r.face
  .filter((f) => (f.faceScore ?? 1) >= minConf && keep(f))
  .map((f) => ({ x: ox + f.boxRaw[0] * sx, y: oy + f.boxRaw[1] * sy, w: f.boxRaw[2] * sx, h: f.boxRaw[3] * sy, score: f.faceScore ?? f.score, yaw: f.rotation?.angle?.yaw ?? 0, pitch: f.rotation?.angle?.pitch ?? 0 }));

/** the recognition instance (faceres embeddings), loaded on first use: no tracking cache, every picture is new */
async function describer() {
  if (!descH) {
    descH = make(baseUrl, 0);
    descH.config.face.description = { enabled: true, modelPath: 'faceres.json', skipFrames: 0, skipTime: 0 };
    await descH.load();
  }
  return descH;
}
/** best person for an embedding: { id, sim } (sim 0..1, above ~0.5 is the same person) */
function bestPerson(h, emb) { // best person, and how far ahead of the runner-up (a different person) it is
  const per = new Map();
  for (const p of library) for (const e of p.embeddings) { const sim = h.match.similarity(emb, e); if (sim > (per.get(p.id) ?? 0)) per.set(p.id, sim); }
  let id = null, sim = 0, second = 0;
  for (const [k, v] of per) { if (v > sim) { second = sim; sim = v; id = k; } else if (v > second) second = v; }
  return { id, sim, second, sims: Object.fromEntries(per) };
}

// The recognition instance and its detector settings are shared. Finish one crop
// before starting another so a live check cannot reuse a registration result.
let recognition = Promise.resolve();
self.onmessage = ({data}) => {
  if (data.type === 'detect' || data.type === 'init') return handle(data);
  recognition = recognition.then(() => handle(data));
};
async function handle(m) {
  const { id, type } = m;
  try {
    if (type === 'init') {
      baseUrl = m.modelUrl;
      main = make(m.modelUrl, 0); // 0 = look at EVERY frame. (Human's frame-skip cache returned the old, empty result for a similar-looking frame, so a face that appeared slowly was missed while playing; a paused/seeked frame looks different and was found.)
      tileH = make(m.modelUrl, 0);
      await main.load(); await tileH.load();
      await main.warmup?.();
      backend = main.tf.getBackend();
      self.postMessage({ id, ok: true, backend: 'human/' + backend });
    } else if (type === 'detect') {
      const t0 = performance.now();
      const o = m.opts || {};
      // Two separate gates. Human uses detector.minConfidence for BOTH the BlazeFace box score and the face-mesh score, so a real face
      // turned a little sideways (mesh score 0.3-0.5) was thrown away at the default 0.5. Human is now run with a low floor and the result is
      // kept when EITHER the box score reaches the Confidence slider OR the mesh is sure it is a face; both must pass the floor.
      const conf = o.minConfidence ?? 0.4, floor = Math.min(conf, o.meshFloor ?? 0.3), minConf = floor;
      main.config.face.detector.minConfidence = floor; tileH.config.face.detector.minConfidence = floor;
      const keep = (f) => (f.boxScore ?? f.score) >= conf || (f.faceScore ?? 0) >= Math.max(conf, 0.5);
      const bmp = m.bitmap, W = bmp.width, H = bmp.height;
      const cycle = (o.tiles || 1) < 0, N = Math.abs(o.tiles || 1);

      // whole frame (big faces, tracked between frames). Coordinates are fractions of the frame; work in fractions throughout.
      const found = toFaces(await detectPix(main, bmp, W, H), minConf, 0, 0, 1, 1, keep);
      const tileAt = async (ti) => { // one tile (index ti of the N x N grid), enlarged to TILE_SIDE, searched with the tile instance
        const tw = Math.min(1, 1.25 / N), th = Math.min(1, 1.25 / N), i = ti % N, j = Math.floor(ti / N) % N;
        const p = { x: i * (1 - tw) / (N - 1), y: j * (1 - th) / (N - 1), w: tw, h: th };
        const pw = p.w * W, ph = p.h * H, k = TILE_SIDE / Math.max(pw, ph);
        const cw = Math.round(pw * k), ch = Math.round(ph * k);
        if (!tileCanvas || tileCanvas.width !== cw || tileCanvas.height !== ch) tileCanvas = new OffscreenCanvas(cw, ch);
        tileCanvas.getContext('2d').drawImage(bmp, p.x * W, p.y * H, pw, ph, 0, 0, cw, ch);
        return toFaces(await detectPix(tileH, tileCanvas, cw, ch), minConf, p.x, p.y, p.w, p.h, keep);
      };

      if (!cycle && N > 1) { for (let ti = 0; ti < N * N; ti++) found.push(...await tileAt(ti)); } // fixed tiles (2x2 ... 5x5): every tile, every call (these options did nothing for Human before)
      if (cycle && N > 1) {
        const key = `${o.epoch || 0}|${N}|${W}x${H}`;
        if (key !== memKey) { memKey = key; mem.clear(); tileIdx = 0; }
        seq++;
        const cur = tileIdx; tileIdx = (tileIdx + 1) % (N * N);
        const got = await tileAt(cur);
        mem.set(cur, { seq, faces: got });
        const hold = Math.min(N * N + 1, 17); // a tile's faces stay until that tile is searched again
        for (const [key2, v] of mem) { if (seq - v.seq <= hold) found.push(...v.faces.map((f) => ({ ...f, stale: v.seq !== seq, score: f.score * 0.98 }))); else mem.delete(key2); }
      }
      bmp.close?.();
      const minPx = o.minFace || 0;
      const faces = nms(found, 0.4).filter((f) => Math.min(f.w * W, f.h * H) >= minPx);
      self.postMessage({ id, ok: true, faces, ms: performance.now() - t0 });
    } else if (type === 'library') {
      library = m.library || [];
      self.postMessage({ id, ok: true });
    } else if (type === 'embed') { // a paused frame: every face in it with its embedding and (if known) its person
      const h = await describer();
      h.config.face.detector.minConfidence = m.minConfidence ?? 0.4;
      const bmp = m.bitmap, r = await detectPix(h, bmp, bmp.width, bmp.height); bmp.close?.();
      const faces = r.face.filter((f) => f.embedding?.length && (f.faceScore ?? 1) >= (m.minFaceScore ?? 0.5))
        .map((f) => ({ x: f.boxRaw[0], y: f.boxRaw[1], w: f.boxRaw[2], h: f.boxRaw[3], score: f.faceScore ?? f.score, embedding: Array.from(f.embedding), match: bestPerson(h, f.embedding) }))
        .sort((a, b) => b.w * b.h - a.w * a.h);
      self.postMessage({ id, ok: true, faces });
    } else if (type === 'audit') { // self-check: does a person's sample set contain a face that does not fit the others (a past mistake)?
      const h = await describer(), out = [];
      for (const p of m.library) {
        const E = p.embeddings; if (E.length < 3) continue;
        const mean = E.map((x, i) => { let s = 0, n = 0; E.forEach((y, j) => { if (i !== j) { s += h.match.similarity(x, y); n++; } }); return s / n; });
        const worst = mean.indexOf(Math.min(...mean)), rest = mean.filter((_, i) => i !== worst);
        if (mean[worst] < 0.3 && rest.reduce((a, b) => a + b, 0) / rest.length >= 0.45) out.push({ id: p.id, index: worst, mean: mean[worst] });
      }
      self.postMessage({ id, ok: true, outliers: out });
    } else if (type === 'pairs') { // which two database entries look like the same person? (best match between any of their samples)
      const h = await describer(), out = [];
      for (let i = 0; i < m.library.length; i++) for (let j = i + 1; j < m.library.length; j++) {
        let best = 0; for (const x of m.library[i].embeddings) for (const y of m.library[j].embeddings) best = Math.max(best, h.match.similarity(x, y));
        if (best >= m.min) out.push([m.library[i].id, m.library[j].id, best]);
      }
      self.postMessage({ id, ok: true, pairs: out });
    } else if (type === 'identify') { // a crop around one tracked face while playing: who is it?
      const h = await describer();
      h.config.face.detector.minConfidence = .4;
      const bmp = m.bitmap, r = await detectPix(h, bmp, bmp.width, bmp.height); bmp.close?.();
      const mid = (x) => Math.hypot(x.boxRaw[0] + x.boxRaw[2] / 2 - (m.cx ?? 0.5), x.boxRaw[1] + x.boxRaw[3] / 2 - (m.cy ?? 0.5)); // the face at the middle of the crop is the one asked about; a bigger neighbour at the edge is somebody else
      const centered = r.face.filter(x => x.embedding?.length && (x.faceScore ?? 1) >= .5 && mid(x) < .24);
      const f = centered.length === 1 ? centered[0] : null;
      self.postMessage({ id, ok: true, match: f ? bestPerson(h, f.embedding) : null });
    } else throw new Error('Unknown message: ' + type);
  } catch (e) {
    self.postMessage({ id, ok: false, error: String(e?.message || e) });
  }
};
