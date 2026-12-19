// Lean face detector for VIDEO: tiny detector only (no landmarks, no descriptors, no tiles) so it stays fast per frame.
// (The heavy K PDF engine in ./face/ is kept for a later "identify who this is" mode.)
// In:  { id:'init', modelUrl }  |  { id, type:'detect', bitmap, opts:{ inputSize, minConfidence } }
// Out: { id, ok:true, backend } |  { id, ok:true, faces:[{x,y,w,h,score}] (0..1), ms }
import './no-network.js'; // strict rule: nothing leaves this computer (must stay the first import)
import * as faceapi from './vendor/face-api.esm.js';

class NoMedia {}
const unused = () => { throw new Error('Not available in the worker'); };
faceapi.env.setEnv({
  Canvas: OffscreenCanvas, CanvasRenderingContext2D: OffscreenCanvasRenderingContext2D,
  Image: NoMedia, ImageData: typeof ImageData !== 'undefined' ? ImageData : NoMedia, Video: NoMedia,
  createCanvasElement: () => new OffscreenCanvas(1, 1), createImageElement: unused, createVideoElement: unused,
  fetch: (...a) => fetch(...a), readFile: unused,
});

let backend = '';
const mem = new Map(); let memKey = '', tileIdx = 0, seq = 0; // tile cycling state
let scratch = null, sctx = null;

async function pickBackend() {
  for (const b of ['webgl', 'cpu']) {
    try {
      if (await faceapi.tf.setBackend(b)) {
        await faceapi.tf.ready();
        if (b === 'webgl' && faceapi.tf.env().getBool('WEBGL_RENDER_FLOAT32_CAPABLE') === false) continue;
        return (backend = faceapi.tf.getBackend());
      }
    } catch { /* next */ }
  }
  return backend;
}

function tensorOf(bitmap) {
  const { width: w, height: h } = bitmap;
  if (!scratch || scratch.width !== w || scratch.height !== h) {
    scratch = new OffscreenCanvas(w, h);
    sctx = scratch.getContext('2d', { willReadFrequently: true });
  }
  sctx.drawImage(bitmap, 0, 0);
  bitmap.close?.();
  const { data } = sctx.getImageData(0, 0, w, h);
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) { rgb[j] = data[i]; rgb[j + 1] = data[i + 1]; rgb[j + 2] = data[i + 2]; }
  return faceapi.tf.tensor3d(rgb, [h, w, 3], 'int32');
}

function iou(a, b) {
  const x = Math.max(a.x, b.x), y = Math.max(a.y, b.y), x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x2 - x) * Math.max(0, y2 - y);
  return i / (a.w * a.h + b.w * b.h - i || 1);
}
function nms(boxes, thr) { // keep the best box of each overlapping group
  const out = [];
  for (const b of [...boxes].sort((p, q) => Number(!!p.stale) - Number(!!q.stale) || q.score - p.score)) if (!out.some((k) => iou(k, b) > thr)) out.push(b);
  return out;
}

self.onmessage = async ({ data: m }) => {
  const { id, type } = m;
  try {
    if (type === 'init') {
      await pickBackend();
      await faceapi.nets.tinyFaceDetector.loadFromUri(m.modelUrl);
      self.postMessage({ id, ok: true, backend });
    } else if (type === 'detect') {
      const t0 = performance.now();
      const W = m.bitmap.width, H = m.bitmap.height;
      const t = tensorOf(m.bitmap);
      let res;
      const o = m.opts || {};
      const det = new faceapi.TinyFaceDetectorOptions({ inputSize: o.inputSize || 224, scoreThreshold: o.minConfidence ?? 0.5 });
      const found = []; // px of the whole frame
      try {
        // whole frame first (big faces), then N x N overlapping tiles (small, distant faces are larger inside a tile).
        // tiles > 1: every tile on every call (thorough, slow).  tiles < 0: CYCLE - one tile per call, rotating; the faces
        // each tile found are remembered for a few calls, so small faces stay on screen at near whole-frame speed.
        const cycle = (o.tiles || 1) < 0, N = Math.abs(o.tiles || 1);
        const grid = [];
        if (N > 1) {
          const tw = Math.round(W / N * 1.25), th = Math.round(H / N * 1.25);
          for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
            grid.push({ x: Math.min(W - tw, Math.round(i * (W - tw) / (N - 1))), y: Math.min(H - th, Math.round(j * (H - th) / (N - 1))), w: tw, h: th });
          }
        }
        const key = `${o.epoch || 0}|${N}|${cycle}|${W}x${H}`;
        if (key !== memKey) { memKey = key; mem.clear(); tileIdx = 0; }
        seq++;
        const parts = [{ x: 0, y: 0, w: W, h: H }];
        let cycled = -1;
        if (cycle) { cycled = tileIdx; parts.push(grid[tileIdx]); tileIdx = (tileIdx + 1) % grid.length; } else parts.push(...grid);
        for (const p of parts) {
          const s = p.w === W && p.h === H ? t : t.slice([p.y, p.x, 0], [p.h, p.w, 3]);
          const got = [];
          try {
            for (const r of await faceapi.detectAllFaces(s, det)) got.push({ x: p.x + r.box.x, y: p.y + r.box.y, w: r.box.width, h: r.box.height, score: r.score });
          } finally { if (s !== t) s.dispose(); }
          found.push(...got);
          if (cycle && p === parts[1]) mem.set(cycled, { seq, faces: got });
        }
        if (cycle) { // tiles not searched this call: keep what they found lately (a few calls only: people move)
          const keep = Math.min(grid.length, 6);
          for (const [k, v] of mem) { if (k === cycled) continue; if (seq - v.seq <= keep) found.push(...v.faces.map((f) => ({ ...f, stale: v.seq !== seq, score: f.score * 0.98 }))); else mem.delete(k); }
        }
      } finally { t.dispose(); }
      res = nms(found, 0.4);
      const minPx = o.minFace || 0;
      const faces = res.filter((r) => Math.min(r.w, r.h) >= minPx).map((r) => ({ x: r.x / W, y: r.y / H, w: r.w / W, h: r.h / H, stale: !!r.stale, score: r.score }));
      self.postMessage({ id, ok: true, faces, ms: performance.now() - t0 });
    } else throw new Error('Unknown message: ' + type);
  } catch (e) {
    self.postMessage({ id, ok: false, error: String(e?.message || e) });
  }
};
