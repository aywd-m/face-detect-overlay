import './no-network.js'; // strict rule: nothing leaves this computer (must stay the first import)
import * as ort from './vendor/ort.wasm.min.mjs';
// YuNet (OpenCV model zoo, 2023mar): a small face detector made for small and hard faces, run by ONNX Runtime (WebAssembly, on this computer).
// Input is fixed 640x640, BGR 0..255. Outputs per stride 8/16/32: cls, obj, bbox, kps.
let session = null, sface = null, fiqa = null, baseUrl = '';
const qc = new OffscreenCanvas(112, 112), qg = qc.getContext('2d', { willReadFrequently: true });
const SIZE = 640, STRIDES = [8, 16, 32];
const cv = new OffscreenCanvas(SIZE, SIZE), g = cv.getContext('2d', { willReadFrequently: true });
const mem = new Map(); let memKey = '', tileIdx = 0, seq = 0;

async function init(modelUrl) {
  baseUrl = modelUrl;
  ort.env.wasm.numThreads = 1; ort.env.wasm.proxy = false; // no extra workers, no shared memory: simplest and safest
  ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
  const buf = await (await fetch(modelUrl + '/face_detection_yunet_2023mar.onnx')).arrayBuffer();
  session = await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  return 'wasm';
}

/** one 640x640 picture -> faces in fractions of the SOURCE rectangle (sx, sy, sw, sh given in source pixels) */
async function run(src, sx, sy, sw, sh, thr) {
  const k = Math.min(SIZE / sw, SIZE / sh), dw = Math.round(sw * k), dh = Math.round(sh * k);
  g.fillStyle = '#000'; g.fillRect(0, 0, SIZE, SIZE); g.imageSmoothingQuality = 'high'; g.drawImage(src, sx, sy, sw, sh, 0, 0, dw, dh);
  const { data } = g.getImageData(0, 0, SIZE, SIZE), n = SIZE * SIZE, f = new Float32Array(3 * n);
  for (let i = 0, p = 0; i < n; i++, p += 4) { f[i] = data[p + 2]; f[n + i] = data[p + 1]; f[2 * n + i] = data[p]; } // B, G, R planes
  const out = await session.run({ input: new ort.Tensor('float32', f, [1, 3, SIZE, SIZE]) });
  const faces = [];
  STRIDES.forEach((s) => {
    const cls = out['cls_' + s].data, obj = out['obj_' + s].data, bb = out['bbox_' + s].data, kp = out['kps_' + s].data, cols = SIZE / s, rows = SIZE / s;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const i = r * cols + c, sc = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
      if (sc < thr) continue;
      const cx = (c + bb[i * 4]) * s, cy = (r + bb[i * 4 + 1]) * s, w = Math.exp(bb[i * 4 + 2]) * s, h = Math.exp(bb[i * 4 + 3]) * s;
      const lm = []; for (let q = 0; q < 5; q++) lm.push(((c + kp[i * 10 + q * 2]) * s) / k, ((r + kp[i * 10 + q * 2 + 1]) * s) / k); // 5 points: eyes, nose, mouth corners
      faces.push({ x: (cx - w / 2) / k, y: (cy - h / 2) / k, w: w / k, h: h / k, score: sc, lm }); // in source pixels of the rectangle
    }
  });
  return nms(faces.filter((b) => b.score >= 0.85 || shapeOk(b)), 0.3).map((b) => ({ ...b, x: sx + b.x, y: sy + b.y, lm: b.lm.map((v, i) => v + (i % 2 ? sy : sx)) }));
}
/** is it really a face? the 5 points must sit like a face: eyes level and side by side, nose between eyes and mouth, mouth below, all inside the box (an arm or a hand does not) */
function shapeOk(b) {
  const l = b.lm, d = l[2] - l[0]; if (!(d > 0)) return false;
  const ey = (l[1] + l[3]) / 2, ny = l[5], my = (l[7] + l[9]) / 2, mw = l[8] - l[6];
  if (d < 0.18 * b.w || d > 0.8 * b.w) return false; // eyes too close / too far apart for the box
  if (Math.abs(l[3] - l[1]) > 0.55 * d) return false; // eyes not level (tilt limit)
  if (!(ny > ey + 0.1 * d && my > ny + 0.05 * d)) return false; // eyes, then nose, then mouth, top to bottom
  if (my - ey < 0.45 * d || my - ey > 2.2 * d) return false; // eye-to-mouth distance in proportion
  if (!(mw > 0.2 * d && mw < 1.5 * d)) return false; // mouth corners side by side
  if (l[4] < l[0] - 0.3 * d || l[4] > l[2] + 0.3 * d) return false; // nose between the eyes
  for (let i = 0; i < 5; i++) if (l[2 * i] < b.x - 0.1 * b.w || l[2 * i] > b.x + 1.1 * b.w || l[2 * i + 1] < b.y - 0.1 * b.h || l[2 * i + 1] > b.y + 1.1 * b.h) return false;
  return true;
}
function iou(a, b) {
  const x = Math.max(a.x, b.x), y = Math.max(a.y, b.y), x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x2 - x) * Math.max(0, y2 - y);
  return Math.max(i / (a.w * a.h + b.w * b.h - i || 1), i / (Math.min(a.w * a.h, b.w * b.h) || 1) * 0.8);
}
function nms(boxes, thr) { const out = []; for (const b of [...boxes].sort((p, q) => Number(!!p.stale) - Number(!!q.stale) || q.score - p.score)) if (!out.some((k) => iou(k, b) > thr)) out.push(b); return out; }

const TPL = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]]; // where the 5 points go in a 112x112 face
const fc = new OffscreenCanvas(112, 112), fg = fc.getContext('2d', { willReadFrequently: true });
async function embedSface(bmp, lm, model) {
  let scx = 0, scy = 0, dcx = 0, dcy = 0; for (let i = 0; i < 5; i++) { scx += lm[2 * i] / 5; scy += lm[2 * i + 1] / 5; dcx += TPL[i][0] / 5; dcy += TPL[i][1] / 5; }
  let re = 0, im = 0, den = 0;
  for (let i = 0; i < 5; i++) { const sx = lm[2 * i] - scx, sy = lm[2 * i + 1] - scy, dx = TPL[i][0] - dcx, dy = TPL[i][1] - dcy; re += sx * dx + sy * dy; im += sx * dy - sy * dx; den += sx * sx + sy * sy; }
  re /= den || 1; im /= den || 1; // best turn + scale + shift (similarity transform)
  fg.setTransform(1, 0, 0, 1, 0, 0); fg.fillStyle = '#000'; fg.fillRect(0, 0, 112, 112);
  fg.setTransform(re, im, -im, re, dcx - (re * scx - im * scy), dcy - (im * scx + re * scy)); fg.imageSmoothingQuality = 'high'; fg.drawImage(bmp, 0, 0);
  const { data } = fg.getImageData(0, 0, 112, 112), n = 112 * 112, f = new Float32Array(3 * n);
  for (let i = 0, p = 0; i < n; i++, p += 4) { f[i] = data[p]; f[n + i] = data[p + 1]; f[2 * n + i] = data[p + 2]; } // RGB planes, 0..255
  const o = (await model.run({ data: new ort.Tensor('float32', f, [1, 3, 112, 112]) })).fc1.data; let s = 0; for (const v of o) s += v * v; s = Math.sqrt(s) || 1;
  return Array.from(o, (v) => v / s);
}

self.onmessage = async ({ data: m }) => {
  const { id, type } = m;
  try {
    if (type === 'init') { const backend = await init(m.modelUrl); self.postMessage({ id, ok: true, backend }); return; }
    if (type === 'sface' || type === 'verify') {
      const bmp = m.bitmap;
      try {
        let lm = m.lm;
        if (type === 'verify') {
          // Target the requested face even when the wide crop is clipped at a frame edge.
          const found = await run(bmp,0,0,bmp.width,bmp.height,.65);
          const fits = found.filter(b => {
            const dx = (b.x+b.w/2)/bmp.width-m.cx, dy = (b.y+b.h/2)/bmp.height-m.cy;
            const size = Math.max(b.w/bmp.width,b.h/bmp.height);
            return Math.hypot(dx,dy) < Math.min(.18,m.size*.42) && size > m.size*.4 && size < m.size*1.7;
          });
          if (fits.length !== 1) { self.postMessage({id,ok:true,emb:null}); return; }
          lm = fits[0].lm;
        }
        if (!sface) {
          sface = fetch(baseUrl + '/face_recognition_sface_2021dec.onnx')
            .then(r => r.arrayBuffer())
            .then(buf => ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ['wasm'] }))
            .catch(err => { sface = null; throw err; });
        }
        const model = await sface;
        const emb = await embedSface(bmp,lm,model);
        self.postMessage({id,ok:true,emb});
      } finally { bmp.close?.(); }
      return;
    }
    if (type === 'quality') { // eDifFIQA(T): how good (sharp, frontal, readable) an aligned face picture is, 0..1 (higher is better)
      if (!fiqa) { const buf = await (await fetch(baseUrl + '/ediffiqa_tiny_jun2024.onnx')).arrayBuffer(); fiqa = await ort.InferenceSession.create(new Uint8Array(buf), { executionProviders: ['wasm'] }); }
      qg.drawImage(m.bitmap, 0, 0, 112, 112); m.bitmap.close?.(); const { data } = qg.getImageData(0, 0, 112, 112), n = 112 * 112, f = new Float32Array(3 * n);
      for (let i = 0, p = 0; i < n; i++, p += 4) { f[i] = data[p] / 127.5 - 1; f[n + i] = data[p + 1] / 127.5 - 1; f[2 * n + i] = data[p + 2] / 127.5 - 1; } // RGB, -1..1
      const o = (await fiqa.run({ input: new ort.Tensor('float32', f, [1, 3, 112, 112]) })).output.data[0]; self.postMessage({ id, ok: true, score: o }); return;
    }
    if (type !== 'detect') throw new Error('Unknown message: ' + type);
    const t0 = performance.now(), o = m.opts || {}, thr = Math.max(0.2, o.minConfidence ?? 0.5), bmp = m.bitmap, W = bmp.width, H = bmp.height;
    const cycle = (o.tiles || 1) < 0, N = Math.abs(o.tiles || 1);
    let all = await run(bmp, 0, 0, W, H, thr); // whole picture
    if (N > 1) {
      const tw = Math.min(1, 1.25 / N) * W, th = Math.min(1, 1.25 / N) * H; // tiles overlap, so a face on a seam is whole in one of them
      const tile = async (i, j) => run(bmp, N > 1 ? i * (W - tw) / (N - 1) : 0, N > 1 ? j * (H - th) / (N - 1) : 0, tw, th, thr);
      if (!cycle) { for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) all = all.concat(await tile(i, j)); }
      else {
        const key = `${o.epoch || 0}|${N}|${W}x${H}`; if (key !== memKey) { memKey = key; mem.clear(); tileIdx = 0; }
        seq++; const cur = tileIdx; tileIdx = (tileIdx + 1) % (N * N);
        mem.set(cur, { seq, faces: await tile(cur % N, Math.floor(cur / N) % N) });
        for (const [k, v] of [...mem]) { if (seq - v.seq > Math.min(N * N + 1, 17)) mem.delete(k); else all = all.concat(v.seq === seq ? v.faces : v.faces.map((b) => ({ ...b, score: b.score * 0.98, stale: true }))); } // remembered from an earlier frame: its position and 5 points are old (the person may have moved). Slightly lower score: a fresh box of the same face wins
      }
      all = nms(all, 0.35);
    }
    const minFace = o.minFace || 0;
    const faces = all.filter((b) => Math.min(b.w, b.h) >= minFace).map((b) => ({ x: b.x / W, y: b.y / H, w: b.w / W, h: b.h / H, score: b.score, stale: !!b.stale, yaw: 0, pitch: 0, lm: b.lm.map((v, i) => v / (i % 2 ? H : W)) }));
    bmp.close?.();
    self.postMessage({ id, ok: true, faces, ms: performance.now() - t0, targets: -1 });
  } catch (e) { self.postMessage({ id, ok: false, error: String(e?.message || e) }); }
};
