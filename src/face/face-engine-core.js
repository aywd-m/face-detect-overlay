// K PDF - Face recognition, Phase 2: the engine core.
// No DOM, no Worker, no Tauri: `faceapi` is passed in, so the same code runs in the Web Worker (face-worker.js)
// and in Node (scripts/test-face-engine.mjs).
//
// Input image:  { data: Uint8ClampedArray|Uint8Array (RGBA, as canvas getImageData), width, height }
// Output faces: [{ box: {x,y,w,h} as 0..1 fractions of the image, px: {x,y,w,h}, score, descriptor: number[128] }]

export const DETECTORS = Object.freeze({
  fast: 'tinyFaceDetector',
  accurate: 'ssdMobilenetv1',
});

const MODEL_NETS = (faceapi) => ({
  tinyFaceDetector: faceapi.nets.tinyFaceDetector,
  ssdMobilenetv1: faceapi.nets.ssdMobilenetv1,
  faceLandmark68Net: faceapi.nets.faceLandmark68Net,
  faceRecognitionNet: faceapi.nets.faceRecognitionNet,
});

/** RGBA -> RGB tensor without any canvas (works in a Worker and in Node). Caller disposes. */
export function toTensor(faceapi, img) {
  const { data, width, height } = img;
  if (!width || !height || data.length < width * height * 4) throw new Error('Bad image data');
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < width * height * 4; i += 4, j += 3) {
    rgb[j] = data[i]; rgb[j + 1] = data[i + 1]; rgb[j + 2] = data[i + 2];
  }
  return faceapi.tf.tensor3d(rgb, [height, width, 3], 'int32');
}

export function createEngine(faceapi) {
  const loaded = new Set();

  /** Load the nets needed for a detector ('fast' | 'accurate'). modelUrl: folder holding the model files. */
  async function load(modelUrl, detector = 'fast') {
    const nets = MODEL_NETS(faceapi);
    const need = [DETECTORS[detector] || DETECTORS.fast, 'faceLandmark68Net', 'faceRecognitionNet'];
    for (const n of need) {
      if (loaded.has(n)) continue;
      await nets[n].loadFromUri(modelUrl);
      loaded.add(n);
    }
  }

  function options(detector, { minConfidence = 0.5, inputSize = 608 } = {}) {
    return detector === 'accurate'
      ? new faceapi.SsdMobilenetv1Options({ minConfidence })
      : new faceapi.TinyFaceDetectorOptions({ inputSize, scoreThreshold: minConfidence });
  }

  /**
   * Find every face and describe it.
   * opts: { detector:'fast'|'accurate'|'both', minFace:40 (px, shorter side), minConfidence:0.5, inputSize:608, tiles:true }
   * 'both' runs the two detectors and keeps every face either found (each misses faces the other finds).
   * tiles: a large picture is ALSO searched in overlapping parts (tileGrid). The detectors shrink the whole picture to
   * ~600 px first, so the small faces at the back of a group photo vanished; in a part they are twice as large.
   */
  async function detect(img, opts = {}) {
    const want = opts.detector === 'both' ? ['fast', 'accurate'] : [opts.detector === 'accurate' ? 'accurate' : 'fast'];
    for (const d of want) if (!loaded.has(DETECTORS[d])) throw new Error(`Detector "${d}" is not loaded`);
    const minFace = opts.minFace ?? 40;
    // Thorough ('both') also keeps less certain faces (0.4): turned, tilted and half-hidden people in group photos score
    // 0.41-0.49. On a 16-photo test sheet all 14 extra faces it found at 0.4 were real people, none false.
    const o = { ...opts, minConfidence: opts.minConfidence ?? (opts.detector === 'both' ? 0.4 : 0.5) };
    const W = img.width, H = img.height;
    const t = toTensor(faceapi, img);
    const found = []; // { x, y, w, h (px of the whole picture), score, descriptor }
    const run = async (tensor, det, ox, oy, cut) => {
      const res = await faceapi.detectAllFaces(tensor, options(det, o)).withFaceLandmarks().withFaceDescriptors();
      const [th, tw] = tensor.shape;
      for (const r of res) {
        const b = r.detection.box;
        // a face cut by a tile edge (not the picture's edge) is only part of a face: the neighbour tile has it whole
        if (cut && ((cut.l && b.x < 2) || (cut.t && b.y < 2) || (cut.r && b.x + b.width > tw - 2) || (cut.b && b.y + b.height > th - 2))) continue;
        found.push({ x: ox + b.x, y: oy + b.y, w: b.width, h: b.height, score: r.detection.score, descriptor: r.descriptor, key: keyOf(r.landmarks, ox, oy), src: `${det}|${cut ? 'part' : 'whole'}` });
      }
    };
    let faces;
    try {
      for (const d of want) await run(t, d, 0, 0, null);
      if (opts.tiles !== false) {
        for (const g of tileGrid(W, H)) {
          const s = t.slice([g.y, g.x, 0], [g.h, g.w, 3]);
          try { for (const d of want) await run(s, d, g.x, g.y, g.cut); } finally { s.dispose(); } // the same detectors as the whole picture
        }
      }
      if (opts.confirm === false) faces = mergeFaces(found); // (only for measuring)
      else {
        // a SECOND, close-up look at every face: a real face is found again, centred, with a tight box and a sharper
        // descriptor (a loose first box put the marker above the face and matched the wrong person). A finding that
        // is not found again in close-up stays only when it was sure, or confirmed by another detector / scale.
        const confirmed = new Set(confirmFaces(found));
        faces = [];
        for (const f of mergeFaces(found)) {
          const c = opts.closeUp === false ? null : await closeUp(t, f, want, o);
          if (c) faces.push({ ...c, score: Math.max(c.score, f.score) });
          else if (f.score >= CONFIRM_BELOW || confirmed.has(f)) faces.push(f);
        }
        faces = mergeFaces(faces); // close-ups of one face land on the same box
      }
    } finally {
      t.dispose();
    }
    return faces
      .map((f) => {
        const x = Math.max(0, f.x), y = Math.max(0, f.y);
        // clip the box to the picture on every side (a box that starts outside loses that part, it does not shift)
        const w = Math.max(0, Math.min(W, f.x + f.w) - x), h = Math.max(0, Math.min(H, f.y + f.h) - y);
        return { box: { x: x / W, y: y / H, w: w / W, h: h / H }, px: { x, y, w, h }, score: f.score, descriptor: Array.from(f.descriptor) };
      })
      .filter((f) => Math.min(f.px.w, f.px.h) >= minFace)
      .sort((a, b) => b.px.w * b.px.h - a.px.w * a.px.h);
  }

  /**
   * Look again at one finding, close up: a square twice its size round its centre, enlarged to CLOSE_UP px, searched by
   * the same detectors. -> the face found there that is centred on the finding (tight box + descriptor, in px of the whole
   * picture), or null. Neighbours that come into the close-up are ignored (not centred).
   */
  async function closeUp(t, f, want, o) {
    const [H, W] = t.shape;
    const side = Math.max(f.w, f.h) * 2, cx = f.x + f.w / 2, cy = f.y + f.h / 2, x0 = cx - side / 2, y0 = cy - side / 2;
    const S = CLOSE_UP;
    const crop = faceapi.tf.tidy(() => faceapi.tf.image
      .cropAndResize(t.expandDims(0).toFloat(), [[y0 / H, x0 / W, (y0 + side) / H, (x0 + side) / W]], [0], [S, S])
      .squeeze([0]).round().toInt());
    try {
      let best = null;
      for (const d of want) {
        const res = await faceapi.detectAllFaces(crop, options(d, { ...o, minConfidence: CLOSE_SURE, inputSize: S })).withFaceLandmarks().withFaceDescriptors();
        for (const r of res) {
          const b = r.detection.box, k = side / S;
          const off = Math.hypot(b.x + b.width / 2 - S / 2, b.y + b.height / 2 - S / 2) / S;
          if (off > CLOSE_CENTRED || b.width < S * 0.15) continue; // a neighbour, or a speck
          if (!best || r.detection.score > best.score) {
            best = { x: x0 + b.x * k, y: y0 + b.y * k, w: b.width * k, h: b.height * k, score: r.detection.score, descriptor: r.descriptor, key: keyOf(r.landmarks), src: 'close' };
            if (best.key) best.key = { x: x0 + best.key.x * k, y: y0 + best.key.y * k, eyes: best.key.eyes * k };
          }
        }
      }
      return best;
    } finally {
      crop.dispose();
    }
  }

  return { load, detect, isLoaded: (n) => loaded.has(n) };
}

export const TILE_SIDE = 640;   // parts about this long: the detectors look at ~608 px, so faces keep their size there
export const TILE_FROM = 800;   // a side longer than this is cut into parts
export const TILE_OVERLAP = 0.25; // neighbouring parts overlap by a quarter, so a face on a cut line is whole in one of them

/**
 * The overlapping parts of a W x H picture: [{ x, y, w, h, cut: { l, t, r, b } }] (cut: that side is inside the picture). [] when small.
 * Measured on a 2000 x 1360 sheet of 16 group photos (57 faces): whole picture + 2 x 2 halves found 49; every photo alone
 * found all 57. Faces ~40 px wide in a 2000 px picture need ~640 px parts (here 4 x 3).
 */
export function tileGrid(W, H) {
  const n = (L) => (L > TILE_FROM ? Math.ceil(L / TILE_SIDE) : 1);
  const cols = n(W), rows = n(H);
  if (cols * rows === 1) return [];
  const tw = cols === 1 ? W : Math.min(W, Math.ceil((W / cols) * (1 + TILE_OVERLAP))), th = rows === 1 ? H : Math.min(H, Math.ceil((H / rows) * (1 + TILE_OVERLAP)));
  const at = (i, k, L, t) => (k === 1 ? 0 : Math.round((i * (L - t)) / (k - 1))); // spread evenly, first at 0, last at the far edge
  const out = [];
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const x = at(c, cols, W, tw), y = at(r, rows, H, th);
    out.push({ x, y, w: tw, h: th, cut: { l: x > 0, t: y > 0, r: x + tw < W, b: y + th < H } });
  }
  return out;
}

/** overlap of two boxes {x,y,w,h}: intersection over the SMALLER box (1 = one inside the other) */
const overlapSmall = (a, b) => {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  return w <= 0 || h <= 0 ? 0 : (w * h) / Math.min(a.w * a.h, b.w * b.h);
};
const iou = (a, b) => {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  if (w <= 0 || h <= 0) return 0;
  const i = w * h; return i / (a.w * a.h + b.w * b.h - i);
};
const mean = (pts) => { let x = 0, y = 0; for (const p of pts) { x += p.x; y += p.y; } return { x: x / pts.length, y: y / pts.length }; };
/** where a face really is: the middle of its eyes and nose tip, and the eye distance (its size), in px of the whole picture */
export function keyOf(lm, ox = 0, oy = 0) {
  try {
    const le = mean(lm.getLeftEye()), re = mean(lm.getRightEye()), nose = lm.getNose()[3];
    return { x: ox + (le.x + re.x + nose.x) / 3, y: oy + (le.y + re.y + nose.y) / 3, eyes: Math.hypot(re.x - le.x, re.y - le.y) };
  } catch { return null; }
}
export const SAME_SPOT = 0.3;   // boxes this alike (IoU) are one face: one face found twice with offset boxes measured IoU 0.18-0.40
export const SAME_EYES = 0.6;   // ... or eyes + nose within this many eye-distances of each other: the same face (neighbours are ~2.5+ apart)
export const SAME_PERSON = 0.5; // ... or one box mostly inside the other AND descriptors this close
/**
 * The same face found twice (two detectors, whole picture + a part) is kept once: the surest finding wins.
 * Box overlap alone cannot decide: a loose second box on ONE face overlapped the good one by only IoU 0.18-0.28, the same
 * as a real person two-thirds behind a neighbour (so a "mostly inside" rule dropped a man in a packed group photo). The
 * eyes and nose decide: two finds of one face put them in the same place; two people, however close, a face apart.
 */
export const CLOSE_UP = 256;       // px of the close-up second look (a multiple of 32 for the fast detector)
export const CLOSE_SURE = 0.5;     // what counts as found again in close-up
export const CLOSE_CENTRED = 0.18; // the face found in close-up must sit this near the middle (fraction of the close-up)
export const CONFIRM_BELOW = 0.7; // a finding less sure than this needs a SECOND look to agree (another detector, or the other scale)
/**
 * Uncertain findings must be confirmed. A real face is found again by the other detector or at the other scale (whole
 * picture / part); a pattern that only looks like a face to one look (seen: printed product boxes on a shelf, "Added before?")
 * is not. found: [{ x, y, w, h, score, src: 'fast|whole' ... }]. Sure findings (>= CONFIRM_BELOW) always stay.
 */
export function confirmFaces(found, below = CONFIRM_BELOW) {
  return found.filter((f) => f.score >= below || !f.src || found.some((g) => g !== f && g.src && g.src !== f.src && iou(g, f) >= 0.3));
}
export const SURE = 0.5;       // a face found with less confidence than this is kept only when it does not touch a surer face
export function mergeFaces(found, overlap = 0.5) {
  const kept = [];
  const dup = (k, f) => { // k: kept (surer), f: the next finding
    const u = iou(k, f);
    if (u >= SAME_SPOT) return true;
    if (u > 0.05 && f.score < SURE) return true; // measured: a jittered second box of one small face, IoU 0.06-0.28, always below 0.5
    if (u > 0 && f.score < 0.6) { // a less sure box shifted half a face off a sure one (seen: 0.56 vs 0.97, centres 0.5 face apart); neighbours are 1+ apart
      const d = Math.hypot(k.x + k.w / 2 - (f.x + f.w / 2), k.y + k.h / 2 - (f.y + f.h / 2));
      if (d < 0.75 * Math.max(k.w, f.w)) return true;
    }
    const big = Math.max(k.w, f.w) / Math.max(1, Math.min(k.w, f.w));
    if (big >= 1.5 && overlapSmall(k, f) >= 0.75) return true; // a loose box round a face (2-3x wider): no other face can sit inside a face
    if (u > 0 && k.key && f.key) {
      const d = Math.hypot(k.key.x - f.key.x, k.key.y - f.key.y), eyes = Math.max(k.key.eyes, f.key.eyes, 1);
      if (d < SAME_EYES * eyes) return true;
    }
    if (overlapSmall(k, f) < overlap) return false;
    return !!(k.descriptor && f.descriptor) && distance(k.descriptor, f.descriptor) < SAME_PERSON;
  };
  for (const f of [...found].sort((a, b) => b.score - a.score)) if (!kept.some((k) => dup(k, f))) kept.push(f);
  return kept;
}

/** Euclidean distance of two descriptors (what face-api uses). */
export function distance(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
  return Math.sqrt(s);
}
