// K PDF - Face recognition, Phase 2: the app-side client of the face worker.
//   const fr = createFaceClient();
//   await fr.init();                                   // loads the models from inside the app (public/face-models/)
//   const faces = await fr.detectCanvas(canvas, { minFace: 40 });
//   fr.cancel();                                       // stops a running job (the worker restarts on the next call)
// Faces: [{ box:{x,y,w,h} (0..1), px:{x,y,w,h}, score, descriptor:number[128] }], largest first.
//
// Fully offline: the models are files of the app (like public/ocr/). Nothing is fetched from the internet.
import { detectMessage } from './face-transfer.js';
export { distance } from './face-engine-core.js';

const MODEL_BASE = 'face-models';
const modelUrl = () => new URL(MODEL_BASE, document.baseURI).pathname.replace(/\/$/, '');
const DETECTOR_FILES = { fast: 'tiny_face_detector_model', accurate: 'ssd_mobilenetv1_model' };
const detectorOf = (d) => (d === 'accurate' ? 'accurate' : 'fast');

/** The model files must really be in the app: a dev server answers a missing file with index.html.
 *  Checks the detector asked for plus the landmark and recognition models every search needs. */
export async function modelsInstalled(fetchFn = fetch, detector = 'fast') {
  const sets = [DETECTOR_FILES[detectorOf(detector)], 'face_landmark_68_model', 'face_recognition_model'];
  try {
    for (const s of sets) {
      const r = await fetchFn(`${modelUrl()}/${s}-weights_manifest.json`);
      if (!r.ok) return false;
      if (!(await r.text()).trimStart().startsWith('[')) return false;
    }
    return true;
  } catch { return false; }
}

export function createFaceClient() {
  let worker = null, nextId = 1, backend = '';
  const pending = new Map();
  const loads = new Map(); // detector -> Promise of its init in the CURRENT worker (shared by concurrent calls)

  const start = () => {
    worker = new Worker(new URL('./face-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data }) => {
      const p = pending.get(data.id);
      if (!p) return;
      pending.delete(data.id);
      data.ok ? p.resolve(data) : p.reject(new Error(data.error));
    };
    worker.onerror = (e) => { for (const p of pending.values()) p.reject(new Error(e.message || 'Face engine crashed')); pending.clear(); stop(); };
  };
  const stop = () => { worker?.terminate(); worker = null; loads.clear(); }; // a new worker has nothing loaded
  const call = (msg, transfer = []) => {
    if (!worker) start();
    const id = nextId++;
    return new Promise((resolve, reject) => { pending.set(id, { resolve, reject }); worker.postMessage({ id, ...msg }, transfer); });
  };
  /** load one detector (plus landmarks + recognition) once per worker; a failed load is forgotten so it can be tried again */
  const ensure = (detector) => {
    const d = detectorOf(detector);
    let p = loads.get(d);
    if (!p) {
      p = (async () => {
        if (!(await modelsInstalled(fetch, d))) throw new Error('Face recognition files are not inside this app (public/face-models).');
        const r = await call({ type: 'init', modelUrl: modelUrl(), detector: d });
        backend = r.backend;
        return r;
      })();
      loads.set(d, p);
      p.catch(() => { if (loads.get(d) === p) loads.delete(d); });
    }
    return p;
  };

  return {
    /** Load the models. detector: 'fast' (default) or 'accurate'. Safe to call again: a loaded detector costs nothing. */
    init(detector = 'fast') { return ensure(detector); },
    get backend() { return backend; },

    /** Find and describe the faces on a canvas. Pass the page / region drawn by Viewer.renderRegionCanvas. */
    async detectCanvas(canvas, opts = {}) {
      const detector = opts.detector === 'both' ? 'both' : detectorOf(opts.detector); // 'both': the two detectors, every face either finds
      if (detector === 'both') { await ensure('fast'); await ensure('accurate'); } else await ensure(detector);
      // the canvas goes over as an ImageBitmap and the worker reads the pixels (no getImageData on the UI thread)
      const { msg, transfer } = await detectMessage(canvas, { ...opts, detector });
      const r = await call(msg, transfer);
      return r.faces;
    },

    /** A picture file (enrolment): the largest face in it, or null. Big photos are scaled down first. */
    async faceFromBlob(blob, opts = {}) {
      const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' }).catch(() => createImageBitmap(blob)); // a phone photo's rotation tag counts (WebKit may ignore it by default)
      const k = Math.min(1, 1600 / Math.max(bmp.width, bmp.height));
      const c = document.createElement('canvas');
      c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
      c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
      bmp.close?.();
      const faces = await this.detectCanvas(c, { minFace: 60, ...opts });
      c.width = c.height = 0;
      return faces[0] || null;
    },

    /** Stop the running job. The next call starts a fresh worker (models load again). */
    cancel() {
      for (const p of pending.values()) p.reject(new Error('Cancelled'));
      pending.clear();
      stop();
    },
    terminate() { this.cancel(); },
  };
}
