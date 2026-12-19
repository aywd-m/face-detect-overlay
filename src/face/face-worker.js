// K PDF - Face recognition, Phase 2: the Web Worker. Everything heavy (models, detect, describe) runs here, off
// the UI thread. Started by face-engine.js:  new Worker(new URL('./face-worker.js', import.meta.url), { type: 'module' })
//
// Messages in:  { id, type:'init',   modelUrl, detector }
//               { id, type:'detect', bitmap | buffer, width, height, opts }   (bitmap = ImageBitmap, or buffer = RGBA; both transferred - see face-transfer.js)
// Messages out: { id, ok:true, backend }  |  { id, ok:true, faces }  |  { id, ok:false, error }
import * as faceapi from '@vladmandic/face-api';
import { createEngine } from './face-engine-core.js';
import { imageOfMessage } from './face-transfer.js';

// face-api only knows "browser" or "node"; a Worker is neither, so it has no environment and even monkeyPatch()
// throws. Give it a small one: fetch (for the model files) is the only part used. Pictures arrive as raw
// pixels, so no canvas or image element is ever created.
class NoMedia {} // face-api tests `input instanceof Image/Video`; a class nothing is an instance of keeps that test valid
const unused = () => { throw new Error('Not available in the face worker'); };
faceapi.env.setEnv({
  Canvas: typeof OffscreenCanvas !== 'undefined' ? OffscreenCanvas : NoMedia,
  CanvasRenderingContext2D: typeof OffscreenCanvasRenderingContext2D !== 'undefined' ? OffscreenCanvasRenderingContext2D : NoMedia,
  Image: NoMedia,
  ImageData: typeof ImageData !== 'undefined' ? ImageData : NoMedia,
  Video: NoMedia,
  createCanvasElement: () => new OffscreenCanvas(1, 1),
  createImageElement: unused,
  createVideoElement: unused,
  fetch: (...a) => fetch(...a),
  readFile: unused,
});

const engine = createEngine(faceapi);
let backend = '';

async function pickBackend() {
  if (backend) return backend;
  for (const b of ['webgl', 'cpu']) { // GPU first; the plain JS backend always works, only slower
    try {
      if (await faceapi.tf.setBackend(b)) {
        await faceapi.tf.ready();
        // a GPU without float textures (some older Macs) does not fail: it gives wrong numbers. Use the plain backend there.
        if (b === 'webgl' && faceapi.tf.env().getBool('WEBGL_RENDER_FLOAT32_CAPABLE') === false) continue;
        backend = faceapi.tf.getBackend(); break;
      }
    } catch { /* try the next one */ }
  }
  return backend;
}

self.onmessage = async ({ data: m }) => {
  const { id, type } = m;
  try {
    if (type === 'init') {
      await pickBackend();
      await engine.load(m.modelUrl, m.detector);
      self.postMessage({ id, ok: true, backend });
    } else if (type === 'detect') {
      const faces = await engine.detect(imageOfMessage(m), m.opts); // pixels from the transferred bitmap (OffscreenCanvas) or, on older WebViews, from the raw buffer
      self.postMessage({ id, ok: true, faces });
    } else {
      throw new Error('Unknown message: ' + type);
    }
  } catch (e) {
    self.postMessage({ id, ok: false, error: String(e?.message || e) });
  }
};
