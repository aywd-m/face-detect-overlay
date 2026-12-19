// K PDF - Face recognition, Phase 7: how a page picture gets to the face worker without freezing the UI.
// Before: the main thread read every pixel back (getImageData, ~20-40 MB for a 2500 px page) and copied it over.
// Now: the canvas becomes an ImageBitmap (cheap, async) that is TRANSFERRED to the worker; the worker draws it on an
// OffscreenCanvas and reads the pixels there. Where OffscreenCanvas / createImageBitmap are missing, the old path is used.

/** main thread: canvas -> { msg, transfer, via } for worker.postMessage */
export async function detectMessage(canvas, opts, { bitmap = true, createBitmap = globalThis.createImageBitmap, hasOffscreen = typeof OffscreenCanvas !== 'undefined' } = {}) {
  if (bitmap && typeof createBitmap === 'function' && hasOffscreen) {
    const bmp = await createBitmap(canvas);
    return { msg: { type: 'detect', bitmap: bmp, width: bmp.width, height: bmp.height, opts }, transfer: [bmp], via: 'bitmap' };
  }
  const img = canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, canvas.width, canvas.height);
  return { msg: { type: 'detect', buffer: img.data.buffer, width: img.width, height: img.height, opts }, transfer: [img.data.buffer], via: 'pixels' };
}

/** worker: the message -> { data (RGBA), width, height } */
export function imageOfMessage(m, Offscreen = globalThis.OffscreenCanvas) {
  if (m.bitmap) {
    const g = new Offscreen(m.width, m.height).getContext('2d', { willReadFrequently: true });
    if (!g) throw new Error('No 2d context in the face worker');
    g.drawImage(m.bitmap, 0, 0);
    m.bitmap.close?.();
    const d = g.getImageData(0, 0, m.width, m.height);
    return { data: d.data, width: d.width, height: d.height };
  }
  return { data: new Uint8ClampedArray(m.buffer), width: m.width, height: m.height };
}
