// K PDF - Face recognition: ONE shared face engine for the whole app (enrolment, page recognition).
// The engine (worker + models, tens of MB of memory) is loaded on first use and released after 5 idle minutes.
// face-engine.js is imported lazily, so the app starts and the Database works even before the face files are installed.
const IDLE_MS = 5 * 60 * 1000;
let client = null, timer = 0;

/** The shared client (call init() on it as usual; detectCanvas does that itself). Each call restarts the idle timer. */
export async function faceClient() {
  if (!client) { const m = await import('./face-engine.js'); client = m.createFaceClient(); }
  clearTimeout(timer);
  timer = setTimeout(releaseFaceClient, IDLE_MS);
  return client;
}

export function releaseFaceClient() {
  clearTimeout(timer);
  try { client?.terminate(); } catch { /* already gone */ }
  client = null;
}

/** stop the running job (Cancel). The next call starts a fresh worker. */
export function cancelFaceClient() { try { client?.cancel(); } catch { /* nothing running */ } }
