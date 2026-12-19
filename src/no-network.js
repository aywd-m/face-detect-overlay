// STRICT RULE OF THIS APP: nothing leaves this computer. No upload, no connection to any site.
// Import this FIRST in every page script and worker. It turns off every way a script could reach the network
// except fetching this app's own files (the model files) from its own origin. (The Content-Security-Policy in
// index.html / tauri.conf.json is the second lock, and does the same for the page's images, video and frames.)
// (ipc: / ipc.localhost = this app's own program via Tauri, page only, never workers: it only has the two window-capture commands)
const own = (u) => {
  try { const x = new URL(String(u?.url ?? u), self.location.href); return x.origin === self.location.origin || x.protocol === 'blob:' || x.protocol === 'data:' || (typeof window !== 'undefined' && !!window.__TAURI_INTERNALS__ && (x.protocol === 'ipc:' || x.hostname === 'ipc.localhost')); } catch { return false; }
};
const realFetch = self.fetch?.bind(self);
if (realFetch) self.fetch = (input, init) => (own(input) ? realFetch(input, init) : Promise.reject(new TypeError('Blocked: this app does not use the network')));
for (const name of ['XMLHttpRequest', 'WebSocket', 'EventSource', 'WebTransport', 'RTCPeerConnection', 'BroadcastChannel']) {
  try { Object.defineProperty(self, name, { value: undefined, writable: false, configurable: false }); } catch { /* already locked */ }
}
if (self.navigator?.sendBeacon) { try { self.navigator.sendBeacon = () => false; } catch { /* read-only */ } }
if (typeof self.importScripts === 'function') { const imp = self.importScripts.bind(self); self.importScripts = (...u) => { if (!u.every(own)) throw new Error('Blocked: this app does not use the network'); return imp(...u); }; }
export const NO_NETWORK = true;
