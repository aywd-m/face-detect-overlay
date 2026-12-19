import '../src/no-network.js'; // strict rule: nothing leaves this computer
// Detection bench: same workers and messages as the app. Prints counts only. ?v=<video path>&n=<frames>&cfg=<comma list>
const q = new URLSearchParams(location.search), out = document.getElementById('out'), video = document.getElementById('v');
const log = (s) => { out.textContent += '\n' + s; };
const W = { human: '../src/human-worker.js', yunet: '../src/yunet-worker.js', tiny: '../src/video-worker.js' };
const M = { human: '/public/human-models', yunet: '/public/yunet-models', tiny: '/public/face-models' };
// fw = frame width sent (0 = full); opts as the app sends them
const CONFIGS = {
  'human-default': { w: 'human', fw: 960, opts: { minConfidence: 0.5, tiles: 1 } },
  'human-tiles2': { w: 'human', fw: 0, opts: { minConfidence: 0.5, tiles: 2 } },
  'human-tiles3': { w: 'human', fw: 0, opts: { minConfidence: 0.5, tiles: 3 } },
  'yunet-default': { w: 'yunet', fw: 960, opts: { minConfidence: 0.5, tiles: 1 } },
  'yunet-tiles2': { w: 'yunet', fw: 0, opts: { minConfidence: 0.5, tiles: 2 } },
  'yunet-tiles3': { w: 'yunet', fw: 0, opts: { minConfidence: 0.5, tiles: 3 } },
  'tiny-416': { w: 'tiny', fw: 960, opts: { inputSize: 416, minConfidence: 0.5, tiles: 1 } },
};
const names = (q.get('cfg') || Object.keys(CONFIGS).join(',')).split(',');
let nid = 1; const pend = new Map(), workers = {};
const call = (w, m, tr = []) => new Promise((res, rej) => { const id = nid++; pend.set(id, { res, rej }); w.postMessage({ id, ...m }, tr); });
async function worker(name, key) { // one worker per config (tile memory and tracking stay separate)
  if (workers[key]) return workers[key];
  const w = new Worker(new URL(W[name], import.meta.url), { type: 'module' });
  w.onmessage = ({ data }) => { const p = pend.get(data.id); if (!p) return; pend.delete(data.id); data.ok ? p.res(data) : p.rej(new Error(data.error)); };
  const r = await call(w, { type: 'init', modelUrl: M[name] }); log(`init ${key}: ${r.backend}`);
  return (workers[key] = w);
}
const iou = (a, b) => { const x = Math.max(a.x, b.x), y = Math.max(a.y, b.y), x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h), i = Math.max(0, x2 - x) * Math.max(0, y2 - y); return Math.max(i / (a.w * a.h + b.w * b.h - i || 1), i / Math.min(a.w * a.h, b.w * b.h)); };
const seek = async (t) => { await new Promise((r) => { video.addEventListener('seeked', r, { once: true }); video.currentTime = t; }); for (let i = 0; i < 100 && video.readyState < 2; i++) await new Promise((r) => setTimeout(r, 20)); };

async function main() {
  const src = q.get('v') || '/_Sample/2.mp4', n = +(q.get('n') || 24), t0 = +(q.get('from') || 0), t1q = +(q.get('to') || 0);
  out.textContent = `video ${src}`;
  video.src = URL.createObjectURL(await (await fetch('/' + src.replace(/^\//, ''))).blob());
  await new Promise((r) => video.addEventListener('loadeddata', r, { once: true }));
  const VW = video.videoWidth, VH = video.videoHeight, dur = video.duration, t1 = t1q || dur;
  log(`size ${VW}x${VH} · ${dur.toFixed(1)} s · ${n} frames ${t0}-${t1.toFixed(1)} s`);
  for (const c of names) await worker(CONFIGS[c].w, c);
  const per = {}; for (const c of names) per[c] = { faces: 0, frames: 0, ms: 0, minPx: 1e9, boxes: [] };
  for (let k = 0; k < n; k++) {
    const t = t0 + (t1 - t0) * (k + 0.5) / n; await seek(t);
    for (const c of names) {
      const cf = CONFIGS[c], fw = cf.fw || VW, s = Math.min(1, fw / VW);
      const bmp = await createImageBitmap(video, { resizeWidth: Math.round(VW * s), resizeHeight: Math.round(VH * s) });
      const r = await call(workers[c], { type: 'detect', bitmap: bmp, opts: cf.opts }, [bmp]);
      const p = per[c]; p.faces += r.faces.length; p.frames += r.faces.length ? 1 : 0; p.ms += r.ms;
      for (const f of r.faces) { p.minPx = Math.min(p.minPx, f.w * VW); p.boxes.push({ k, ...f }); }
    }
  }
  // consensus: a face counts as real when at least 2 different ENGINES (human / yunet / tiny) found it in that frame
  const real = [];
  for (let k = 0; k < n; k++) {
    const cand = []; for (const c of names) for (const b of per[c].boxes) if (b.k === k) cand.push({ ...b, e: CONFIGS[c].w });
    const groups = []; for (const b of cand) { const g = groups.find((gr) => gr.some((x) => iou(x, b) > 0.3)); g ? g.push(b) : groups.push([b]); }
    for (const g of groups) if (new Set(g.map((b) => b.e)).size >= 2) real.push({ k, ...g[0], px: Math.max(...g.map((b) => b.w)) * VW });
  }
  log(`\nconsensus faces (>=2 engines agree): ${real.length}  · px widths: ${real.map((r) => Math.round(r.px)).sort((a, b) => a - b).join(' ')}`);
  log('config               found  frames  recall  extra  min px  ms/frame');
  for (const c of names) {
    const p = per[c], hit = real.filter((r) => p.boxes.some((b) => b.k === r.k && iou(b, r) > 0.3)).length;
    const extra = p.boxes.filter((b) => !real.some((r) => r.k === b.k && iou(b, r) > 0.3)).length;
    log(`${c.padEnd(20)} ${String(p.faces).padStart(5)}  ${String(p.frames).padStart(6)}  ${(real.length ? hit / real.length * 100 : 0).toFixed(0).padStart(5)}%  ${String(extra).padStart(5)}  ${String(p.minPx === 1e9 ? '-' : Math.round(p.minPx)).padStart(6)}  ${(p.ms / n).toFixed(0).padStart(8)}`);
  }
  for (const c of names) { const ex = per[c].boxes.filter((b) => !real.some((r) => r.k === b.k && iou(b, r) > 0.3)); if (!ex.length) continue;
    const hist = [0.5, 0.6, 0.7, 0.8, 0.9].map((t, i, a) => ex.filter((b) => b.score >= t && b.score < (a[i + 1] ?? 9)).length);
    const sz = [0, 16, 32, 64].map((t, i, a) => ex.filter((b) => b.w * VW >= t && b.w * VW < (a[i + 1] ?? 1e9)).length);
    log(`extra ${c}: score .5/.6/.7/.8/.9+ = ${hist.join('/')} · px <16/<32/<64/64+ = ${sz.join('/')}`); }
  log('\nDONE');
}
main().catch((e) => log('ERROR ' + (e?.stack || e)));
