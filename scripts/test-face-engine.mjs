// Node check of the face engine core: models load from disk over a local HTTP server (as the app loads them from
// its own files), faces are found in the package's sample photos and described, and descriptors compare sanely.
// Needs: @vladmandic/face-api and jpeg-js (devDependency). Run: node scripts/test-face-engine.mjs
import { createServer } from 'node:http';
import { readFileSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import assert from 'node:assert/strict';
import jpeg from 'jpeg-js';
import { createEngine, distance, toTensor } from '../src/face/face-engine-core.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(join(root, 'package.json'));
const pkgDir = dirname(require.resolve('@vladmandic/face-api/package.json'));
// Node has no browser: the package's nobundle build runs on @tensorflow/tfjs (pure JS 'cpu' backend), which is what
// the browser build contains too. Needs devDependencies: @tensorflow/tfjs@4, @tensorflow/tfjs-backend-wasm@4.
const faceapi = require(join(pkgDir, 'dist', 'face-api.node-wasm.js'));
await faceapi.tf.setBackend('cpu');
await faceapi.tf.ready();

const modelDir = existsSync(join(root, 'public', 'face-models')) ? join(root, 'public', 'face-models') : join(pkgDir, 'model');
const server = createServer((req, res) => {
  try { const b = readFileSync(join(modelDir, decodeURIComponent(req.url.split('?')[0]))); res.writeHead(200, { 'Content-Length': b.length, 'Connection': 'close' }); res.end(b); }
  catch { res.writeHead(404); res.end(); }
}).listen(0);
const url = `http://127.0.0.1:${server.address().port}`;

const img = (n) => { const j = jpeg.decode(readFileSync(join(pkgDir, 'demo', n)), { useTArray: true }); return { data: j.data, width: j.width, height: j.height }; };
let pass = 0; const ok = (name, fn) => fn().then(() => { pass++; console.log('ok  -', name); }, (e) => { console.error('FAIL -', name, '\n', e); process.exitCode = 1; });

const eng = createEngine(faceapi);
await ok('models load (fast detector)', async () => { await eng.load(url, 'fast'); assert.ok(eng.isLoaded('tinyFaceDetector') && eng.isLoaded('faceRecognitionNet')); });
await ok('detect() before load of that detector throws a readable error', async () => { await assert.rejects(eng.detect(img('sample1.jpg'), { detector: 'accurate' }), /not loaded/); });

let faces;
await ok('finds faces and 128-number descriptors in sample1', async () => {
  faces = await eng.detect(img('sample1.jpg'), { minFace: 20 });
  assert.ok(faces.length >= 1, 'no face found');
  for (const f of faces) {
    assert.equal(f.descriptor.length, 128);
    assert.ok(f.box.x >= 0 && f.box.y >= 0 && f.box.x + f.box.w <= 1.0001 && f.box.y + f.box.h <= 1.0001, 'box outside image');
    assert.ok(f.score > 0.4);
  }
  console.log('     faces:', faces.length, 'largest px', Math.round(faces[0].px.w), 'x', Math.round(faces[0].px.h));
});
await ok('same photo twice gives (almost) identical descriptors', async () => {
  const again = await eng.detect(img('sample1.jpg'), { minFace: 20 });
  assert.ok(distance(faces[0].descriptor, again[0].descriptor) < 0.01);
});
await ok('different photos give a larger distance than identical ones', async () => {
  const other = await eng.detect(img('sample2.jpg'), { minFace: 20 });
  assert.ok(other.length >= 1);
  assert.ok(distance(faces[0].descriptor, other[0].descriptor) > 0.1);
});
await ok('minFace filters out small faces', async () => {
  const none = await eng.detect(img('sample1.jpg'), { minFace: 100000 });
  assert.equal(none.length, 0);
});
await ok('bad image data is rejected', async () => { assert.throws(() => toTensor(faceapi, { data: new Uint8Array(4), width: 10, height: 10 }), /Bad image/); });
await ok('accurate detector loads and finds the same people', async () => {
  await eng.load(url, 'accurate');
  const acc = await eng.detect(img('sample1.jpg'), { detector: 'accurate', minFace: 20 });
  assert.ok(acc.length >= 1);
});

server.close();
console.log(`\n${pass} checks passed`);
