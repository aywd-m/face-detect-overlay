// Refreshes the vendored copies (the app never loads anything from node_modules or the internet at run time):
//   src/vendor/human.esm.js, src/vendor/face-api.esm.js, public/human-models/*, public/face-models/tiny_face_detector*
// Run:  npm run vendor      (needs `npm install` first; versions are pinned in package.json)
import { mkdirSync, copyFileSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const pkg = (n) => join(root, 'node_modules', n);
const copy = (from, to) => { if (!existsSync(from)) throw new Error('Missing: ' + from + ' (run npm install)'); mkdirSync(dirname(to), { recursive: true }); copyFileSync(from, to); console.log('copied', to.replace(root + '/', '')); };

copy(join(pkg('@vladmandic/human'), 'dist', 'human.esm.js'), join(root, 'src/vendor/human.esm.js'));
copy(join(pkg('@vladmandic/face-api'), 'dist', 'face-api.esm.js'), join(root, 'src/vendor/face-api.esm.js'));
// ONNX Runtime (WebAssembly build) for the YuNet engine. The YuNet model itself (public/yunet-models/face_detection_yunet_2023mar.onnx, 232,589 bytes,
// sha256 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4) comes from the OpenCV model zoo and is NOT in npm: download it once by hand.
for (const f of ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) copy(join(pkg('onnxruntime-web'), 'dist', f), join(root, 'src/vendor', f));
for (const f of ['blazeface.json', 'blazeface.bin', 'facemesh.json', 'facemesh.bin', 'faceres.json', 'faceres.bin']) copy(join(pkg('@vladmandic/human'), 'models', f), join(root, 'public/human-models', f));
for (const f of ['tiny_face_detector_model-weights_manifest.json', 'tiny_face_detector_model.bin']) copy(join(pkg('@vladmandic/face-api'), 'model', f), join(root, 'public/face-models', f));
