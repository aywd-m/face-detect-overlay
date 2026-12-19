// Copies the face models K PDF needs from node_modules into public/face-models/ (Vite then ships them in
// dist/, and Tauri embeds them in every installer: nothing is downloaded, the app stays offline).
// Run:  node scripts/copy-face-models.mjs        (also add it to "prebuild" / "predev" if you like)
import { mkdirSync, copyFileSync, existsSync, statSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const require = createRequire(join(root, 'package.json'));
const pkgDir = dirname(require.resolve('@vladmandic/face-api/package.json'));
const from = join(pkgDir, 'model');
const to = join(root, 'public', 'face-models');

const SETS = ['tiny_face_detector_model', 'ssd_mobilenetv1_model', 'face_landmark_68_model', 'face_recognition_model'];
mkdirSync(to, { recursive: true });
let bytes = 0;
for (const s of SETS) {
  for (const f of [`${s}-weights_manifest.json`, `${s}.bin`]) {
    const src = join(from, f);
    if (!existsSync(src)) throw new Error(`Missing in @vladmandic/face-api: ${f}`);
    copyFileSync(src, join(to, f));
    bytes += statSync(src).size;
  }
}
console.log(`face models copied to public/face-models (${(bytes / 1048576).toFixed(1)} MB)`);
