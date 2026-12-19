// Copies ONLY what the app needs into dist/ (Tauri bundles dist/). Leaves out: node_modules, _Sample (your test
// videos), test, mockup, the unused K PDF engine (src/face) and the dev server.
import { rmSync, mkdirSync, cpSync, existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const out = join(root, 'dist');
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
import { readFileSync, writeFileSync } from 'node:fs';
const stamp = new Date().toISOString().slice(0, 16).replace('T', ' ');
writeFileSync(join(out, 'index.html'), readFileSync(join(root, 'index.html'), 'utf8').replace('<meta name="build" content="source">', `<meta name="build" content="${stamp}">`));
cpSync(join(root, 'src'), join(out, 'src'), { recursive: true, filter: (p) => !p.includes(`${join('src', 'face')}`) || p.endsWith('src') });
// models: the Human engine (default) and the face-api tiny engine
if (!existsSync(join(root, 'public', 'human-models'))) throw new Error('Missing public/human-models (run npm run vendor)');
cpSync(join(root, 'public', 'human-models'), join(out, 'public', 'human-models'), { recursive: true });
cpSync(join(root, 'public', 'yunet-models'), join(out, 'public', 'yunet-models'), { recursive: true }); // YuNet engine (small faces)
// the face-api engine only uses its tiny detector (the other face-api nets belong to the unused K PDF engine)
for (const f of ['tiny_face_detector_model-weights_manifest.json', 'tiny_face_detector_model.bin']) {
  mkdirSync(join(out, 'public', 'face-models'), { recursive: true });
  cpSync(join(root, 'public', 'face-models', f), join(out, 'public', 'face-models', f));
}
console.log('web files ready in dist/');
