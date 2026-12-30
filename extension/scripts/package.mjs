import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { dirname, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, '..');
const dist = resolve(root, 'dist');
const releaseDir = resolve(root, 'release');

const ALLOWED_PERMISSIONS = new Set(['activeTab', 'offscreen', 'storage']);
const ALLOWED_HOSTS = new Set(['https://www.youtube.com/*']);
const ALLOWED_URL_PATTERNS = [
  /^https:\/\/www\.youtube\.com\/\*?$/,
  /^https?:\/\/www\.w3\.org\//,
  /^https:\/\/web\.dev\/cross-origin-isolation-guide\/$/,
  /^https?:\/\/www\.apache\.org\/licenses\//,
];

function walkFiles(dir, out = []) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = resolve(dir, entry.name);
    if (entry.isDirectory()) walkFiles(full, out);
    else out.push(full);
  }
  return out;
}

function auditDist() {
  console.log('=== Running Chrome Web Store Pre-Submission Audit ===');
  const failures = [];

  // 1. Check root manifest.json
  const manifestPath = resolve(dist, 'manifest.json');
  if (!existsSync(manifestPath)) {
    throw new Error('dist/manifest.json missing! Run npm run build first.');
  }
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf-8'));

  if (manifest.manifest_version !== 3) {
    failures.push(`manifest_version must be 3 (got ${manifest.manifest_version})`);
  }

  for (const perm of manifest.permissions ?? []) {
    if (!ALLOWED_PERMISSIONS.has(perm)) {
      failures.push(`Unexpected manifest permission: ${perm}`);
    }
  }
  for (const host of manifest.host_permissions ?? []) {
    if (!ALLOWED_HOSTS.has(host)) {
      failures.push(`Overly broad host_permission (CWS manual review risk): ${host}`);
    }
  }

  const csp = manifest.content_security_policy?.extension_pages ?? '';
  if (/https?:\/\//i.test(csp)) {
    failures.push(`External URL found in extension_pages CSP: ${csp}`);
  }

  // 2. Verify local ORT JSEP WASM runtime & dedicated worker exist
  for (const f of [
    'inference-worker.js',
    'ort/ort-wasm-simd-threaded.jsep.wasm',
    'ort/ort-wasm-simd-threaded.jsep.mjs',
  ]) {
    if (!existsSync(resolve(dist, f))) {
      failures.push(`Missing local ORT runtime file: ${f}`);
    }
  }

  // 3. Verify all gallery JSONs referenced by groups.json exist
  const groupsJson = JSON.parse(readFileSync(resolve(dist, 'galleries/groups.json'), 'utf-8'));
  for (const g of groupsJson.groups) {
    for (const tier of ['hd', 'lite']) {
      const rel = g.galleries[tier];
      if (!existsSync(resolve(dist, rel))) {
        failures.push(`Missing gallery file for ${g.displayName} (${tier}): ${rel}`);
      }
    }
  }

  // 4. Verify HD + Lite ONNX models exist for offline build
  const requiredModels = [
    'models/det_500m.onnx',
    'models/w600k_mbf.onnx',
    'models/det_10g_int8_qdq.onnx',
    'models/w600k_r50_int8_qdq.onnx',
  ];
  for (const m of requiredModels) {
    if (!existsSync(resolve(dist, m))) {
      failures.push(`Missing bundled offline model: ${m}`);
    }
  }

  // 5. Scan ALL text assets in dist/ for external URLs & junk files
  const allFiles = walkFiles(dist);
  const urlRegex = /https?:\/\/[^\s"'`<>)}\]]+/g;
  const externalHits = [];

  for (const file of allFiles) {
    const rel = relative(dist, file);
    if (rel.endsWith('.DS_Store') || rel.endsWith('.map')) {
      failures.push(`Junk/sourcemap file found in dist: ${rel}`);
      continue;
    }
    if (!/\.(js|mjs|html|css|json)$/.test(rel)) continue;
    const text = readFileSync(file, 'utf-8');
    const matches = text.match(urlRegex) ?? [];
    for (const url of matches) {
      const allowed = ALLOWED_URL_PATTERNS.some((re) => re.test(url));
      if (!allowed) {
        externalHits.push(`${rel} -> ${url}`);
      }
    }
  }

  if (externalHits.length > 0) {
    failures.push(`External URLs found in dist bundle:\n  - ${externalHits.join('\n  - ')}`);
  }

  if (failures.length > 0) {
    console.error('\n[AUDIT FAILED]:');
    for (const f of failures) console.error('  ✗', f);
    process.exit(1);
  }

  console.log('  ✓ manifest.json permissions minimal (activeTab, offscreen, storage)');
  console.log('  ✓ host_permissions locked to https://www.youtube.com/*');
  console.log('  ✓ Local ORT WASM/MJS runtime verified in dist/ort/');
  console.log(`  ✓ ${groupsJson.groups.length} group galleries + HD & Lite models verified locally`);
  console.log('  ✓ ZERO external CDN URLs or junk files found anywhere in dist/');
  return manifest;
}

function createCwsZip(version) {
  mkdirSync(releaseDir, { recursive: true });
  const zipPath = resolve(releaseDir, `biascheck-v${version}.zip`);
  rmSync(zipPath, { force: true });

  // Package contents of dist/ directly so manifest.json is at ZIP root!
  execFileSync('zip', ['-r', '-q', zipPath, '.'], { cwd: dist });

  // Verify manifest.json is literally at root of archive
  const listing = execFileSync('unzip', ['-Z1', zipPath], { encoding: 'utf-8' })
    .split('\n')
    .map((s) => s.trim())
    .filter(Boolean);

  if (!listing.includes('manifest.json')) {
    throw new Error('ZIP root check failed: manifest.json is not at archive root!');
  }

  const sizeMb = (statSync(zipPath).size / (1024 * 1024)).toFixed(2);
  console.log(`\n=== Chrome Web Store ZIP Ready ===`);
  console.log(`  Archive : ${zipPath}`);
  console.log(`  Size    : ${sizeMb} MB (${listing.length} files)`);
  console.log(`  Root    : manifest.json verified at archive root ✓`);
}

const manifest = auditDist();
createCwsZip(manifest.version);
