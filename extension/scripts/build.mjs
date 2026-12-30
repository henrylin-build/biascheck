import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, '..');
const dist = resolve(root, 'dist');
const isSlimBuild = process.argv.includes('--slim');

function stripDsStore(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const p = resolve(dir, entry.name);
    if (entry.name === '.DS_Store') {
      rmSync(p, { force: true });
    } else if (entry.isDirectory()) {
      stripDsStore(p);
    }
  }
}

async function runBuild() {
  rmSync(dist, { recursive: true, force: true });
  mkdirSync(dist, { recursive: true });

  // 1. Copy static public assets (manifest, icons, galleries, and models unless --slim)
  cpSync(resolve(root, 'public'), dist, {
    recursive: true,
    filter: (src) => {
      if (src.endsWith('.DS_Store')) return false;
      if (isSlimBuild && src.includes(`${resolve(root, 'public/models')}`)) return false;
      return true;
    },
  });

  // 2. Copy only the required onnxruntime-web WASM/JSEP runtime binaries into dist/ort/
  const ortSrc = resolve(root, 'node_modules/onnxruntime-web/dist');
  const ortDst = resolve(dist, 'ort');
  mkdirSync(ortDst, { recursive: true });
  const keepOrtFiles = new Set([
    'ort-wasm-simd-threaded.asyncify.wasm',
    'ort-wasm-simd-threaded.asyncify.mjs',
  ]);
  for (const file of readdirSync(ortSrc)) {
    if (keepOrtFiles.has(file)) {
      cpSync(resolve(ortSrc, file), resolve(ortDst, file));
    }
  }

  // 3. Build self-contained IIFE Content Script (MV3 content scripts cannot use bare ES imports)
  await build({
    configFile: false,
    root,
    publicDir: false,
    build: {
      outDir: dist,
      emptyOutDir: false,
      sourcemap: false,
      minify: 'esbuild',
      lib: {
        entry: resolve(root, 'src/content/content.ts'),
        name: 'BiasCheckContent',
        formats: ['iife'],
        fileName: () => 'content.js',
      },
      rollupOptions: {
        output: {
          extend: true,
        },
      },
    },
  });

  // Copy content overlay CSS
  cpSync(resolve(root, 'src/content/overlay.css'), resolve(dist, 'content.css'));

  // 4. Build Background Service Worker (ESM)
  await build({
    configFile: false,
    root,
    publicDir: false,
    build: {
      outDir: dist,
      emptyOutDir: false,
      sourcemap: false,
      minify: 'esbuild',
      lib: {
        entry: resolve(root, 'src/background/service-worker.ts'),
        formats: ['es'],
        fileName: () => 'service-worker.js',
      },
    },
  });

  // 5. Build Extension HTML Pages (Offscreen inference engine + Popup UI)
  await build({
    configFile: false,
    root,
    base: './',
    publicDir: false,
    build: {
      outDir: dist,
      emptyOutDir: false,
      sourcemap: false,
      minify: 'esbuild',
      rollupOptions: {
        input: {
          offscreen: resolve(root, 'offscreen.html'),
          popup: resolve(root, 'popup.html'),
        },
        output: {
          entryFileNames: 'assets/[name].js',
          chunkFileNames: 'assets/[name]-[hash].js',
          assetFileNames: 'assets/[name].[ext]',
        },
      },
    },
  });

  // Remove duplicate Vite-emitted wasm asset (offscreen loads cleanly from dist/ort/)
  const assetsDir = resolve(dist, 'assets');
  if (existsSync(assetsDir)) {
    for (const file of readdirSync(assetsDir)) {
      if (file.endsWith('.wasm')) {
        rmSync(resolve(assetsDir, file), { force: true });
      }
    }
  }

  // Strip any dead external CDN fallback URLs embedded in onnxruntime-web's bundle
  // so Chrome Web Store's static remote-code scanner sees zero CDN links.
  const offscreenJs = resolve(assetsDir, 'offscreen.js');
  if (existsSync(offscreenJs)) {
    const raw = readFileSync(offscreenJs, 'utf-8');
    const cleaned = raw.replace(/https?:\/\/cdn\.jsdelivr\.net\/[^"'`\s)]+/g, 'ort/');
    if (cleaned !== raw) {
      writeFileSync(offscreenJs, cleaned, 'utf-8');
      console.log('Stripped dead jsdelivr fallback URL from dist/assets/offscreen.js');
    }
  }

  stripDsStore(dist);
  console.log(`\nBiasCheck MV3 extension built cleanly (${isSlimBuild ? 'slim' : 'full-offline'}) ->`, dist);
}

runBuild().catch((err) => {
  console.error(err);
  process.exit(1);
});
