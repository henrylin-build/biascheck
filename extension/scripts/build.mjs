import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, '..');
const dist = resolve(root, 'dist');
const isSlimBuild = process.argv.includes('--slim');

function walkFiles(dir, out = []) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const p = resolve(dir, entry.name);
    if (entry.isDirectory()) {
      walkFiles(p, out);
    } else {
      out.push(p);
    }
  }
  return out;
}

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

  // 1. Copy static public assets (manifest, icons, THIRD_PARTY_NOTICES.txt, galleries, and models unless --slim)
  cpSync(resolve(root, 'public'), dist, {
    recursive: true,
    filter: (src) => {
      if (src.endsWith('.DS_Store')) return false;
      if (isSlimBuild && src.includes(`${resolve(root, 'public/models')}`)) return false;
      return true;
    },
  });

  // 2. Copy only the required onnxruntime-web JSEP WASM/MJS runtime binaries into dist/ort/
  const ortSrc = resolve(root, 'node_modules/onnxruntime-web/dist');
  const ortDst = resolve(dist, 'ort');
  mkdirSync(ortDst, { recursive: true });
  const keepOrtFiles = new Set([
    'ort-wasm-simd-threaded.jsep.wasm',
    'ort-wasm-simd-threaded.jsep.mjs',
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

  // 4b. Build Dedicated Inference Web Worker (ESM, no base64 WASM inlining!)
  await build({
    configFile: false,
    root,
    publicDir: false,
    build: {
      outDir: dist,
      emptyOutDir: false,
      sourcemap: false,
      minify: 'esbuild',
      assetsInlineLimit: 0,
      rollupOptions: {
        input: {
          'inference-worker': resolve(root, 'src/offscreen/inference.worker.ts'),
        },
        output: {
          format: 'es',
          entryFileNames: '[name].js',
          chunkFileNames: 'assets/[name]-[hash].js',
          assetFileNames: 'assets/[name].[ext]',
        },
      },
    },
  });

  // 5. Build Extension HTML Pages (Offscreen host + Popup UI)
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

  // Remove duplicate Vite-emitted wasm assets (worker loads cleanly from dist/ort/)
  for (const dir of [dist, resolve(dist, 'assets')]) {
    if (existsSync(dir)) {
      for (const file of readdirSync(dir)) {
        if (file.endsWith('.wasm')) {
          rmSync(resolve(dir, file), { force: true });
        }
      }
    }
  }

  // Strip any dead external CDN fallback URLs across ALL .js and .mjs files in dist/
  for (const file of walkFiles(dist)) {
    if (!/\.(js|mjs)$/.test(file)) continue;
    const raw = readFileSync(file, 'utf-8');
    const cleaned = raw.replace(/https?:\/\/cdn\.jsdelivr\.net\/[^"'`\s)]+/g, 'ort/');
    if (cleaned !== raw) {
      writeFileSync(file, cleaned, 'utf-8');
      console.log('Stripped dead jsdelivr fallback URL from', file);
    }
  }

  stripDsStore(dist);
  console.log(`\nBiasCheck MV3 extension built cleanly (${isSlimBuild ? 'slim' : 'full-offline'}) ->`, dist);
}

runBuild().catch((err) => {
  console.error(err);
  process.exit(1);
});
