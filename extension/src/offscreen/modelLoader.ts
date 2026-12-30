/**
 * Local-first + Cache API model loader.
 *
 * - Default (100% Offline CWS build): loads bundled ONNX weights directly from
 *   chrome.runtime.getURL('models/...'), making zero external network requests.
 * - Optional Slim/CDN build: if REMOTE_MODEL_BASE_URL is configured and the
 *   local file is absent, downloads the model once from CDN and persists it in
 *   the browser Cache API ('biascheck-models-v1') for instant offline reuse.
 */

const MODEL_CACHE_NAME = 'biascheck-models-v1';

// Leave empty for 100% offline Chrome Web Store builds (zero external network requests).
// For slim CDN builds, set via VITE_MODEL_CDN_BASE at build time (e.g. Cloudflare R2 URL).
const REMOTE_MODEL_BASE_URL = (import.meta.env.VITE_MODEL_CDN_BASE as string | undefined)?.replace(/\/+$/, '') ?? '';

export interface LoadedModelBuffer {
  buffer: Uint8Array;
  source: 'bundled' | 'cache' | 'cdn';
}

export async function loadModelBuffer(relPath: string): Promise<LoadedModelBuffer> {
  const localUrl = chrome.runtime.getURL(relPath);

  // 1. Always try bundled local extension asset first (100% offline & Airplane-Mode safe)
  try {
    const localResp = await fetch(localUrl);
    if (localResp.ok) {
      const ab = await localResp.arrayBuffer();
      return { buffer: new Uint8Array(ab), source: 'bundled' };
    }
  } catch {
    // Not bundled (e.g. slim CDN build); fall through to Cache API / CDN if configured
  }

  if (!REMOTE_MODEL_BASE_URL) {
    throw new Error(`Model asset missing from extension bundle: ${relPath}`);
  }

  const remoteUrl = `${REMOTE_MODEL_BASE_URL}/${relPath.replace(/^\/+/, '')}`;
  const cache = await caches.open(MODEL_CACHE_NAME);

  // 2. Check persistent Cache API
  const cached = await cache.match(remoteUrl);
  if (cached && cached.ok) {
    const ab = await cached.arrayBuffer();
    return { buffer: new Uint8Array(ab), source: 'cache' };
  }

  // 3. Download once from configured remote CDN and cache permanently
  const remoteResp = await fetch(remoteUrl);
  if (!remoteResp.ok) {
    throw new Error(`Failed to fetch model (${remoteResp.status}): ${relPath}`);
  }
  await cache.put(remoteUrl, remoteResp.clone());
  const ab = await remoteResp.arrayBuffer();
  return { buffer: new Uint8Array(ab), source: 'cdn' };
}
