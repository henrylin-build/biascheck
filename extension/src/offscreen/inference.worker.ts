/**
 * Dedicated Web Worker for on-device ONNX Runtime Web inference.
 *
 * Running ORT inside a Dedicated Worker keeps Chrome's shared extension main
 * thread (offscreen.html + popup.html) 100% responsive at all times, and uses
 * standard JSEP ('onnxruntime-web') with strictly sequential session creation
 * to avoid Emscripten Asyncify re-entrancy deadlocks.
 */

import * as ort from 'onnxruntime-web';
import { ClosedSetMatcher, l2Normalize } from '../shared/matcher';
import { decodeScrfdOutputs, rgbaToNchwFloat32 } from '../shared/scrfd';
import type {
  CropRect,
  ExecutionProviderMode,
  ExtensionSettings,
  GalleryJson,
  GroupsRegistry,
  IdentifiedFace,
  IdentifyResponse,
  ModelTier,
} from '../shared/types';
import { alignFaceToImageData } from '../shared/umeyama';

const IDLE_UNLOAD_MS = 3 * 60 * 1000;
const MODEL_CACHE_NAME = 'biascheck-models-v1';
const REMOTE_MODEL_BASE_URL =
  (import.meta.env.VITE_MODEL_CDN_BASE as string | undefined)?.replace(/\/+$/, '') ?? '';

const MODEL_FILES: Record<ModelTier, { det: string; rec: string; isInt8: boolean }> = {
  hd: {
    det: 'models/det_10g_int8_qdq.onnx',
    rec: 'models/w600k_r50_int8_qdq.onnx',
    isInt8: true,
  },
  lite: {
    det: 'models/det_500m.onnx',
    rec: 'models/w600k_mbf.onnx',
    isInt8: false,
  },
};

export interface WorkerIdentifyRequest {
  id: number;
  baseUrl: string;
  imageDataUrl: string;
  groupId: string;
  settings: ExtensionSettings;
  captureMethod: 'video-canvas' | 'visible-tab';
  cropRect?: CropRect;
}

interface LoadedEngine {
  tier: ModelTier;
  providerMode: ExecutionProviderMode;
  activeProvider: 'webgpu' | 'wasm';
  detSession: ort.InferenceSession;
  recSession: ort.InferenceSession;
  detInputName: string;
  detOutputNames: readonly string[];
  recInputName: string;
  recOutputName: string;
}

let ortConfigured = false;
let engine: LoadedEngine | null = null;
let registryCache: GroupsRegistry | null = null;
const galleryCache = new Map<string, ClosedSetMatcher>();
let idleTimer: number | null = null;

// Serialize all worker inference calls strictly one-at-a-time
let runQueue: Promise<void> = Promise.resolve();

const srcCanvas = new OffscreenCanvas(1, 1);
const detCanvas = new OffscreenCanvas(640, 640);
const alignCanvas = new OffscreenCanvas(112, 112);

function configureOrt(baseUrl: string) {
  if (ortConfigured) return;
  const normBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  ort.env.wasm.wasmPaths = `${normBase}ort/`;
  ort.env.wasm.proxy = false;
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency || 2)
    : 1;
  ort.env.logLevel = 'error';
  ortConfigured = true;
}

function resetIdleTimer() {
  if (idleTimer !== null) {
    clearTimeout(idleTimer);
  }
  idleTimer = self.setTimeout(async () => {
    await releaseEngine();
    self.postMessage({ type: 'IDLE_UNLOADED' });
  }, IDLE_UNLOAD_MS);
}

async function releaseEngine() {
  if (engine) {
    try {
      await engine.detSession.release();
      await engine.recSession.release();
    } catch {
      // Ignore release errors
    }
    engine = null;
  }
}

async function loadModelBuffer(baseUrl: string, relPath: string): Promise<Uint8Array> {
  const normBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const localUrl = `${normBase}${relPath.replace(/^\/+/, '')}`;

  try {
    const resp = await fetch(localUrl);
    if (resp.ok) {
      return new Uint8Array(await resp.arrayBuffer());
    }
  } catch {
    // Fall through if slim build
  }

  if (!REMOTE_MODEL_BASE_URL) {
    throw new Error(`Missing bundled model: ${relPath}`);
  }

  const remoteUrl = `${REMOTE_MODEL_BASE_URL}/${relPath.replace(/^\/+/, '')}`;
  const cache = await caches.open(MODEL_CACHE_NAME);
  const cached = await cache.match(remoteUrl);
  if (cached && cached.ok) {
    return new Uint8Array(await cached.arrayBuffer());
  }

  const remoteResp = await fetch(remoteUrl);
  if (!remoteResp.ok) {
    throw new Error(`Failed to fetch model (${remoteResp.status}): ${relPath}`);
  }
  await cache.put(remoteUrl, remoteResp.clone());
  return new Uint8Array(await remoteResp.arrayBuffer());
}

async function createSessionWithFallback(
  baseUrl: string,
  relPath: string,
  providerMode: ExecutionProviderMode,
  isInt8: boolean
): Promise<{ session: ort.InferenceSession; provider: 'webgpu' | 'wasm' }> {
  const buffer = await loadModelBuffer(baseUrl, relPath);
  const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;

  // INT8 QDQ models run most reliably & without shader-compile stalls on WASM SIMD in Auto mode.
  // FP32 models (Lite) or explicit user GPU selection try WebGPU first with WASM fallback.
  const tryWebGpu =
    providerMode === 'webgpu' || (providerMode === 'auto' && hasWebGpu && !isInt8);

  if (tryWebGpu) {
    try {
      const session = await ort.InferenceSession.create(buffer.slice(), {
        executionProviders: ['webgpu', 'wasm'],
        graphOptimizationLevel: 'all',
      });
      return { session, provider: 'webgpu' };
    } catch (err) {
      console.warn('[BiasCheck Worker] WebGPU init failed, using WASM:', err);
    }
  }

  const session = await ort.InferenceSession.create(buffer, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  return { session, provider: 'wasm' };
}

async function ensureEngine(
  baseUrl: string,
  tier: ModelTier,
  providerMode: ExecutionProviderMode
): Promise<{ engine: LoadedEngine; loadMs: number }> {
  if (engine && engine.tier === tier && engine.providerMode === providerMode) {
    return { engine, loadMs: 0 };
  }

  const t0 = performance.now();
  await releaseEngine();

  const files = MODEL_FILES[tier];

  // Strictly sequential session creation — never overlap WASM runtime initialization
  const detRes = await createSessionWithFallback(baseUrl, files.det, providerMode, files.isInt8);
  const recRes = await createSessionWithFallback(baseUrl, files.rec, providerMode, files.isInt8);

  engine = {
    tier,
    providerMode,
    activeProvider:
      detRes.provider === 'webgpu' && recRes.provider === 'webgpu' ? 'webgpu' : 'wasm',
    detSession: detRes.session,
    recSession: recRes.session,
    detInputName: detRes.session.inputNames[0],
    detOutputNames: detRes.session.outputNames,
    recInputName: recRes.session.inputNames[0],
    recOutputName: recRes.session.outputNames[0],
  };

  return { engine, loadMs: Math.round(performance.now() - t0) };
}

async function getRegistry(baseUrl: string): Promise<GroupsRegistry> {
  if (registryCache) return registryCache;
  const normBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const resp = await fetch(`${normBase}galleries/groups.json`);
  registryCache = (await resp.json()) as GroupsRegistry;
  return registryCache;
}

async function getMatcher(
  baseUrl: string,
  groupId: string,
  tier: ModelTier
): Promise<ClosedSetMatcher> {
  const key = `${groupId}:${tier}`;
  const cached = galleryCache.get(key);
  if (cached) return cached;

  const reg = await getRegistry(baseUrl);
  const group = reg.groups.find((g) => g.id === groupId) ?? reg.groups[0];
  const normBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const resp = await fetch(`${normBase}${group.galleries[tier]}`);
  const json = (await resp.json()) as GalleryJson;
  const matcher = new ClosedSetMatcher(json);
  galleryCache.set(key, matcher);
  return matcher;
}

async function decodeImageToCanvas(
  dataUrl: string,
  cropRect?: CropRect
): Promise<OffscreenCanvas> {
  const blob = await (await fetch(dataUrl)).blob();
  const bitmap = await createImageBitmap(blob);

  if (cropRect && cropRect.width > 0 && cropRect.height > 0) {
    srcCanvas.width = Math.round(cropRect.width);
    srcCanvas.height = Math.round(cropRect.height);
    const ctx = srcCanvas.getContext('2d', { willReadFrequently: true })!;
    ctx.drawImage(
      bitmap,
      cropRect.x,
      cropRect.y,
      cropRect.width,
      cropRect.height,
      0,
      0,
      srcCanvas.width,
      srcCanvas.height
    );
  } else {
    srcCanvas.width = bitmap.width;
    srcCanvas.height = bitmap.height;
    const ctx = srcCanvas.getContext('2d', { willReadFrequently: true })!;
    ctx.drawImage(bitmap, 0, 0);
  }
  bitmap.close();
  return srcCanvas;
}

async function handleIdentify(req: WorkerIdentifyRequest): Promise<IdentifyResponse> {
  configureOrt(req.baseUrl);
  resetIdleTimer();
  const totalStart = performance.now();

  try {
    const [matcher, frameCanvas] = await Promise.all([
      getMatcher(req.baseUrl, req.groupId, req.settings.modelTier),
      decodeImageToCanvas(req.imageDataUrl, req.cropRect),
    ]);
    const { engine: eng, loadMs } = await ensureEngine(
      req.baseUrl,
      req.settings.modelTier,
      req.settings.providerMode
    );

    const imW = frameCanvas.width;
    const imH = frameCanvas.height;

    // 1. SCRFD Detection (640x640 top-left aspect-preserving pad)
    const detStart = performance.now();
    const inSize = 640;
    const scale = Math.min(inSize / imW, inSize / imH);
    const newW = Math.round(imW * scale);
    const newH = Math.round(imH * scale);

    detCanvas.width = inSize;
    detCanvas.height = inSize;
    const detCtx = detCanvas.getContext('2d', { willReadFrequently: true })!;
    detCtx.fillStyle = '#000';
    detCtx.fillRect(0, 0, inSize, inSize);
    detCtx.drawImage(frameCanvas, 0, 0, newW, newH);

    const detImgData = detCtx.getImageData(0, 0, inSize, inSize);
    const detInputData = rgbaToNchwFloat32(detImgData.data, inSize, inSize, 127.5, 128.0);
    const detTensor = new ort.Tensor('float32', detInputData, [1, 3, inSize, inSize]);

    const detOutMap = await eng.detSession.run({ [eng.detInputName]: detTensor });
    const detOutputs = eng.detOutputNames.map((name) => detOutMap[name].data as Float32Array);
    const detected = decodeScrfdOutputs(detOutputs, inSize, inSize, scale, 0.35, 0.4, 16);
    const detMs = Math.round(performance.now() - detStart);

    let maxRawScore = 0;
    for (let sIdx = 0; sIdx < 3; sIdx++) {
      const arr = detOutputs[sIdx];
      for (let k = 0; k < arr.length; k++) {
        if (arr[k] > maxRawScore) maxRawScore = arr[k];
      }
    }
    console.info(
      `[BiasCheck] frame=${imW}x${imH} cap=${req.captureMethod} tier=${eng.tier} ep=${eng.activeProvider} maxDet=${maxRawScore.toFixed(3)} faces=${detected.length} detMs=${detMs} loadMs=${loadMs}`
    );

    detTensor.dispose();
    for (const name of eng.detOutputNames) {
      detOutMap[name].dispose();
    }

    if (detected.length === 0) {
      return {
        ok: true,
        faces: [],
        telemetry: {
          provider: eng.activeProvider,
          modelTier: eng.tier,
          groupId: req.groupId,
          detMs,
          recMs: 0,
          totalMs: Math.round(performance.now() - totalStart),
          loadMs,
          faceCount: 0,
          captureMethod: req.captureMethod,
          timestamp: Date.now(),
        },
      };
    }

    // 2. 5-Point Umeyama Alignment + ArcFace Recognition
    const recStart = performance.now();
    const embeddings: Float32Array[] = [];
    for (const face of detected) {
      const alignedData = alignFaceToImageData(frameCanvas, face.kps, alignCanvas, 112);
      const recInputData = rgbaToNchwFloat32(alignedData.data, 112, 112, 127.5, 127.5);
      const recTensor = new ort.Tensor('float32', recInputData, [1, 3, 112, 112]);
      const recOutMap = await eng.recSession.run({ [eng.recInputName]: recTensor });
      const rawEmb = new Float32Array(recOutMap[eng.recOutputName].data as Float32Array);
      embeddings.push(l2Normalize(rawEmb));

      recTensor.dispose();
      recOutMap[eng.recOutputName].dispose();
    }
    const recMs = Math.round(performance.now() - recStart);

    // 3. Closed-Set Cosine + Hungarian Matching
    const matches = matcher.matchFaces(embeddings, {
      threshold: req.settings.threshold,
      highThreshold: req.settings.highThreshold,
      allowDuplicates: req.settings.allowDuplicates,
    });

    const faces: IdentifiedFace[] = detected.map((f, idx) => {
      const m = matches[idx];
      const x1 = Math.max(0, Math.min(imW, f.bbox[0]));
      const y1 = Math.max(0, Math.min(imH, f.bbox[1]));
      const x2 = Math.max(0, Math.min(imW, f.bbox[2]));
      const y2 = Math.max(0, Math.min(imH, f.bbox[3]));
      return {
        nx1: x1 / imW,
        ny1: y1 / imH,
        nx2: x2 / imW,
        ny2: y2 / imH,
        detScore: Number(f.score.toFixed(3)),
        facePx: Math.round(Math.min(x2 - x1, y2 - y1)),
        member: m.member,
        score: Number(m.score.toFixed(3)),
        confidence: m.confidence,
        topCandidates: m.topCandidates.map((c) => ({
          member: c.member,
          score: Number(c.score.toFixed(3)),
        })),
      };
    });

    return {
      ok: true,
      faces,
      telemetry: {
        provider: eng.activeProvider,
        modelTier: eng.tier,
        groupId: req.groupId,
        detMs,
        recMs,
        totalMs: Math.round(performance.now() - totalStart),
        loadMs,
        faceCount: faces.length,
        captureMethod: req.captureMethod,
        timestamp: Date.now(),
      },
    };
  } catch (err) {
    console.error('[BiasCheck Worker] Inference failed:', err);
    return {
      ok: false,
      error: err instanceof Error ? err.message : String(err),
      faces: [],
    };
  }
}

self.addEventListener('message', (event: MessageEvent<WorkerIdentifyRequest>) => {
  const req = event.data;
  runQueue = runQueue.then(async () => {
    const response = await handleIdentify(req);
    self.postMessage({ type: 'IDENTIFY_RESULT', id: req.id, response });
  });
});
