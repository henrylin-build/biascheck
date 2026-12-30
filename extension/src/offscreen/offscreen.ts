import * as ort from 'onnxruntime-web/webgpu';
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
  RuntimeMessage,
} from '../shared/types';
import { alignFaceToImageData } from '../shared/umeyama';
import { loadModelBuffer } from './modelLoader';

const IDLE_UNLOAD_MS = 3 * 60 * 1000; // Auto-release models after 3 min idle -> 0 MB RAM

const MODEL_FILES: Record<ModelTier, { det: string; rec: string }> = {
  hd: {
    det: 'models/det_10g_int8_qdq.onnx',
    rec: 'models/w600k_r50_int8_qdq.onnx',
  },
  lite: {
    det: 'models/det_500m.onnx',
    rec: 'models/w600k_mbf.onnx',
  },
};

// Strictly pin ORT WASM runtime to local extension files (zero external CDN requests)
const localOrtDir = chrome.runtime.getURL('ort/');
ort.env.wasm.wasmPaths = {
  mjs: `${localOrtDir}ort-wasm-simd-threaded.asyncify.mjs`,
  wasm: `${localOrtDir}ort-wasm-simd-threaded.asyncify.wasm`,
};
ort.env.wasm.proxy = false;
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(4, navigator.hardwareConcurrency || 2)
  : 1;
ort.env.logLevel = 'error';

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

let engine: LoadedEngine | null = null;
let engineLoading: Promise<LoadedEngine> | null = null;
let registryCache: GroupsRegistry | null = null;
const galleryCache = new Map<string, ClosedSetMatcher>();
let idleTimer: number | null = null;

const srcCanvas = document.createElement('canvas');
const detCanvas = document.createElement('canvas');
const alignCanvas = document.createElement('canvas');

function resetIdleTimer() {
  if (idleTimer !== null) {
    clearTimeout(idleTimer);
  }
  idleTimer = self.setTimeout(async () => {
    await releaseEngine();
    chrome.runtime.sendMessage({ type: 'OFFSCREEN_IDLE_UNLOAD' }).catch(() => {});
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

async function createSessionWithFallback(
  relPath: string,
  providerMode: ExecutionProviderMode
): Promise<{ session: ort.InferenceSession; provider: 'webgpu' | 'wasm' }> {
  const { buffer } = await loadModelBuffer(relPath);
  const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;

  if (providerMode === 'webgpu' || (providerMode === 'auto' && hasWebGpu)) {
    try {
      const session = await ort.InferenceSession.create(buffer, {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      });
      return { session, provider: 'webgpu' };
    } catch (err) {
      if (providerMode === 'webgpu') {
        console.warn('[BiasCheck] Forced WebGPU failed, falling back to WASM:', err);
      }
    }
  }

  const session = await ort.InferenceSession.create(buffer, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  return { session, provider: 'wasm' };
}

async function ensureEngine(
  tier: ModelTier,
  providerMode: ExecutionProviderMode
): Promise<{ engine: LoadedEngine; loadMs: number }> {
  if (engine && engine.tier === tier && engine.providerMode === providerMode) {
    return { engine, loadMs: 0 };
  }

  if (engineLoading) {
    const loaded = await engineLoading;
    if (loaded.tier === tier && loaded.providerMode === providerMode) {
      return { engine: loaded, loadMs: 0 };
    }
  }

  const t0 = performance.now();
  await releaseEngine();

  const files = MODEL_FILES[tier];

  engineLoading = (async () => {
    const [detRes, recRes] = await Promise.all([
      createSessionWithFallback(files.det, providerMode),
      createSessionWithFallback(files.rec, providerMode),
    ]);
    const loaded: LoadedEngine = {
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
    engine = loaded;
    engineLoading = null;
    return loaded;
  })();

  const loaded = await engineLoading;
  return { engine: loaded, loadMs: Math.round(performance.now() - t0) };
}

async function getRegistry(): Promise<GroupsRegistry> {
  if (registryCache) return registryCache;
  const resp = await fetch(chrome.runtime.getURL('galleries/groups.json'));
  registryCache = (await resp.json()) as GroupsRegistry;
  return registryCache;
}

async function getMatcher(groupId: string, tier: ModelTier): Promise<ClosedSetMatcher> {
  const key = `${groupId}:${tier}`;
  const cached = galleryCache.get(key);
  if (cached) return cached;

  const reg = await getRegistry();
  const group = reg.groups.find((g) => g.id === groupId) ?? reg.groups[0];
  const galleryRelPath = group.galleries[tier];
  const resp = await fetch(chrome.runtime.getURL(galleryRelPath));
  const json = (await resp.json()) as GalleryJson;
  const matcher = new ClosedSetMatcher(json);
  galleryCache.set(key, matcher);
  return matcher;
}

async function decodeImageToCanvas(dataUrl: string, cropRect?: CropRect): Promise<HTMLCanvasElement> {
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

async function runIdentify(
  imageDataUrl: string,
  groupId: string,
  settings: ExtensionSettings,
  captureMethod: 'video-canvas' | 'visible-tab',
  cropRect?: CropRect
): Promise<IdentifyResponse> {
  resetIdleTimer();
  const totalStart = performance.now();

  try {
    const [{ engine: eng, loadMs }, matcher, frameCanvas] = await Promise.all([
      ensureEngine(settings.modelTier, settings.providerMode),
      getMatcher(groupId, settings.modelTier),
      decodeImageToCanvas(imageDataUrl, cropRect),
    ]);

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
    const detected = decodeScrfdOutputs(detOutputs, inSize, inSize, scale, 0.42, 0.4, 20);
    const detMs = Math.round(performance.now() - detStart);

    // Dispose detection tensors promptly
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
          groupId,
          detMs,
          recMs: 0,
          totalMs: Math.round(performance.now() - totalStart),
          loadMs,
          faceCount: 0,
          captureMethod,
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
      threshold: settings.threshold,
      highThreshold: settings.highThreshold,
      allowDuplicates: settings.allowDuplicates,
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
        groupId,
        detMs,
        recMs,
        totalMs: Math.round(performance.now() - totalStart),
        loadMs,
        faceCount: faces.length,
        captureMethod,
        timestamp: Date.now(),
      },
    };
  } catch (err) {
    console.error('[BiasCheck Offscreen] Inference failed:', err);
    return {
      ok: false,
      error: err instanceof Error ? err.message : String(err),
      faces: [],
    };
  }
}

chrome.runtime.onMessage.addListener((msg: RuntimeMessage, _sender, sendResponse) => {
  if (msg.type === 'OFFSCREEN_IDENTIFY') {
    runIdentify(
      msg.imageDataUrl,
      msg.groupId,
      msg.settings,
      msg.captureMethod,
      msg.cropRect
    ).then(sendResponse);
    return true; // Async response
  }
  return false;
});
