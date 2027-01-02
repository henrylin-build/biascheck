/**
 * Thin MV3 Offscreen host that delegates all heavy ONNX Runtime work to a
 * dedicated Web Worker (`inference-worker.js`) so the shared extension main
 * thread (including Popup UI) never blocks or freezes.
 */

import type { IdentifyResponse, RuntimeMessage } from '../shared/types';
import type { WorkerIdentifyRequest } from './inference.worker';

const REQUEST_TIMEOUT_MS = 120_000;

interface PendingRequest {
  resolve: (resp: IdentifyResponse) => void;
  timer: number;
}

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, PendingRequest>();

function failAllPending(errorMsg: string) {
  for (const [id, entry] of pending.entries()) {
    pending.delete(id);
    clearTimeout(entry.timer);
    entry.resolve({
      ok: false,
      error: errorMsg,
      faces: [],
    });
  }
  worker?.terminate();
  worker = null;
}

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(chrome.runtime.getURL('inference-worker.js'), { type: 'module' });

  worker.addEventListener('message', (event: MessageEvent) => {
    const data = event.data;
    if (data?.type === 'IDLE_UNLOADED') {
      // Ignore stale idle-unload notices if new requests are already in flight
      if (pending.size === 0) {
        chrome.runtime.sendMessage({ type: 'OFFSCREEN_IDLE_UNLOAD' }).catch(() => {});
      }
      return;
    }
    if (data?.type === 'IDENTIFY_RESULT') {
      const entry = pending.get(data.id);
      if (entry) {
        pending.delete(data.id);
        clearTimeout(entry.timer);
        entry.resolve(data.response as IdentifyResponse);
      }
    }
  });

  worker.addEventListener('error', (err) => {
    console.error('[BiasCheck Offscreen] Worker crashed:', err);
    failAllPending(err.message || 'Inference worker error');
  });

  worker.addEventListener('messageerror', (err) => {
    console.error('[BiasCheck Offscreen] Worker message deserialization error:', err);
    failAllPending('Inference worker message deserialization error');
  });

  return worker;
}

chrome.runtime.onMessage.addListener((msg: RuntimeMessage, _sender, sendResponse) => {
  if (msg.type === 'OFFSCREEN_IDENTIFY') {
    const id = nextId++;
    const timer = window.setTimeout(() => {
      if (pending.has(id)) {
        console.error('[BiasCheck Offscreen] Inference request timed out:', id);
        failAllPending('Inference worker timed out');
      }
    }, REQUEST_TIMEOUT_MS);

    pending.set(id, { resolve: sendResponse, timer });

    const payload: WorkerIdentifyRequest = {
      id,
      baseUrl: chrome.runtime.getURL(''),
      imageDataUrl: msg.imageDataUrl,
      groupId: msg.groupId,
      groupIds: msg.groupIds,
      crossGroupFallback: msg.crossGroupFallback,
      settings: msg.settings,
      captureMethod: msg.captureMethod,
      cropRect: msg.cropRect,
    };

    try {
      getWorker().postMessage(payload);
    } catch (err) {
      const entry = pending.get(id);
      if (entry) {
        pending.delete(id);
        clearTimeout(entry.timer);
      }
      sendResponse({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
        faces: [],
      });
    }
    return true; // Async response
  }
  return false;
});
