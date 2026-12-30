/**
 * Thin MV3 Offscreen host that delegates all heavy ONNX Runtime work to a
 * dedicated Web Worker (`inference-worker.js`) so the shared extension main
 * thread (including Popup UI) never blocks or freezes.
 */

import type { IdentifyResponse, RuntimeMessage } from '../shared/types';
import type { WorkerIdentifyRequest } from './inference.worker';

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, (resp: IdentifyResponse) => void>();

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(chrome.runtime.getURL('inference-worker.js'), { type: 'module' });

  worker.addEventListener('message', (event: MessageEvent) => {
    const data = event.data;
    if (data?.type === 'IDLE_UNLOADED') {
      chrome.runtime.sendMessage({ type: 'OFFSCREEN_IDLE_UNLOAD' }).catch(() => {});
      return;
    }
    if (data?.type === 'IDENTIFY_RESULT') {
      const resolve = pending.get(data.id);
      if (resolve) {
        pending.delete(data.id);
        resolve(data.response as IdentifyResponse);
      }
    }
  });

  worker.addEventListener('error', (err) => {
    console.error('[BiasCheck Offscreen] Worker crashed:', err);
    for (const [id, resolve] of pending.entries()) {
      pending.delete(id);
      resolve({
        ok: false,
        error: err.message || 'Inference worker error',
        faces: [],
      });
    }
    worker?.terminate();
    worker = null;
  });

  return worker;
}

chrome.runtime.onMessage.addListener((msg: RuntimeMessage, _sender, sendResponse) => {
  if (msg.type === 'OFFSCREEN_IDENTIFY') {
    const id = nextId++;
    pending.set(id, sendResponse);

    const payload: WorkerIdentifyRequest = {
      id,
      baseUrl: chrome.runtime.getURL(''),
      imageDataUrl: msg.imageDataUrl,
      groupId: msg.groupId,
      settings: msg.settings,
      captureMethod: msg.captureMethod,
      cropRect: msg.cropRect,
    };
    getWorker().postMessage(payload);
    return true; // Async response
  }
  return false;
});
