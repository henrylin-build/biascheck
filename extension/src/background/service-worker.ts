import {
  DEFAULT_SETTINGS,
  type ExecutionProviderMode,
  type ExtensionSettings,
  type IdentifyResponse,
  type ModelTier,
  type RuntimeMessage,
} from '../shared/types';

const OFFSCREEN_PATH = 'offscreen.html';
let creatingOffscreen: Promise<void> | null = null;
let closingOffscreen: Promise<void> | null = null;
let inFlightCount = 0;

function isYouTubeUrl(url?: string): boolean {
  if (!url) return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'https:' && parsed.hostname === 'www.youtube.com';
  } catch {
    return false;
  }
}

function clampFinite(value: unknown, fallback: number, min: number, max: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return fallback;
  return Math.max(min, Math.min(max, value));
}

async function getSettings(): Promise<ExtensionSettings> {
  const stored = await chrome.storage.local.get('biascheckSettings');
  const raw = (stored.biascheckSettings ?? {}) as Partial<ExtensionSettings>;
  const merged: ExtensionSettings = { ...DEFAULT_SETTINGS, ...raw };

  const threshold = clampFinite(merged.threshold, DEFAULT_SETTINGS.threshold, 0.05, 0.95);
  const highThreshold = Math.max(
    threshold,
    clampFinite(merged.highThreshold, DEFAULT_SETTINGS.highThreshold, 0.05, 0.99)
  );
  const modelTier: ModelTier =
    merged.modelTier === 'hd' || merged.modelTier === 'lite'
      ? merged.modelTier
      : DEFAULT_SETTINGS.modelTier;
  const providerMode: ExecutionProviderMode =
    merged.providerMode === 'auto' ||
    merged.providerMode === 'webgpu' ||
    merged.providerMode === 'wasm'
      ? merged.providerMode
      : DEFAULT_SETTINGS.providerMode;

  return {
    ...merged,
    selectedGroupId:
      typeof merged.selectedGroupId === 'string' && merged.selectedGroupId.trim()
        ? merged.selectedGroupId
        : DEFAULT_SETTINGS.selectedGroupId,
    modelTier,
    providerMode,
    allowDuplicates: Boolean(merged.allowDuplicates),
    showUnknown: Boolean(merged.showUnknown),
    threshold,
    highThreshold,
    biases:
      merged.biases && typeof merged.biases === 'object' && !Array.isArray(merged.biases)
        ? merged.biases
        : {},
  };
}

async function ensureOffscreenDocument(): Promise<void> {
  if (creatingOffscreen) {
    await creatingOffscreen;
    return;
  }

  creatingOffscreen = (async () => {
    if (closingOffscreen) {
      await closingOffscreen;
    }

    const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_PATH);
    const contexts = await chrome.runtime.getContexts({
      contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
      documentUrls: [offscreenUrl],
    });
    if (contexts.length > 0) return;

    await chrome.offscreen.createDocument({
      url: OFFSCREEN_PATH,
      reasons: [chrome.offscreen.Reason.WORKERS],
      justification: 'Run local on-device ONNX Runtime Web face detection and recognition',
    });
  })().finally(() => {
    creatingOffscreen = null;
  });

  await creatingOffscreen;
}

async function closeOffscreenDocument(): Promise<void> {
  if (inFlightCount > 0 || creatingOffscreen) return;
  if (closingOffscreen) {
    await closingOffscreen;
    return;
  }

  closingOffscreen = (async () => {
    if (inFlightCount > 0 || creatingOffscreen) return;
    try {
      await chrome.offscreen.closeDocument();
    } catch {
      // Document may already be closed
    }
  })().finally(() => {
    closingOffscreen = null;
  });

  await closingOffscreen;
}

async function sendToOffscreenWithRetry(message: RuntimeMessage): Promise<IdentifyResponse> {
  try {
    return (await chrome.runtime.sendMessage(message)) as IdentifyResponse;
  } catch (err) {
    const errMsg = err instanceof Error ? err.message : String(err);
    const isTransientOffscreenError =
      errMsg.includes('Receiving end does not exist') ||
      errMsg.includes('The message port closed before a response was received');
    if (!isTransientOffscreenError) {
      throw err;
    }
    // Offscreen module script may still be registering onMessage right after createDocument()
    await new Promise((resolve) => setTimeout(resolve, 120));
    await ensureOffscreenDocument();
    return (await chrome.runtime.sendMessage(message)) as IdentifyResponse;
  }
}

async function dispatchToOffscreen(
  payload: Omit<Extract<RuntimeMessage, { type: 'OFFSCREEN_IDENTIFY' }>, 'type' | 'settings'>
): Promise<IdentifyResponse> {
  inFlightCount++;
  try {
    const settings = await getSettings();
    await ensureOffscreenDocument();

    const response = await sendToOffscreenWithRetry({
      type: 'OFFSCREEN_IDENTIFY',
      ...payload,
      settings,
    } satisfies RuntimeMessage);

    if (response?.telemetry) {
      try {
        await chrome.storage.session.set({ lastTelemetry: response.telemetry });
      } catch {
        // Do not discard valid inference results if session storage write fails
      }
    }
    return response;
  } finally {
    inFlightCount = Math.max(0, inFlightCount - 1);
  }
}

chrome.runtime.onMessage.addListener((msg: RuntimeMessage, sender, sendResponse) => {
  if (sender.id !== chrome.runtime.id) {
    return false;
  }

  if (msg.type === 'IDENTIFY_FRAME') {
    dispatchToOffscreen({
      imageDataUrl: msg.imageDataUrl,
      videoWidth: msg.videoWidth,
      videoHeight: msg.videoHeight,
      groupId: msg.groupId,
      groupIds: msg.groupIds,
      crossGroupFallback: msg.crossGroupFallback,
      captureMethod: msg.captureMethod,
      cropRect: msg.cropRect,
    })
      .then(sendResponse)
      .catch((err) =>
        sendResponse({
          ok: false,
          error: err instanceof Error ? err.message : String(err),
          faces: [],
        } satisfies IdentifyResponse)
      );
    return true;
  }

  if (msg.type === 'CAPTURE_TAB_AND_IDENTIFY') {
    const windowId = sender.tab?.windowId;
    chrome.tabs
      .captureVisibleTab(windowId ?? chrome.windows.WINDOW_ID_CURRENT, { format: 'jpeg', quality: 92 })
      .then((dataUrl) =>
        dispatchToOffscreen({
          imageDataUrl: dataUrl,
          videoWidth: msg.videoWidth,
          videoHeight: msg.videoHeight,
          groupId: msg.groupId,
          groupIds: msg.groupIds,
          crossGroupFallback: msg.crossGroupFallback,
          captureMethod: 'visible-tab',
          cropRect: msg.cropRect,
        })
      )
      .then(sendResponse)
      .catch((err) =>
        sendResponse({
          ok: false,
          error: err instanceof Error ? err.message : String(err),
          faces: [],
        } satisfies IdentifyResponse)
      );
    return true;
  }

  if (msg.type === 'OFFSCREEN_IDLE_UNLOAD') {
    if (sender.url !== chrome.runtime.getURL(OFFSCREEN_PATH)) {
      return false;
    }
    if (inFlightCount > 0 || creatingOffscreen) {
      sendResponse({ ok: false });
      return false;
    }
    closeOffscreenDocument()
      .then(() => sendResponse({ ok: true }))
      .catch(() => sendResponse({ ok: false }));
    return true;
  }

  return false;
});

// Keyboard shortcut (Alt+I) -> trigger active YouTube tab
chrome.commands.onCommand.addListener(async (command) => {
  if (command !== 'identify-frame') return;
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab?.id && isYouTubeUrl(tab.url)) {
      await chrome.tabs.sendMessage(tab.id, { type: 'TRIGGER_IDENTIFY_FROM_POPUP' });
    }
  } catch {
    // Active tab may not have content script loaded yet
  }
});
