import {
  DEFAULT_SETTINGS,
  type ExtensionSettings,
  type IdentifyResponse,
  type RuntimeMessage,
} from '../shared/types';

const OFFSCREEN_PATH = 'offscreen.html';
let creatingOffscreen: Promise<void> | null = null;

async function getSettings(): Promise<ExtensionSettings> {
  const stored = await chrome.storage.local.get('biascheckSettings');
  return { ...DEFAULT_SETTINGS, ...(stored.biascheckSettings ?? {}) };
}

async function ensureOffscreenDocument(): Promise<void> {
  const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_PATH);
  const contexts = await chrome.runtime.getContexts({
    contextTypes: [chrome.runtime.ContextType.OFFSCREEN_DOCUMENT],
    documentUrls: [offscreenUrl],
  });
  if (contexts.length > 0) return;

  if (creatingOffscreen) {
    await creatingOffscreen;
    return;
  }

  creatingOffscreen = chrome.offscreen
    .createDocument({
      url: OFFSCREEN_PATH,
      reasons: [chrome.offscreen.Reason.WORKERS],
      justification: 'Run local on-device ONNX Runtime Web face detection and recognition',
    })
    .finally(() => {
      creatingOffscreen = null;
    });

  await creatingOffscreen;
}

async function closeOffscreenDocument(): Promise<void> {
  try {
    await chrome.offscreen.closeDocument();
  } catch {
    // Document may already be closed
  }
}

async function dispatchToOffscreen(
  payload: Omit<Extract<RuntimeMessage, { type: 'OFFSCREEN_IDENTIFY' }>, 'type' | 'settings'>
): Promise<IdentifyResponse> {
  const settings = await getSettings();
  await ensureOffscreenDocument();

  const response = (await chrome.runtime.sendMessage({
    type: 'OFFSCREEN_IDENTIFY',
    ...payload,
    settings,
  } satisfies RuntimeMessage)) as IdentifyResponse;

  if (response?.telemetry) {
    await chrome.storage.session.set({ lastTelemetry: response.telemetry });
  }
  return response;
}

chrome.runtime.onMessage.addListener((msg: RuntimeMessage, sender, sendResponse) => {
  if (msg.type === 'IDENTIFY_FRAME') {
    dispatchToOffscreen({
      imageDataUrl: msg.imageDataUrl,
      videoWidth: msg.videoWidth,
      videoHeight: msg.videoHeight,
      groupId: msg.groupId,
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
    closeOffscreenDocument();
    return false;
  }

  return false;
});

// Keyboard shortcut (Alt+I) -> trigger active YouTube tab
chrome.commands.onCommand.addListener(async (command) => {
  if (command !== 'identify-frame') return;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tab?.id && tab.url?.includes('youtube.com')) {
    chrome.tabs.sendMessage(tab.id, { type: 'TRIGGER_IDENTIFY_FROM_POPUP' }).catch(() => {});
  }
});
