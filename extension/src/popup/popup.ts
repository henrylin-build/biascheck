import {
  DEFAULT_SETTINGS,
  type ExecutionProviderMode,
  type ExtensionSettings,
  type GroupsRegistry,
  type InferenceTelemetry,
  type ModelTier,
  type RuntimeMessage,
} from '../shared/types';

const pageStatusEl = document.getElementById('pageStatus')!;
const identifyBtn = document.getElementById('identifyBtn') as HTMLButtonElement;
const groupSelect = document.getElementById('groupSelect') as HTMLSelectElement;
const modelTierSelect = document.getElementById('modelTierSelect') as HTMLSelectElement;
const providerSelect = document.getElementById('providerSelect') as HTMLSelectElement;
const allowDupCheck = document.getElementById('allowDupCheck') as HTMLInputElement;
const telemetryBodyEl = document.getElementById('telemetryBody')!;

async function loadSettings(): Promise<ExtensionSettings> {
  const res = await chrome.storage.local.get('biascheckSettings');
  return { ...DEFAULT_SETTINGS, ...(res.biascheckSettings ?? {}) };
}

async function saveSettings(partial: Partial<ExtensionSettings>) {
  const current = await loadSettings();
  const next = { ...current, ...partial };
  await chrome.storage.local.set({ biascheckSettings: next });
}

function renderTelemetry(t?: InferenceTelemetry) {
  if (!t) return;
  telemetryBodyEl.innerHTML = [
    `Provider: <b>${t.provider.toUpperCase()}</b> | Tier: <b>${t.modelTier.toUpperCase()}</b>`,
    `Det: ${t.detMs}ms | Rec: ${t.recMs}ms | Total: <b>${t.totalMs}ms</b>`,
    `Faces: ${t.faceCount} | Capture: ${t.captureMethod}`,
  ].join('<br>');
}

async function init() {
  // 1. Populate group registry dropdown
  const regResp = await fetch(chrome.runtime.getURL('galleries/groups.json'));
  const registry = (await regResp.json()) as GroupsRegistry;
  for (const g of registry.groups) {
    const opt = document.createElement('option');
    opt.value = g.id;
    opt.textContent = `${g.displayName} (${g.koreanName})`;
    groupSelect.appendChild(opt);
  }

  // 2. Restore saved settings
  const settings = await loadSettings();
  groupSelect.value = settings.selectedGroupId;
  modelTierSelect.value = settings.modelTier;
  providerSelect.value = settings.providerMode;
  allowDupCheck.checked = settings.allowDuplicates;

  // 3. Load last telemetry from session storage
  const sess = await chrome.storage.session.get('lastTelemetry');
  renderTelemetry(sess.lastTelemetry as InferenceTelemetry | undefined);

  // 4. Inspect active YouTube tab
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tab?.id && tab.url?.includes('youtube.com')) {
    try {
      const info = await chrome.tabs.sendMessage(tab.id, {
        type: 'GET_ACTIVE_PAGE_INFO',
      } satisfies RuntimeMessage);
      if (info?.isYouTubeWatch) {
        pageStatusEl.textContent = info.detectedGroupName
          ? `Detected: ${info.detectedGroupName} — Ready on YouTube`
          : `YouTube video active (will default to ILLIT)`;
        identifyBtn.disabled = false;
      } else {
        pageStatusEl.textContent = 'Open a YouTube video page to identify members.';
        identifyBtn.disabled = true;
      }
    } catch {
      pageStatusEl.textContent = 'Reload this YouTube tab once to activate BiasCheck.';
      identifyBtn.disabled = true;
    }
  } else {
    pageStatusEl.textContent = 'Switch to a YouTube tab to use Pause-to-ID.';
    identifyBtn.disabled = true;
  }

  // 5. Bind UI events
  groupSelect.addEventListener('change', () => saveSettings({ selectedGroupId: groupSelect.value }));
  modelTierSelect.addEventListener('change', () =>
    saveSettings({ modelTier: modelTierSelect.value as ModelTier })
  );
  providerSelect.addEventListener('change', () =>
    saveSettings({ providerMode: providerSelect.value as ExecutionProviderMode })
  );
  allowDupCheck.addEventListener('change', () =>
    saveSettings({ allowDuplicates: allowDupCheck.checked })
  );

  identifyBtn.addEventListener('click', async () => {
    if (!tab?.id) return;
    await chrome.tabs.sendMessage(tab.id, {
      type: 'TRIGGER_IDENTIFY_FROM_POPUP',
    } satisfies RuntimeMessage);
    window.close();
  });
}

init();
