import {
  ALL_GROUPS_ID,
  DEFAULT_SETTINGS,
  type ActivePageInfoResponse,
  type ExecutionProviderMode,
  type ExtensionSettings,
  type GroupConfig,
  type GroupsRegistry,
  type InferenceTelemetry,
  type ModelTier,
  type RuntimeMessage,
} from '../shared/types';

const pageStatusEl = document.getElementById('pageStatus')!;
const groupCountBadge = document.getElementById('groupCountBadge')!;
const identifyBtn = document.getElementById('identifyBtn') as HTMLButtonElement;
const groupSelect = document.getElementById('groupSelect') as HTMLSelectElement;
const modelTierSelect = document.getElementById('modelTierSelect') as HTMLSelectElement;
const providerSelect = document.getElementById('providerSelect') as HTMLSelectElement;
const allowDupCheck = document.getElementById('allowDupCheck') as HTMLInputElement;
const showUnknownCheck = document.getElementById('showUnknownCheck') as HTMLInputElement;
const telemetryBodyEl = document.getElementById('telemetryBody')!;

type ActiveTabState = 'non-youtube' | 'no-video' | 'needs-reload' | 'ready' | 'error';

let settingsWriteQueue: Promise<void> = Promise.resolve();
let loadedGroups: GroupConfig[] = [];
let defaultGroupName = 'Auto';
let activeTabState: ActiveTabState = 'non-youtube';
let isShortsTab = false;
let detectedGroupName: string | null = null;
let tabStatusError: string | null = null;

function isYouTubeUrl(url?: string): boolean {
  if (!url) return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'https:' && parsed.hostname === 'www.youtube.com';
  } catch {
    return false;
  }
}

async function loadSettings(): Promise<ExtensionSettings> {
  const res = await chrome.storage.local.get('biascheckSettings');
  return { ...DEFAULT_SETTINGS, ...(res.biascheckSettings ?? {}) };
}

function saveSettings(partial: Partial<ExtensionSettings>): Promise<void> {
  const next = settingsWriteQueue.then(
    async () => {
      const current = await loadSettings();
      const merged = { ...current, ...partial };
      await chrome.storage.local.set({ biascheckSettings: merged });
    },
    async () => {
      const current = await loadSettings();
      const merged = { ...current, ...partial };
      await chrome.storage.local.set({ biascheckSettings: merged });
    }
  );
  settingsWriteQueue = next.catch(() => undefined);
  return next;
}

function renderTelemetry(t?: InferenceTelemetry) {
  if (!t) return;
  const modeLabel = t.modelTier === 'hd' ? 'HD' : 'Lite';
  const engineLabel = t.provider === 'webgpu' ? 'GPU' : 'CPU';

  telemetryBodyEl.textContent = '';

  telemetryBodyEl.appendChild(document.createTextNode('Mode: '));
  const modeBold = document.createElement('strong');
  modeBold.textContent = modeLabel;
  telemetryBodyEl.appendChild(modeBold);
  telemetryBodyEl.appendChild(document.createTextNode(` (${engineLabel}) • ${t.totalMs}ms`));
  telemetryBodyEl.appendChild(document.createElement('br'));
  telemetryBodyEl.appendChild(
    document.createTextNode(`Faces: ${t.faceCount} • Det ${t.detMs}ms / ID ${t.recMs}ms`)
  );
}

function updatePageStatus() {
  if (activeTabState === 'error') {
    pageStatusEl.textContent = tabStatusError || 'Unable to inspect the active tab.';
    identifyBtn.disabled = true;
    return;
  }
  if (activeTabState === 'non-youtube') {
    pageStatusEl.textContent = 'Switch to a www.youtube.com tab to use Pause-to-ID.';
    identifyBtn.disabled = true;
    return;
  }
  if (activeTabState === 'needs-reload') {
    pageStatusEl.textContent = 'Reload this YouTube tab once to activate BiasCheck.';
    identifyBtn.disabled = true;
    return;
  }
  if (activeTabState === 'no-video') {
    pageStatusEl.textContent = 'Open a YouTube video or Shorts page to identify members.';
    identifyBtn.disabled = true;
    return;
  }

  identifyBtn.disabled = false;
  const surface = isShortsTab ? 'YouTube Shorts' : 'YouTube';
  const selectedId = groupSelect.value;
  if (selectedId === ALL_GROUPS_ID) {
    pageStatusEl.textContent = `Target: All ${loadedGroups.length} Groups (Cha) — Ready on ${surface}`;
  } else if (selectedId !== 'auto') {
    const manualGroup = loadedGroups.find((g) => g.id === selectedId);
    const name = manualGroup ? manualGroup.displayName : selectedId;
    pageStatusEl.textContent = `Target: ${name} — Ready on ${surface}`;
  } else if (detectedGroupName) {
    pageStatusEl.textContent = `Auto-detected: ${detectedGroupName} — Ready on ${surface}`;
  } else if (isShortsTab) {
    pageStatusEl.textContent = `Auto (All ${loadedGroups.length} Groups Cha mode) — Ready on ${surface}`;
  } else {
    pageStatusEl.textContent = `Auto (default: ${defaultGroupName}) — Ready on ${surface}`;
  }
}

async function init() {
  try {
    // 1. Populate group registry dropdown (sorted alphabetically, Auto-detect stays first)
    const regResp = await fetch(chrome.runtime.getURL('galleries/groups.json'));
    if (!regResp.ok) {
      throw new Error(`Failed to load groups registry (HTTP ${regResp.status})`);
    }
    const registry = (await regResp.json()) as GroupsRegistry;
    loadedGroups = registry.groups;
    defaultGroupName = registry.groups[0]?.displayName ?? 'Auto';

    groupCountBadge.textContent = `${registry.groups.length} ${registry.groups.length === 1 ? 'Group' : 'Groups'}`;

    const allOpt = document.createElement('option');
    allOpt.value = ALL_GROUPS_ID;
    allOpt.textContent = `All ${registry.groups.length} Groups (Cross-Group / Cha)`;
    groupSelect.appendChild(allOpt);

    const sortedGroups = [...registry.groups].sort((a, b) =>
      a.displayName.localeCompare(b.displayName)
    );
    for (const g of sortedGroups) {
      const opt = document.createElement('option');
      opt.value = g.id;
      opt.textContent = `${g.displayName} (${g.koreanName})`;
      groupSelect.appendChild(opt);
    }

    // 2. Restore saved settings (validate selectedGroupId against current options)
    const settings = await loadSettings();
    const validGroupIds = new Set(['auto', ALL_GROUPS_ID, ...registry.groups.map((g) => g.id)]);
    const restoredGroupId = validGroupIds.has(settings.selectedGroupId)
      ? settings.selectedGroupId
      : 'auto';
    groupSelect.value = restoredGroupId;
    if (restoredGroupId !== settings.selectedGroupId) {
      saveSettings({ selectedGroupId: 'auto' }).catch(() => {});
    }
    modelTierSelect.value = settings.modelTier;
    providerSelect.value = settings.providerMode;
    allowDupCheck.checked = settings.allowDuplicates;
    showUnknownCheck.checked = settings.showUnknown;

    // 3. Load last telemetry from session storage
    try {
      const sess = await chrome.storage.session.get('lastTelemetry');
      renderTelemetry(sess.lastTelemetry as InferenceTelemetry | undefined);
    } catch {
      // Ignore optional telemetry read failures
    }

    // 4. Inspect active YouTube tab
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab?.id && isYouTubeUrl(tab.url)) {
      try {
        const info = (await chrome.tabs.sendMessage(tab.id, {
          type: 'GET_ACTIVE_PAGE_INFO',
        } satisfies RuntimeMessage)) as ActivePageInfoResponse | undefined;
        if (info?.ok === false) {
          activeTabState = 'error';
          tabStatusError = info.error
            ? `BiasCheck could not load group data: ${info.error}`
            : 'BiasCheck could not inspect this YouTube page.';
        } else if (info?.isYouTubeWatch) {
          activeTabState = 'ready';
          isShortsTab = Boolean(info.isShorts);
          detectedGroupName = info.detectedGroupName ?? null;
        } else {
          activeTabState = 'no-video';
          isShortsTab = Boolean(info?.isShorts);
        }
      } catch {
        activeTabState = 'needs-reload';
      }
    } else {
      activeTabState = 'non-youtube';
    }
    updatePageStatus();

    // 5. Bind UI events
    groupSelect.addEventListener('change', () => {
      updatePageStatus();
      saveSettings({ selectedGroupId: groupSelect.value }).catch(() => {});
    });
    modelTierSelect.addEventListener('change', () => {
      saveSettings({ modelTier: modelTierSelect.value as ModelTier }).catch(() => {});
    });
    providerSelect.addEventListener('change', () => {
      saveSettings({ providerMode: providerSelect.value as ExecutionProviderMode }).catch(() => {});
    });
    allowDupCheck.addEventListener('change', () => {
      saveSettings({ allowDuplicates: allowDupCheck.checked }).catch(() => {});
    });
    showUnknownCheck.addEventListener('change', () => {
      saveSettings({ showUnknown: showUnknownCheck.checked }).catch(() => {});
    });

    identifyBtn.addEventListener('click', async () => {
      if (!tab?.id) return;
      try {
        await settingsWriteQueue;
        await chrome.tabs.sendMessage(tab.id, {
          type: 'TRIGGER_IDENTIFY_FROM_POPUP',
        } satisfies RuntimeMessage);
        window.close();
      } catch {
        activeTabState = 'needs-reload';
        updatePageStatus();
      }
    });
  } catch (err) {
    activeTabState = 'error';
    tabStatusError =
      err instanceof Error
        ? `Failed to initialize BiasCheck: ${err.message}`
        : 'Failed to initialize BiasCheck.';
    groupCountBadge.textContent = 'Error';
    updatePageStatus();
  }
}

init();
