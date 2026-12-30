import { detectGroupFromTitle } from '../shared/groups';
import {
  DEFAULT_SETTINGS,
  type CropRect,
  type ExtensionSettings,
  type GroupConfig,
  type GroupsRegistry,
  type IdentifiedFace,
  type IdentifyResponse,
  type MemberMeta,
  type RuntimeMessage,
} from '../shared/types';

const OVERLAY_ID = 'biascheck-overlay-root';
const BUTTON_ID = 'biascheck-player-btn';
const TOAST_ID = 'biascheck-toast';

let registry: GroupsRegistry | null = null;
let lastRenderedFaces: IdentifiedFace[] = [];
let lastRenderedGroup: GroupConfig | null = null;
let isScanning = false;
let boundVideo: HTMLVideoElement | null = null;

async function loadRegistry(): Promise<GroupsRegistry> {
  if (registry) return registry;
  const resp = await fetch(chrome.runtime.getURL('galleries/groups.json'));
  registry = (await resp.json()) as GroupsRegistry;
  return registry;
}

async function getSettings(): Promise<ExtensionSettings> {
  const res = await chrome.storage.local.get('biascheckSettings');
  return { ...DEFAULT_SETTINGS, ...(res.biascheckSettings ?? {}) };
}

async function saveBiasToggle(groupId: string, stageName: string): Promise<boolean> {
  const settings = await getSettings();
  const current = new Set(settings.biases[groupId] ?? []);
  let added = false;
  if (current.has(stageName)) {
    current.delete(stageName);
  } else {
    current.add(stageName);
    added = true;
  }
  settings.biases = { ...settings.biases, [groupId]: Array.from(current) };
  await chrome.storage.local.set({ biascheckSettings: settings });
  return added;
}

function getVideoAndPlayer(): { video: HTMLVideoElement; player: HTMLElement } | null {
  const candidates: HTMLElement[] = [];
  const mainPlayer = document.querySelector<HTMLElement>('#movie_player.html5-video-player');
  if (mainPlayer) candidates.push(mainPlayer);
  const activeShort = document.querySelector<HTMLElement>(
    'ytd-reel-video-renderer[is-active] .html5-video-player'
  );
  if (activeShort) candidates.push(activeShort);
  for (const el of document.querySelectorAll<HTMLElement>('.html5-video-player')) {
    if (!candidates.includes(el)) candidates.push(el);
  }

  let best: { video: HTMLVideoElement; player: HTMLElement; area: number } | null = null;
  for (const player of candidates) {
    const rect = player.getBoundingClientRect();
    const area = rect.width * rect.height;
    if (rect.width < 120 || rect.height < 80) continue;
    const video =
      player.querySelector<HTMLVideoElement>('video.html5-main-video') ??
      player.querySelector<HTMLVideoElement>('video');
    if (!video || video.videoWidth === 0 || video.videoHeight === 0 || video.readyState < 2) {
      continue;
    }
    if (!best || area > best.area) {
      best = { video, player, area };
    }
  }
  return best ? { video: best.video, player: best.player } : null;
}

function getYouTubeTitleAndChannel(): { title: string; channel: string } {
  const titleEl =
    document.querySelector<HTMLElement>('h1.ytd-watch-metadata yt-formatted-string') ??
    document.querySelector<HTMLElement>('h1.title yt-formatted-string') ??
    document.querySelector<HTMLElement>('meta[name="title"]');
  const title =
    titleEl?.textContent?.trim() ||
    titleEl?.getAttribute('content')?.trim() ||
    document.title.replace(/\s*-\s*YouTube$/, '').trim();

  const channelEl =
    document.querySelector<HTMLElement>('#owner #channel-name a') ??
    document.querySelector<HTMLElement>('ytd-channel-name a');
  const channel = channelEl?.textContent?.trim() || '';
  return { title, channel };
}

function computeRenderedVideoBox(video: HTMLVideoElement, player: HTMLElement) {
  const vRect = video.getBoundingClientRect();
  const pRect = player.getBoundingClientRect();

  const videoAspect = video.videoWidth / video.videoHeight;
  const boxAspect = vRect.width / vRect.height;

  let renderW = vRect.width;
  let renderH = vRect.height;
  let offsetX = 0;
  let offsetY = 0;

  if (Math.abs(boxAspect - videoAspect) > 0.01) {
    if (boxAspect > videoAspect) {
      renderH = vRect.height;
      renderW = renderH * videoAspect;
      offsetX = (vRect.width - renderW) / 2;
    } else {
      renderW = vRect.width;
      renderH = renderW / videoAspect;
      offsetY = (vRect.height - renderH) / 2;
    }
  }

  return {
    left: vRect.left - pRect.left + offsetX,
    top: vRect.top - pRect.top + offsetY,
    width: renderW,
    height: renderH,
    viewportLeft: vRect.left + offsetX,
    viewportTop: vRect.top + offsetY,
  };
}

function captureVideoFrameDataUrl(video: HTMLVideoElement): {
  dataUrl: string;
  width: number;
  height: number;
} {
  // Preserve full native quality up to 1280px max dimension (clean, fast IPC)
  const maxDim = 1280;
  const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
  const w = Math.max(1, Math.round(video.videoWidth * scale));
  const h = Math.max(1, Math.round(video.videoHeight * scale));

  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D unavailable');
  ctx.drawImage(video, 0, 0, w, h);

  // Detect blank/black hardware-decoded or DRM frames and trigger visibleTab fallback
  const sample = ctx.getImageData(0, 0, w, h).data;
  let nonBlack = 0;
  const step = Math.max(4, Math.floor((w * h) / 64)) * 4;
  for (let i = 0; i < sample.length; i += step) {
    if (sample[i] + sample[i + 1] + sample[i + 2] > 12) {
      nonBlack++;
      break;
    }
  }
  if (nonBlack === 0) {
    throw new Error('Captured video frame is blank');
  }

  // Throws SecurityError if tainted (DRM content) -> caught by caller for visibleTab fallback
  const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
  return { dataUrl, width: w, height: h };
}

function clearOverlay() {
  lastRenderedFaces = [];
  lastRenderedGroup = null;
  document.getElementById(OVERLAY_ID)?.remove();
}

function showToast(
  player: HTMLElement,
  text: string,
  variant: 'info' | 'error' | 'loading' = 'info',
  groupSwitcher?: {
    groups: GroupConfig[];
    activeGroupId: string;
    onSwitch: (groupId: string) => void;
  }
) {
  document.getElementById(TOAST_ID)?.remove();
  const toast = document.createElement('div');
  toast.id = TOAST_ID;
  toast.className = `bc-toast bc-toast-${variant}`;

  if (groupSwitcher && groupSwitcher.groups.length > 1) {
    const select = document.createElement('select');
    select.className = 'bc-toast-select';
    select.title = 'Switch target group & re-identify';
    for (const g of groupSwitcher.groups) {
      const opt = document.createElement('option');
      opt.value = g.id;
      opt.textContent = g.displayName;
      if (g.id === groupSwitcher.activeGroupId) opt.selected = true;
      select.appendChild(opt);
    }
    select.addEventListener('click', (e) => e.stopPropagation());
    select.addEventListener('change', (e) => {
      e.stopPropagation();
      groupSwitcher.onSwitch(select.value);
    });
    toast.appendChild(select);
  }

  const span = document.createElement('span');
  span.textContent = text;
  toast.appendChild(span);

  if (variant !== 'loading') {
    const closeBtn = document.createElement('button');
    closeBtn.className = 'bc-toast-close';
    closeBtn.textContent = '×';
    closeBtn.title = 'Clear overlay (Esc)';
    closeBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      clearOverlay();
      toast.remove();
    });
    toast.appendChild(closeBtn);
  }

  player.appendChild(toast);
  if (variant === 'error') {
    window.setTimeout(() => toast.remove(), 4500);
  }
}

async function renderFacesOverlay(
  faces: IdentifiedFace[],
  group: GroupConfig,
  video: HTMLVideoElement,
  player: HTMLElement
) {
  document.getElementById(OVERLAY_ID)?.remove();
  lastRenderedFaces = faces;
  lastRenderedGroup = group;

  const settings = await getSettings();
  const biases = new Set(settings.biases[group.id] ?? []);
  const memberMap = new Map<string, MemberMeta>(group.members.map((m) => [m.stageName, m]));

  const box = computeRenderedVideoBox(video, player);
  const root = document.createElement('div');
  root.id = OVERLAY_ID;
  root.className = 'bc-overlay-root';

  for (const face of faces) {
    if (face.member === null && !settings.showUnknown) continue;

    const x1 = box.left + face.nx1 * box.width;
    const y1 = box.top + face.ny1 * box.height;
    const w = (face.nx2 - face.nx1) * box.width;
    const h = (face.ny2 - face.ny1) * box.height;

    const meta = face.member ? memberMap.get(face.member) : undefined;
    const color = meta?.color ?? '#94a3b8';
    const isBias = face.member ? biases.has(face.member) : false;

    const frameEl = document.createElement('div');
    frameEl.className = `bc-face-box bc-conf-${face.confidence}`;
    frameEl.style.left = `${x1}px`;
    frameEl.style.top = `${y1}px`;
    frameEl.style.width = `${w}px`;
    frameEl.style.height = `${h}px`;
    frameEl.style.setProperty('--bc-color', color);

    // Floating member name pill
    const pill = document.createElement('div');
    pill.className = 'bc-pill';
    const labelText =
      face.member === null
        ? 'Unknown'
        : face.confidence === 'medium'
          ? `${face.member}?`
          : face.member;

    const dot = document.createElement('span');
    dot.className = 'bc-dot';
    pill.appendChild(dot);

    const nameSpan = document.createElement('span');
    nameSpan.className = 'bc-name';
    nameSpan.textContent = labelText;
    pill.appendChild(nameSpan);

    if (isBias) {
      const star = document.createElement('span');
      star.className = 'bc-bias-star';
      star.textContent = '★';
      pill.appendChild(star);
    }

    // Hover mini-card with Korean name, score, top candidates, and Bias toggle
    const card = document.createElement('div');
    card.className = 'bc-card';

    const header = document.createElement('div');
    header.className = 'bc-card-header';
    header.innerHTML = meta
      ? `<strong>${meta.stageName}</strong> <span class="bc-kr">${meta.koreanName}</span>`
      : `<strong>Unknown Face</strong>`;
    card.appendChild(header);

    if (meta) {
      const sub = document.createElement('div');
      sub.className = 'bc-card-sub';
      sub.textContent = `${group.displayName} • ${meta.birthYear} • ${meta.nationality} • ${(face.score * 100).toFixed(0)}%`;
      card.appendChild(sub);
    } else {
      const sub = document.createElement('div');
      sub.className = 'bc-card-sub';
      sub.textContent = `Low confidence (${(face.score * 100).toFixed(0)}%) • ${face.facePx}px`;
      card.appendChild(sub);
    }

    if (face.topCandidates.length > 0) {
      const cands = document.createElement('div');
      cands.className = 'bc-card-cands';
      cands.textContent = face.topCandidates
        .slice(0, 2)
        .map((c) => `${c.member} ${(c.score * 100).toFixed(0)}%`)
        .join('  /  ');
      card.appendChild(cands);
    }

    if (meta) {
      const biasBtn = document.createElement('button');
      biasBtn.className = `bc-bias-btn ${isBias ? 'active' : ''}`;
      biasBtn.textContent = isBias ? '★ My Bias' : '☆ Set as Bias';
      biasBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        const nowBias = await saveBiasToggle(group.id, meta.stageName);
        biasBtn.className = `bc-bias-btn ${nowBias ? 'active' : ''}`;
        biasBtn.textContent = nowBias ? '★ My Bias' : '☆ Set as Bias';
        // Re-render star on pill
        const existingStar = pill.querySelector('.bc-bias-star');
        if (nowBias && !existingStar) {
          const s = document.createElement('span');
          s.className = 'bc-bias-star';
          s.textContent = '★';
          pill.appendChild(s);
        } else if (!nowBias && existingStar) {
          existingStar.remove();
        }
      });
      card.appendChild(biasBtn);
    }

    pill.appendChild(card);
    frameEl.appendChild(pill);
    root.appendChild(frameEl);
  }

  player.appendChild(root);
}

function bindVideoAutoClear(video: HTMLVideoElement) {
  if (boundVideo === video) return;
  boundVideo = video;
  const clearAll = () => {
    clearOverlay();
    document.getElementById(TOAST_ID)?.remove();
  };
  video.addEventListener('play', clearAll);
  video.addEventListener('seeked', clearAll);
}

async function triggerIdentify(overrideGroupId?: string) {
  if (isScanning) return;
  const pair = getVideoAndPlayer();
  if (!pair) return;

  const { video, player } = pair;
  bindVideoAutoClear(video);
  isScanning = true;

  try {
    // Pause playback so we inspect a crisp static frame
    if (!video.paused) {
      video.pause();
      await new Promise((r) => requestAnimationFrame(r));
    }

    const reg = await loadRegistry();
    const settings = await getSettings();
    const { title, channel } = getYouTubeTitleAndChannel();

    let group: GroupConfig | null = null;
    if (overrideGroupId) {
      group = reg.groups.find((g) => g.id === overrideGroupId) ?? null;
    }
    if (!group && settings.selectedGroupId !== 'auto') {
      group = reg.groups.find((g) => g.id === settings.selectedGroupId) ?? null;
    }
    if (!group) {
      group = detectGroupFromTitle(title, reg, channel) ?? reg.groups[0];
    }

    const switcher = {
      groups: reg.groups,
      activeGroupId: group.id,
      onSwitch: (newGroupId: string) => {
        triggerIdentify(newGroupId);
      },
    };

    showToast(player, `Scanning (${group.displayName})...`, 'loading');

    const sendWithTimeout = (msg: RuntimeMessage, timeoutMs = 20000): Promise<IdentifyResponse> =>
      new Promise((resolve, reject) => {
        const timer = window.setTimeout(
          () => reject(new Error('Inference timed out (20s) — try reloading extension')),
          timeoutMs
        );
        chrome.runtime
          .sendMessage(msg)
          .then((res) => {
            clearTimeout(timer);
            resolve(res as IdentifyResponse);
          })
          .catch((err) => {
            clearTimeout(timer);
            reject(err);
          });
      });

    let response: IdentifyResponse;
    try {
      const frame = captureVideoFrameDataUrl(video);
      response = await sendWithTimeout({
        type: 'IDENTIFY_FRAME',
        imageDataUrl: frame.dataUrl,
        videoWidth: frame.width,
        videoHeight: frame.height,
        groupId: group.id,
        captureMethod: 'video-canvas',
      });
    } catch (captureErr) {
      if (captureErr instanceof Error && captureErr.message.includes('timed out')) {
        throw captureErr;
      }
      // Fallback to chrome.tabs.captureVisibleTab if <video> is DRM-tainted or blank
      const box = computeRenderedVideoBox(video, player);
      const dpr = window.devicePixelRatio || 1;
      const cropRect: CropRect = {
        x: Math.max(0, box.viewportLeft * dpr),
        y: Math.max(0, box.viewportTop * dpr),
        width: box.width * dpr,
        height: box.height * dpr,
      };
      response = await sendWithTimeout({
        type: 'CAPTURE_TAB_AND_IDENTIFY',
        groupId: group.id,
        cropRect,
        videoWidth: Math.round(cropRect.width),
        videoHeight: Math.round(cropRect.height),
      });
    }

    if (!response?.ok) {
      showToast(player, `BiasCheck error: ${response?.error ?? 'Unknown error'}`, 'error', switcher);
      return;
    }

    if (response.faces.length === 0) {
      clearOverlay();
      showToast(player, `No clear faces detected in this frame`, 'info', switcher);
      return;
    }

    await renderFacesOverlay(response.faces, group, video, player);

    const t = response.telemetry;
    const identifiedCount = response.faces.filter((f) => f.member !== null).length;
    const modeTag = t ? (t.modelTier === 'hd' ? 'HD' : 'Lite') : '';
    const memberWord = identifiedCount === 1 ? 'member' : 'members';
    const prefix = reg.groups.length > 1 ? '' : `${group.displayName} • `;
    const summaryText =
      identifiedCount === 0
        ? `${prefix}No ${group.displayName} members matched (${response.faces.length} other)`
        : `${prefix}${identifiedCount} ${memberWord} found${modeTag ? ` • ${modeTag}` : ''}`;
    showToast(player, summaryText, 'info', switcher);
  } catch (err) {
    showToast(
      player,
      `BiasCheck failed: ${err instanceof Error ? err.message : String(err)}`,
      'error'
    );
  } finally {
    isScanning = false;
  }
}

function injectPlayerButton() {
  if (document.getElementById(BUTTON_ID)) return;
  const controls = document.querySelector<HTMLElement>('.ytp-right-controls');
  if (!controls) return;

  const btn = document.createElement('button');
  btn.id = BUTTON_ID;
  btn.className = 'ytp-button bc-player-btn';
  btn.title = 'BiasCheck: Pause & Identify Members (Alt+I)';
  btn.setAttribute('aria-label', 'BiasCheck: Identify K-Pop Members');
  btn.innerHTML = `
    <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M4 8V6a2 2 0 0 1 2-2h2" />
      <path d="M4 16v2a2 2 0 0 0 2 2h2" />
      <path d="M16 4h2a2 2 0 0 1 2 2v2" />
      <path d="M16 20h2a2 2 0 0 0 2-2v-2" />
      <circle cx="12" cy="10" r="2.6" />
      <path d="M8.5 16.5c.8-1.6 2-2.3 3.5-2.3s2.7.7 3.5 2.3" />
    </svg>
  `;
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    triggerIdentify();
  });

  controls.prepend(btn);
}

// Re-position overlay cleanly on resize / fullscreen / theater toggle
function repositionOverlay() {
  if (lastRenderedFaces.length === 0 || !lastRenderedGroup) return;
  const pair = getVideoAndPlayer();
  if (!pair) return;
  renderFacesOverlay(lastRenderedFaces, lastRenderedGroup, pair.video, pair.player);
}

// Listen for messages from Popup or Background (keyboard command)
chrome.runtime.onMessage.addListener((msg: RuntimeMessage, _sender, sendResponse) => {
  if (msg.type === 'TRIGGER_IDENTIFY_FROM_POPUP') {
    triggerIdentify();
    sendResponse({ ok: true });
    return false;
  }
  if (msg.type === 'GET_ACTIVE_PAGE_INFO') {
    loadRegistry().then((reg) => {
      const { title, channel } = getYouTubeTitleAndChannel();
      const detected = detectGroupFromTitle(title, reg, channel);
      sendResponse({
        isYouTubeWatch: Boolean(getVideoAndPlayer()),
        title,
        detectedGroupId: detected?.id ?? null,
        detectedGroupName: detected?.displayName ?? null,
      });
    });
    return true;
  }
  return false;
});

// Keyboard shortcuts inside YouTube page (Escape to clear, Alt+I fallback)
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    clearOverlay();
    document.getElementById(TOAST_ID)?.remove();
  } else if (e.altKey && (e.key === 'i' || e.key === 'I')) {
    e.preventDefault();
    triggerIdentify();
  }
});

window.addEventListener('resize', repositionOverlay);
document.addEventListener('fullscreenchange', repositionOverlay);
window.addEventListener('yt-navigate-finish', () => {
  clearOverlay();
  document.getElementById(TOAST_ID)?.remove();
  window.setTimeout(injectPlayerButton, 400);
});

// Watch for YouTube player DOM mounting
const observer = new MutationObserver(() => {
  if (!document.getElementById(BUTTON_ID)) {
    injectPlayerButton();
  }
});
observer.observe(document.documentElement, { childList: true, subtree: true });
injectPlayerButton();
