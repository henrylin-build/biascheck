import { detectGroupsFromTitle } from '../shared/groups';
import {
  computeInitialPillLeft,
  computePillPlacements,
  type PillAlign,
  type PillLayoutInput,
} from '../shared/pillLayout';
import {
  ALL_GROUPS_ID,
  DEFAULT_SETTINGS,
  MULTI_GROUPS_ID,
  type ActivePageInfoResponse,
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
const SHORTS_BUTTON_WRAP_ID = 'biascheck-shorts-btn-wrap';
const SHORTS_BUTTON_ID = 'biascheck-shorts-btn';
const TOAST_ID = 'biascheck-toast';
const SAFE_HEX_COLOR_RE = /^#[0-9a-fA-F]{3,8}$/;
const MULTI_GROUP_PALETTE = [
  '#f472b6', // Pink
  '#38bdf8', // Sky
  '#34d399', // Emerald
  '#fbbf24', // Amber
  '#a78bfa', // Violet
  '#fb7185', // Coral
  '#2dd4bf', // Teal
  '#f97316', // Orange
];

let registry: GroupsRegistry | null = null;
let lastRenderedFaces: IdentifiedFace[] = [];
let lastRenderedGroups: GroupConfig[] = [];
let lastRenderedIsShorts = false;
let activeScanId = 0;
let inFlightScanId: number | null = null;
let renderSeq = 0;
let repositionRafId: number | null = null;
let toastDismissTimer: number | null = null;
let injectThrottleTimer: number | null = null;
let mutationCheckTimer: number | null = null;
let lastKnownUrl = location.href;
let lastActiveShortsReel: HTMLElement | null = null;

let boundVideo: HTMLVideoElement | null = null;
let boundVideoClearHandler: (() => void) | null = null;
let overlayResizeObserver: ResizeObserver | null = null;
let observedHostEl: HTMLElement | null = null;
let observedVideoEl: HTMLVideoElement | null = null;
let observedSizeKey = '';

let settingsWriteQueue: Promise<void> = Promise.resolve();

function enqueueSettingsWrite<T>(fn: () => Promise<T>): Promise<T> {
  const next = settingsWriteQueue.then(fn, fn);
  settingsWriteQueue = next.then(
    () => undefined,
    () => undefined
  );
  return next;
}

async function loadRegistry(): Promise<GroupsRegistry> {
  if (registry) return registry;
  const resp = await fetch(chrome.runtime.getURL('galleries/groups.json'));
  if (!resp.ok) {
    throw new Error(`Failed to load groups registry (HTTP ${resp.status})`);
  }
  registry = (await resp.json()) as GroupsRegistry;
  return registry;
}

async function getSettings(): Promise<ExtensionSettings> {
  const res = await chrome.storage.local.get('biascheckSettings');
  return { ...DEFAULT_SETTINGS, ...(res.biascheckSettings ?? {}) };
}

function saveBiasToggle(
  groupId: string,
  stageName: string
): Promise<{ added: boolean; biases: string[] }> {
  return enqueueSettingsWrite(async () => {
    const settings = await getSettings();
    const current = new Set(settings.biases[groupId] ?? []);
    let added = false;
    if (current.has(stageName)) {
      current.delete(stageName);
    } else {
      current.add(stageName);
      added = true;
    }
    const biases = Array.from(current);
    settings.biases = { ...settings.biases, [groupId]: biases };
    await chrome.storage.local.set({ biascheckSettings: settings });
    return { added, biases };
  });
}

function stopPlayerEventPropagation(el: HTMLElement) {
  const stop = (e: Event) => e.stopPropagation();
  el.addEventListener('click', stop);
  el.addEventListener('mousedown', stop);
  el.addEventListener('mouseup', stop);
  el.addEventListener('pointerdown', stop);
  el.addEventListener('pointerup', stop);
  el.addEventListener('touchstart', stop, { passive: true });
  el.addEventListener('dblclick', stop);
  el.addEventListener('keydown', (e: KeyboardEvent) => {
    if (e.key !== 'Escape') {
      e.stopPropagation();
    }
  });
}

function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (target.isContentEditable) return true;
  return Boolean(target.closest('[contenteditable="true"]'));
}

function getVisibleViewportArea(el: HTMLElement): number {
  const rect = el.getBoundingClientRect();
  if (rect.width < 120 || rect.height < 80) return 0;
  const style = window.getComputedStyle(el);
  if (
    style.display === 'none' ||
    style.visibility === 'hidden' ||
    Number.parseFloat(style.opacity) === 0
  ) {
    return 0;
  }
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const overlapW = Math.max(0, Math.min(rect.right, vw) - Math.max(rect.left, 0));
  const overlapH = Math.max(0, Math.min(rect.bottom, vh) - Math.max(rect.top, 0));
  return overlapW * overlapH;
}

function isVideoVisible(video: HTMLVideoElement): boolean {
  if (video.videoWidth === 0 || video.videoHeight === 0 || video.readyState < 2) {
    return false;
  }
  const rect = video.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return false;
  const style = window.getComputedStyle(video);
  return (
    style.display !== 'none' &&
    style.visibility !== 'hidden' &&
    Number.parseFloat(style.opacity) > 0
  );
}

function isInlinePreviewPlayer(el: HTMLElement): boolean {
  return el.id === 'inline-preview-player' || Boolean(el.closest('#inline-preview-player'));
}

function isShortsPage(): boolean {
  return location.pathname.startsWith('/shorts/');
}

function getActiveShortsRenderer(): HTMLElement | null {
  const active = document.querySelector<HTMLElement>('ytd-reel-video-renderer[is-active]');
  if (active && getVisibleViewportArea(active) > 0) {
    return active;
  }
  let best: { el: HTMLElement; area: number } | null = null;
  for (const reel of document.querySelectorAll<HTMLElement>('ytd-reel-video-renderer')) {
    const area = getVisibleViewportArea(reel);
    if (area > 0 && (!best || area > best.area)) {
      best = { el: reel, area };
    }
  }
  return best?.el ?? active ?? null;
}

function getShortsOverlayHost(player: HTMLElement, activeReel: HTMLElement | null): HTMLElement {
  const reel = activeReel ?? player.closest<HTMLElement>('ytd-reel-video-renderer');
  if (reel && window.getComputedStyle(reel).position !== 'static') {
    return reel;
  }
  const overlayEl = reel?.querySelector<HTMLElement>('#overlay');
  if (overlayEl && window.getComputedStyle(overlayEl).position !== 'static') {
    return overlayEl;
  }
  return player;
}

interface PlayerContext {
  video: HTMLVideoElement;
  player: HTMLElement;
  overlayHost: HTMLElement;
  isShorts: boolean;
}

function getVideoAndPlayer(): PlayerContext | null {
  const isShorts = isShortsPage();
  const isWatch = location.pathname.startsWith('/watch');
  const activeReel = isShorts ? getActiveShortsRenderer() : null;
  const candidates: HTMLElement[] = [];

  const addCandidate = (el: HTMLElement | null | undefined) => {
    if (el && !candidates.includes(el)) candidates.push(el);
  };

  if (isShorts) {
    addCandidate(
      activeReel?.querySelector<HTMLElement>(
        '#shorts-player.html5-video-player, .html5-video-player'
      )
    );
    addCandidate(
      document.querySelector<HTMLElement>('#shorts-player.html5-video-player, #shorts-player')
    );
  } else {
    addCandidate(document.querySelector<HTMLElement>('#movie_player.html5-video-player'));
    addCandidate(
      document.querySelector<HTMLElement>('ytd-reel-video-renderer[is-active] .html5-video-player')
    );
  }

  for (const el of document.querySelectorAll<HTMLElement>('.html5-video-player')) {
    addCandidate(el);
  }

  let best: { video: HTMLVideoElement; player: HTMLElement; score: number } | null = null;
  for (const player of candidates) {
    if ((isWatch || isShorts) && isInlinePreviewPlayer(player)) continue;
    if (isShorts) {
      const reel = player.closest<HTMLElement>('ytd-reel-video-renderer');
      if (!reel && player.id !== 'shorts-player') {
        continue;
      }
      if (reel && activeReel && reel !== activeReel && !reel.hasAttribute('is-active')) {
        continue;
      }
      if (reel && !activeReel && !reel.hasAttribute('is-active')) {
        continue;
      }
    }

    const visibleArea = getVisibleViewportArea(player);
    if (visibleArea <= 0) continue;

    const video =
      player.querySelector<HTMLVideoElement>('video.html5-main-video') ??
      player.querySelector<HTMLVideoElement>('video');
    if (!video || !isVideoVisible(video)) continue;

    // Slight priority bonus for primary player vs fallback/preview players
    const priorityMultiplier = isInlinePreviewPlayer(player) ? 0.25 : 1;
    const score = visibleArea * priorityMultiplier;
    if (!best || score > best.score) {
      best = { video, player, score };
    }
  }
  if (!best) return null;

  const overlayHost = isShorts ? getShortsOverlayHost(best.player, activeReel) : best.player;
  return {
    video: best.video,
    player: best.player,
    overlayHost,
    isShorts,
  };
}

function getYouTubeTitleAndChannel(): { title: string; channel: string; extraContext: string } {
  const fallbackTitle = document.title.replace(/\s*-\s*YouTube$/, '').trim();

  if (isShortsPage()) {
    const activeReel = getActiveShortsRenderer();
    const titleEl = activeReel?.querySelector<HTMLElement>(
      'h2.ytShortsVideoTitleViewModelShortsVideoTitle, .ytShortsVideoTitleViewModelShortsVideoTitle, yt-shorts-video-title-view-model h2, h2.title yt-formatted-string, ytd-reel-player-header-renderer h2, #overlay h2'
    );
    const channelEl = activeReel?.querySelector<HTMLElement>(
      'yt-reel-channel-bar-view-model a, .ytReelChannelBarViewModelChannelName a, yt-reel-channel-bar-view-model span.yt-core-attributed-string, ytd-channel-name a, #channel-name a'
    );

    const extraParts = new Set<string>();
    if (activeReel) {
      // Capture Shorts channel @handle from href if different from displayed text
      const handleLink = activeReel.querySelector<HTMLAnchorElement>(
        'yt-reel-channel-bar-view-model a[href^="/@"], a[href^="/@"]'
      );
      const handleHref = handleLink?.getAttribute('href')?.split(/[/?#]/)[1];
      if (handleHref) extraParts.add(handleHref);

      // Capture hashtags rendered inside the Shorts title/description area
      for (const tagEl of activeReel.querySelectorAll<HTMLElement>('a[href*="/hashtag/"]')) {
        const tagText = tagEl.textContent?.trim();
        if (tagText) extraParts.add(tagText);
      }

      // Capture Shorts sound / original audio attribution (e.g. "Magnetic - ILLIT")
      const soundSelectors = [
        'reel-sound-metadata-view-model',
        '.ytReelSoundMetadataViewModelMarqueeContainer',
        'ytd-reel-player-overlay-renderer #pivot-button',
        'a[href*="/source/"]',
      ];
      for (const sel of soundSelectors) {
        const soundEl = activeReel.querySelector<HTMLElement>(sel);
        const soundText =
          soundEl?.getAttribute('aria-label')?.trim() || soundEl?.textContent?.trim();
        if (soundText) extraParts.add(soundText);
      }
    }

    return {
      title: titleEl?.textContent?.trim() || fallbackTitle,
      channel: channelEl?.textContent?.trim() || '',
      extraContext: Array.from(extraParts).join(' '),
    };
  }

  const titleEl =
    document.querySelector<HTMLElement>('ytd-watch-metadata h1 yt-formatted-string') ??
    document.querySelector<HTMLElement>('h1.ytd-watch-metadata yt-formatted-string') ??
    document.querySelector<HTMLElement>('h1.title yt-formatted-string');
  const title = titleEl?.textContent?.trim() || fallbackTitle;

  const channelEl =
    document.querySelector<HTMLElement>('ytd-watch-metadata #owner #channel-name a') ??
    document.querySelector<HTMLElement>('#owner #channel-name a') ??
    document.querySelector<HTMLElement>('#upload-info #channel-name a');
  const channel = channelEl?.textContent?.trim() || '';
  return { title, channel, extraContext: '' };
}

interface RenderedVideoBox {
  left: number;
  top: number;
  width: number;
  height: number;
  viewportLeft: number;
  viewportTop: number;
}

function computeRenderedVideoBox(
  video: HTMLVideoElement,
  host: HTMLElement
): RenderedVideoBox | null {
  const vRect = video.getBoundingClientRect();
  if (vRect.width <= 0 || vRect.height <= 0 || video.videoWidth <= 0 || video.videoHeight <= 0) {
    return null;
  }
  const hRect = host.getBoundingClientRect();

  const videoAspect = video.videoWidth / video.videoHeight;
  const boxAspect = vRect.width / vRect.height;
  const objectFit = window.getComputedStyle(video).objectFit;

  let renderW = vRect.width;
  let renderH = vRect.height;
  let offsetX = 0;
  let offsetY = 0;

  if (Math.abs(boxAspect - videoAspect) > 0.01 && objectFit !== 'fill') {
    if (objectFit === 'cover') {
      if (boxAspect > videoAspect) {
        renderW = vRect.width;
        renderH = renderW / videoAspect;
        offsetY = (vRect.height - renderH) / 2;
      } else {
        renderH = vRect.height;
        renderW = renderH * videoAspect;
        offsetX = (vRect.width - renderW) / 2;
      }
    } else {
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
  }

  return {
    left: vRect.left - hRect.left + offsetX,
    top: vRect.top - hRect.top + offsetY,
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
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D unavailable');
  ctx.drawImage(video, 0, 0, w, h);

  // Throws SecurityError if tainted (DRM content) -> caught by caller for visibleTab fallback
  const dataUrl = canvas.toDataURL('image/jpeg', 0.92);

  // Lightweight 32x18 downscaled probe to detect truly all-zero DRM/hardware-blank frames
  const probe = document.createElement('canvas');
  probe.width = 32;
  probe.height = 18;
  const pCtx = probe.getContext('2d', { willReadFrequently: true });
  if (pCtx) {
    pCtx.drawImage(canvas, 0, 0, 32, 18);
    const sample = pCtx.getImageData(0, 0, 32, 18).data;
    let allZero = true;
    for (let i = 0; i < sample.length; i += 4) {
      if (sample[i] !== 0 || sample[i + 1] !== 0 || sample[i + 2] !== 0) {
        allZero = false;
        break;
      }
    }
    if (allZero) {
      const err = new Error('Captured video frame is blank');
      err.name = 'BlankFrameError';
      throw err;
    }
  }

  return { dataUrl, width: w, height: h };
}

function computeObservedSizeKey(video: HTMLVideoElement, host: HTMLElement): string {
  const hr = host.getBoundingClientRect();
  const vr = video.getBoundingClientRect();
  return `${Math.round(hr.width)}x${Math.round(hr.height)}|${Math.round(vr.width)}x${Math.round(vr.height)}|${Math.round(vr.left - hr.left)},${Math.round(vr.top - hr.top)}`;
}

function stopOverlayResizeObserver() {
  if (overlayResizeObserver) {
    overlayResizeObserver.disconnect();
    overlayResizeObserver = null;
  }
  observedHostEl = null;
  observedVideoEl = null;
  observedSizeKey = '';
}

function startOverlayResizeObserver(video: HTMLVideoElement, host: HTMLElement) {
  if (typeof ResizeObserver === 'undefined') return;
  const currentKey = computeObservedSizeKey(video, host);
  if (
    overlayResizeObserver &&
    observedHostEl === host &&
    observedVideoEl === video
  ) {
    observedSizeKey = currentKey;
    return;
  }
  stopOverlayResizeObserver();
  observedHostEl = host;
  observedVideoEl = video;
  observedSizeKey = currentKey;
  overlayResizeObserver = new ResizeObserver(() => {
    const nextKey = computeObservedSizeKey(video, host);
    if (nextKey === observedSizeKey) return;
    observedSizeKey = nextKey;
    repositionOverlay();
  });
  overlayResizeObserver.observe(host);
  if (video !== host) {
    overlayResizeObserver.observe(video);
  }
}

interface VisibleVideoBounds {
  left: number;
  top: number;
  right: number;
  bottom: number;
  width: number;
  height: number;
}

function computeVisibleVideoBounds(
  video: HTMLVideoElement,
  host: HTMLElement
): VisibleVideoBounds {
  const hRect = host.getBoundingClientRect();
  const vRect = video.getBoundingClientRect();
  const left = Math.max(0, vRect.left - hRect.left);
  const top = Math.max(0, vRect.top - hRect.top);
  const right = Math.min(hRect.width, vRect.right - hRect.left);
  const bottom = Math.min(hRect.height, vRect.bottom - hRect.top);
  const width = Math.max(0, right - left);
  const height = Math.max(0, bottom - top);
  if (width < 40 || height < 40) {
    return {
      left: 0,
      top: 0,
      right: hRect.width,
      bottom: hRect.height,
      width: hRect.width,
      height: hRect.height,
    };
  }
  return { left, top, right, bottom, width, height };
}

function positionShortsToast(
  toast: HTMLElement,
  video: HTMLVideoElement,
  host: HTMLElement
) {
  const bounds = computeVisibleVideoBounds(video, host);
  toast.style.left = `${bounds.left + 12}px`;
  toast.style.top = `${bounds.top + 56}px`;
  toast.style.maxWidth = `${Math.max(180, bounds.width - 24)}px`;
}

function positionShortsFab(
  fab: HTMLElement,
  video: HTMLVideoElement,
  host: HTMLElement
) {
  const bounds = computeVisibleVideoBounds(video, host);
  fab.style.left = `${Math.max(12, bounds.right - 56)}px`;
  fab.style.top = `${bounds.top + 56}px`;
}

function repositionShortsChrome(pair?: PlayerContext | null) {
  if (!isShortsPage() && !lastRenderedIsShorts) return;
  const activeToast = document.getElementById(TOAST_ID);
  const activeFab = document.querySelector<HTMLElement>(`#${SHORTS_BUTTON_WRAP_ID}.bc-shorts-fab`);
  const hasShortsToast = Boolean(activeToast && activeToast.classList.contains('bc-toast-shorts'));
  if (!hasShortsToast && !activeFab) return;

  const ctx = pair ?? getVideoAndPlayer();
  if (!ctx) return;

  if (hasShortsToast && activeToast) {
    positionShortsToast(activeToast, ctx.video, ctx.overlayHost);
  }
  if (activeFab) {
    positionShortsFab(activeFab, ctx.video, ctx.overlayHost);
  }
}

function clearToast() {
  if (toastDismissTimer !== null) {
    window.clearTimeout(toastDismissTimer);
    toastDismissTimer = null;
  }
  document.querySelectorAll(`#${TOAST_ID}`).forEach((el) => el.remove());
  if (lastRenderedFaces.length === 0) {
    stopOverlayResizeObserver();
  }
}

function clearOverlayDom() {
  renderSeq++;
  if (repositionRafId !== null) {
    cancelAnimationFrame(repositionRafId);
    repositionRafId = null;
  }
  stopOverlayResizeObserver();
  lastRenderedFaces = [];
  lastRenderedGroups = [];
  lastRenderedIsShorts = false;
  document.querySelectorAll(`#${OVERLAY_ID}`).forEach((el) => el.remove());
}

function clearOverlay() {
  activeScanId++;
  inFlightScanId = null;
  clearOverlayDom();
}

function showToast(
  host: HTMLElement,
  text: string,
  variant: 'info' | 'error' | 'loading' = 'info',
  groupSwitcher?: {
    groups: GroupConfig[];
    activeGroupId: string;
    multiLabel?: string;
    onSwitch: (groupId: string) => void;
  },
  shortsLayout?: {
    isShorts: boolean;
    video: HTMLVideoElement;
  }
) {
  clearToast();
  const isShorts = Boolean(shortsLayout?.isShorts);
  const toast = document.createElement('div');
  toast.id = TOAST_ID;
  toast.className = isShorts
    ? `bc-toast bc-toast-${variant} bc-toast-shorts`
    : `bc-toast bc-toast-${variant}`;
  toast.setAttribute('role', variant === 'error' ? 'alert' : 'status');
  toast.setAttribute('aria-live', variant === 'error' ? 'assertive' : 'polite');
  stopPlayerEventPropagation(toast);

  if (groupSwitcher && groupSwitcher.groups.length > 1) {
    const select = document.createElement('select');
    select.className = 'bc-toast-select';
    select.title = 'Switch target group & re-identify';
    select.setAttribute('aria-label', 'Switch target K-Pop group and re-identify');

    if (groupSwitcher.multiLabel && groupSwitcher.activeGroupId === MULTI_GROUPS_ID) {
      const multiOpt = document.createElement('option');
      multiOpt.value = MULTI_GROUPS_ID;
      multiOpt.textContent = groupSwitcher.multiLabel;
      multiOpt.selected = true;
      select.appendChild(multiOpt);
    }

    const allOpt = document.createElement('option');
    allOpt.value = ALL_GROUPS_ID;
    allOpt.textContent = `All ${groupSwitcher.groups.length} Groups (Cha)`;
    if (groupSwitcher.activeGroupId === ALL_GROUPS_ID) allOpt.selected = true;
    select.appendChild(allOpt);

    const sortedGroups = [...groupSwitcher.groups].sort((a, b) =>
      a.displayName.localeCompare(b.displayName)
    );
    for (const g of sortedGroups) {
      const opt = document.createElement('option');
      opt.value = g.id;
      opt.textContent = g.displayName;
      if (g.id === groupSwitcher.activeGroupId) opt.selected = true;
      select.appendChild(opt);
    }
    select.addEventListener('change', (e) => {
      e.stopPropagation();
      if (select.value === MULTI_GROUPS_ID) return;
      groupSwitcher.onSwitch(select.value);
    });
    toast.appendChild(select);
  }

  const span = document.createElement('span');
  span.className = 'bc-toast-text';
  span.textContent = text;
  toast.appendChild(span);

  if (variant !== 'loading') {
    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'bc-toast-close';
    closeBtn.textContent = '×';
    closeBtn.title = 'Clear overlay (Esc)';
    closeBtn.setAttribute('aria-label', 'Clear BiasCheck overlay');
    closeBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      clearOverlay();
      clearToast();
    });
    toast.appendChild(closeBtn);
  }

  if (isShorts && shortsLayout) {
    positionShortsToast(toast, shortsLayout.video, host);
    startOverlayResizeObserver(shortsLayout.video, host);
  }

  host.appendChild(toast);
  if (variant === 'error') {
    toastDismissTimer = window.setTimeout(() => {
      toastDismissTimer = null;
      toast.remove();
      if (lastRenderedFaces.length === 0) {
        stopOverlayResizeObserver();
      }
    }, 4500);
  }
}

function formatPillAriaLabel(baseLabel: string, isBias: boolean): string {
  return `${baseLabel}${isBias ? ', my bias' : ''} — inspect member details`;
}

function syncBiasUIForGroup(groupId: string, biasNames: Set<string>) {
  document.querySelectorAll<HTMLElement>(`#${OVERLAY_ID} .bc-face-box`).forEach((frameEl) => {
    if (frameEl.dataset.groupId && frameEl.dataset.groupId !== groupId) return;
    const memberName = frameEl.dataset.member;
    if (!memberName) return;
    const isBias = biasNames.has(memberName);
    const pill = frameEl.querySelector<HTMLElement>('.bc-pill');
    const biasBtn = frameEl.querySelector<HTMLButtonElement>('.bc-bias-btn');

    if (biasBtn) {
      biasBtn.className = `bc-bias-btn ${isBias ? 'active' : ''}`;
      biasBtn.textContent = isBias ? '★ My Bias' : '☆ Set as Bias';
      biasBtn.setAttribute('aria-pressed', String(isBias));
    }
    if (pill) {
      const baseAriaLabel = pill.dataset.baseAriaLabel;
      if (baseAriaLabel) {
        pill.setAttribute('aria-label', formatPillAriaLabel(baseAriaLabel, isBias));
      }
      const existingStar = pill.querySelector('.bc-bias-star');
      if (isBias && !existingStar) {
        const s = document.createElement('span');
        s.className = 'bc-bias-star';
        s.textContent = '★';
        s.setAttribute('aria-hidden', 'true');
        const card = pill.querySelector('.bc-card');
        if (card) {
          pill.insertBefore(s, card);
        } else {
          pill.appendChild(s);
        }
      } else if (!isBias && existingStar) {
        existingStar.remove();
      }
    }
  });
}

async function renderFacesOverlay(
  faces: IdentifiedFace[],
  primaryGroups: GroupConfig[],
  video: HTMLVideoElement,
  host: HTMLElement,
  isShorts = false,
  animate = true
) {
  const myRenderSeq = ++renderSeq;
  lastRenderedFaces = faces;
  lastRenderedGroups = primaryGroups;
  lastRenderedIsShorts = isShorts;

  const [settings, reg] = await Promise.all([getSettings(), loadRegistry()]);
  if (myRenderSeq !== renderSeq || !video.isConnected || !host.isConnected) {
    return;
  }

  document.querySelectorAll(`#${OVERLAY_ID}`).forEach((el) => el.remove());

  const visibleFaces = faces.filter((face) => face.member !== null || settings.showUnknown);
  if (visibleFaces.length === 0) {
    stopOverlayResizeObserver();
    return;
  }

  const box = computeRenderedVideoBox(video, host);
  if (!box) {
    stopOverlayResizeObserver();
    return;
  }

  const hRect = host.getBoundingClientRect();
  const bounds: VisibleVideoBounds = isShorts
    ? computeVisibleVideoBounds(video, host)
    : {
        left: 0,
        top: 0,
        right: hRect.width,
        bottom: hRect.height,
        width: hRect.width,
        height: hRect.height,
      };

  const groupById = new Map<string, GroupConfig>(reg.groups.map((g) => [g.id, g]));
  const memberMaps = new Map<string, Map<string, MemberMeta>>();
  const getMemberMeta = (g?: GroupConfig, stageName?: string | null): MemberMeta | undefined => {
    if (!g || !stageName) return undefined;
    let map = memberMaps.get(g.id);
    if (!map) {
      map = new Map(g.members.map((m) => [m.stageName, m]));
      memberMaps.set(g.id, map);
    }
    return map.get(stageName);
  };

  const biasSetsByGroup = new Map<string, Set<string>>();
  const getBiasSet = (groupId: string): Set<string> => {
    let set = biasSetsByGroup.get(groupId);
    if (!set) {
      set = new Set(settings.biases[groupId] ?? []);
      biasSetsByGroup.set(groupId, set);
    }
    return set;
  };

  const matchedGroupIds = new Set<string>();
  const orderedMatchedGroupIds: string[] = [];
  for (const face of visibleFaces) {
    const resolvedId = face.groupId ?? primaryGroups[0]?.id;
    if (face.member && resolvedId && !matchedGroupIds.has(resolvedId)) {
      matchedGroupIds.add(resolvedId);
      orderedMatchedGroupIds.push(resolvedId);
    }
  }
  const isMultiGroupFrame = matchedGroupIds.size > 1;
  const showGroupBadge =
    isMultiGroupFrame ||
    primaryGroups.length !== 1 ||
    Array.from(matchedGroupIds).some((id) => id !== primaryGroups[0]?.id);

  // In multi-group frames, assign one distinct color per group so members of the
  // same group share a consistent color instead of colliding per-member colors.
  const groupColorMap = new Map<string, string>();
  if (isMultiGroupFrame) {
    const primaryOrder = new Map(primaryGroups.map((g, idx) => [g.id, idx]));
    const sortedGroupIds = [...orderedMatchedGroupIds].sort((a, b) => {
      const pa = primaryOrder.get(a) ?? Number.MAX_SAFE_INTEGER;
      const pb = primaryOrder.get(b) ?? Number.MAX_SAFE_INTEGER;
      if (pa !== pb) return pa - pb;
      return a.localeCompare(b);
    });
    sortedGroupIds.forEach((gid, idx) => {
      groupColorMap.set(gid, MULTI_GROUP_PALETTE[idx % MULTI_GROUP_PALETTE.length]);
    });
  }

  const root = document.createElement('div');
  root.id = OVERLAY_ID;
  const classes = ['bc-overlay-root'];
  if (isShorts) classes.push('bc-shorts');
  if (!animate) classes.push('bc-no-animate');
  root.className = classes.join(' ');

  const renderedPills: {
    frameEl: HTMLElement;
    pill: HTMLElement;
    card: HTMLElement;
    x1: number;
    y1: number;
    w: number;
    h: number;
    align: PillAlign;
    initialFlipped: boolean;
  }[] = [];

  for (const face of visibleFaces) {
    const x1 = box.left + face.nx1 * box.width;
    const y1 = box.top + face.ny1 * box.height;
    const w = (face.nx2 - face.nx1) * box.width;
    const h = (face.ny2 - face.ny1) * box.height;

    const faceGroup =
      (face.groupId ? groupById.get(face.groupId) : undefined) ?? primaryGroups[0];
    const meta = getMemberMeta(faceGroup, face.member);
    const groupColor = faceGroup ? groupColorMap.get(faceGroup.id) : undefined;
    const color =
      meta && isMultiGroupFrame && groupColor
        ? groupColor
        : meta?.color && SAFE_HEX_COLOR_RE.test(meta.color)
          ? meta.color
          : '#94a3b8';
    const isBias =
      face.member && faceGroup ? getBiasSet(faceGroup.id).has(face.member) : false;

    const frameEl = document.createElement('div');
    frameEl.className = `bc-face-box bc-conf-${face.confidence}`;
    if (meta && faceGroup) {
      frameEl.dataset.member = meta.stageName;
      frameEl.dataset.groupId = faceGroup.id;
    }
    frameEl.style.left = `${x1}px`;
    frameEl.style.top = `${y1}px`;
    frameEl.style.width = `${w}px`;
    frameEl.style.height = `${h}px`;
    frameEl.style.setProperty('--bc-color', color);
    frameEl.style.setProperty('--bc-x1', `${x1 - bounds.left}px`);
    frameEl.style.setProperty('--bc-x2', `${x1 + w - bounds.left}px`);
    frameEl.style.setProperty('--bc-player-w', `${bounds.width}px`);

    let initialFlipped = false;
    if (isShorts) {
      const spaceAbove = y1 - (bounds.top + 52);
      const spaceBelow = bounds.bottom - 130 - (y1 + h);
      if (spaceAbove < 95 && spaceBelow > spaceAbove) {
        initialFlipped = true;
        frameEl.classList.add('bc-flip-below');
      }
    } else {
      const spaceBelow = bounds.height - (y1 + h);
      if (y1 < 140 && spaceBelow > y1) {
        initialFlipped = true;
        frameEl.classList.add('bc-flip-below');
      }
    }

    const relCenterX = x1 + w / 2 - bounds.left;
    const edgePad = isShorts ? Math.min(95, bounds.width * 0.28) : 115;
    let align: PillAlign = 'center';
    if (relCenterX < edgePad) {
      align = 'left';
      frameEl.classList.add('bc-align-left');
    } else if (relCenterX > bounds.width - edgePad) {
      align = 'right';
      frameEl.classList.add('bc-align-right');
    }

    // Floating member name pill
    const pill = document.createElement('div');
    pill.className = 'bc-pill';
    pill.tabIndex = 0;
    pill.setAttribute('role', 'button');
    pill.setAttribute('aria-expanded', 'false');
    stopPlayerEventPropagation(pill);
    const togglePillPin = () => {
      const willPin = !pill.classList.contains('bc-card-pinned');
      document
        .querySelectorAll<HTMLElement>(`#${OVERLAY_ID} .bc-pill.bc-card-pinned`)
        .forEach((other) => {
          other.classList.remove('bc-card-pinned');
          other.setAttribute('aria-expanded', 'false');
        });
      if (willPin) {
        pill.classList.add('bc-card-pinned');
        pill.setAttribute('aria-expanded', 'true');
      }
    };
    pill.addEventListener('click', (e) => {
      if ((e.target as HTMLElement | null)?.closest('.bc-card')) return;
      togglePillPin();
    });
    pill.addEventListener('keydown', (e: KeyboardEvent) => {
      if (e.target !== pill) return;
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        togglePillPin();
      }
    });

    const labelText =
      face.member === null
        ? 'Unknown'
        : face.confidence === 'medium'
          ? `${face.member}?`
          : face.member;
    const baseAriaLabel = `${faceGroup && showGroupBadge ? `${faceGroup.displayName} ` : ''}${labelText}`;
    pill.dataset.baseAriaLabel = baseAriaLabel;
    pill.setAttribute('aria-label', formatPillAriaLabel(baseAriaLabel, isBias));

    const dot = document.createElement('span');
    dot.className = 'bc-dot';
    dot.setAttribute('aria-hidden', 'true');
    pill.appendChild(dot);

    if (showGroupBadge && faceGroup && meta) {
      const groupTag = document.createElement('span');
      groupTag.className = 'bc-group-tag';
      groupTag.textContent = faceGroup.displayName;
      pill.appendChild(groupTag);
    }

    const nameSpan = document.createElement('span');
    nameSpan.className = 'bc-name';
    nameSpan.textContent = labelText;
    pill.appendChild(nameSpan);

    if (isBias) {
      const star = document.createElement('span');
      star.className = 'bc-bias-star';
      star.textContent = '★';
      star.setAttribute('aria-hidden', 'true');
      pill.appendChild(star);
    }

    // Hover/focus mini-card with Korean name, score, top candidates, and Bias toggle
    const card = document.createElement('div');
    card.className = 'bc-card';
    stopPlayerEventPropagation(card);

    const header = document.createElement('div');
    header.className = 'bc-card-header';
    const strong = document.createElement('strong');
    strong.textContent = meta ? meta.stageName : 'Unknown Face';
    header.appendChild(strong);
    if (meta && meta.koreanName) {
      const kr = document.createElement('span');
      kr.className = 'bc-kr';
      kr.textContent = meta.koreanName;
      header.appendChild(kr);
    }
    card.appendChild(header);

    const sub = document.createElement('div');
    sub.className = 'bc-card-sub';
    sub.textContent =
      meta && faceGroup
        ? `${faceGroup.displayName} • ${meta.birthYear} • ${meta.nationality} • ${(face.score * 100).toFixed(0)}%`
        : `Low confidence (${(face.score * 100).toFixed(0)}%) • ${face.facePx}px`;
    card.appendChild(sub);

    if (face.topCandidates.length > 0) {
      const cands = document.createElement('div');
      cands.className = 'bc-card-cands';
      const distinctCandGroups = new Set(
        face.topCandidates.slice(0, 2).map((c) => c.groupId).filter(Boolean)
      );
      const includeCandGroup = showGroupBadge || distinctCandGroups.size > 1;
      cands.textContent = face.topCandidates
        .slice(0, 2)
        .map((c) => {
          const cg = c.groupId ? groupById.get(c.groupId)?.displayName : undefined;
          const label = includeCandGroup && cg ? `${c.member} (${cg})` : c.member;
          return `${label} ${(c.score * 100).toFixed(0)}%`;
        })
        .join('  /  ');
      card.appendChild(cands);
    }

    if (meta && faceGroup) {
      const targetGroupId = faceGroup.id;
      const biasBtn = document.createElement('button');
      biasBtn.type = 'button';
      biasBtn.className = `bc-bias-btn ${isBias ? 'active' : ''}`;
      biasBtn.textContent = isBias ? '★ My Bias' : '☆ Set as Bias';
      biasBtn.setAttribute('aria-pressed', String(isBias));
      biasBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        try {
          const { biases } = await saveBiasToggle(targetGroupId, meta.stageName);
          syncBiasUIForGroup(targetGroupId, new Set(biases));
        } catch {
          // Ignore storage error if extension context was invalidated
        }
      });
      card.appendChild(biasBtn);
    }

    pill.appendChild(card);
    frameEl.appendChild(pill);
    root.appendChild(frameEl);
    renderedPills.push({ frameEl, pill, card, x1, y1, w, h, align, initialFlipped });
  }

  host.appendChild(root);

  if (renderedPills.length > 0) {
    const layoutInputs: PillLayoutInput[] = renderedPills.map((item) => {
      const pillW = item.pill.offsetWidth || 84;
      const pillH = item.pill.offsetHeight || 24;
      const initialPillLeft = computeInitialPillLeft(item.x1, item.w, pillW, item.align, bounds);
      return {
        x1: item.x1,
        y1: item.y1,
        w: item.w,
        h: item.h,
        pillW,
        pillH,
        initialFlipped: item.initialFlipped,
        initialPillLeft,
      };
    });

    const placements = computePillPlacements(layoutInputs, bounds, isShorts);
    const CARD_GAP = 8;
    const CARD_MARGIN = 6;
    const safeCardLeft = bounds.left + CARD_MARGIN;
    const safeCardRight = bounds.right - CARD_MARGIN;
    const horizOverflow = (left: number, right: number) =>
      Math.max(0, safeCardLeft - left) + Math.max(0, right - safeCardRight);

    for (let i = 0; i < renderedPills.length; i++) {
      const { frameEl, card, align } = renderedPills[i];
      const p = placements[i];
      frameEl.classList.toggle('bc-flip-below', p.flipped);
      if (p.lift > 0) {
        frameEl.style.setProperty('--bc-pill-lift', `${p.lift}px`);
        if (p.stemX !== null) {
          frameEl.classList.add('bc-pill-shifted');
          frameEl.style.setProperty('--bc-stem-x', `${p.stemX}px`);
        }
      }
      if (p.dx !== 0) {
        frameEl.style.setProperty('--bc-pill-dx', `${p.dx}px`);
      }

      // Position .bc-card independently based on final post-stagger pill rect so it never clips
      const cardW = card.offsetWidth || (isShorts ? 210 : 220);
      const cardH = card.offsetHeight || 135;
      const spaceAbove = p.finalPillRect.top - (bounds.top + CARD_MARGIN);
      const spaceBelow = bounds.bottom - CARD_MARGIN - p.finalPillRect.bottom;
      const neededH = cardH + CARD_GAP;

      if (!p.flipped && spaceAbove < neededH && spaceBelow > spaceAbove) {
        card.classList.add('bc-card-flip-below');
      } else if (p.flipped && spaceBelow < neededH && spaceAbove > spaceBelow) {
        card.classList.add('bc-card-flip-above');
      }

      const pillCenterX = (p.finalPillRect.left + p.finalPillRect.right) / 2;
      const centerOver = horizOverflow(pillCenterX - cardW / 2, pillCenterX + cardW / 2);
      const leftOver = horizOverflow(p.finalPillRect.left, p.finalPillRect.left + cardW);
      const rightOver = horizOverflow(p.finalPillRect.right - cardW, p.finalPillRect.right);

      if (align === 'left') {
        if (leftOver > 0 && rightOver < leftOver) {
          card.classList.add('bc-card-align-right');
        }
      } else if (align === 'right') {
        if (rightOver > 0 && leftOver < rightOver) {
          card.classList.add('bc-card-align-left');
        }
      } else if (centerOver > 0) {
        if (leftOver <= rightOver && leftOver < centerOver) {
          card.classList.add('bc-card-align-left');
        } else if (rightOver < centerOver) {
          card.classList.add('bc-card-align-right');
        }
      }
    }
  }

  if (isShorts) {
    repositionShortsChrome({ video, player: host, overlayHost: host, isShorts });
  }
  startOverlayResizeObserver(video, host);
}

function unbindVideoAutoClear() {
  if (boundVideo && boundVideoClearHandler) {
    boundVideo.removeEventListener('play', boundVideoClearHandler);
    boundVideo.removeEventListener('seeked', boundVideoClearHandler);
    boundVideo.removeEventListener('emptied', boundVideoClearHandler);
    boundVideo.removeEventListener('loadedmetadata', boundVideoClearHandler);
  }
  boundVideo = null;
  boundVideoClearHandler = null;
}

function bindVideoAutoClear(video: HTMLVideoElement) {
  if (boundVideo === video) return;
  unbindVideoAutoClear();
  boundVideo = video;
  boundVideoClearHandler = () => {
    clearOverlay();
    clearToast();
  };
  video.addEventListener('play', boundVideoClearHandler);
  video.addEventListener('seeked', boundVideoClearHandler);
  video.addEventListener('emptied', boundVideoClearHandler);
  video.addEventListener('loadedmetadata', boundVideoClearHandler);
}

function remapCroppedFaces(
  faces: IdentifiedFace[],
  box: RenderedVideoBox,
  visLeft: number,
  visTop: number,
  visW: number,
  visH: number
): IdentifiedFace[] {
  const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
  const mapX = (nx: number) => clamp01((visLeft - box.viewportLeft + nx * visW) / box.width);
  const mapY = (ny: number) => clamp01((visTop - box.viewportTop + ny * visH) / box.height);
  return faces.map((face) => ({
    ...face,
    nx1: mapX(face.nx1),
    ny1: mapY(face.ny1),
    nx2: mapX(face.nx2),
    ny2: mapY(face.ny2),
  }));
}

async function triggerIdentify(overrideGroupId?: string) {
  if (!overrideGroupId && inFlightScanId !== null && inFlightScanId === activeScanId) {
    return;
  }
  const pair = getVideoAndPlayer();
  if (!pair) return;

  const { video, player, overlayHost, isShorts } = pair;
  const shortsLayout = { isShorts, video };
  bindVideoAutoClear(video);

  const myScanId = ++activeScanId;
  inFlightScanId = myScanId;

  const isStale = () =>
    myScanId !== activeScanId || !video.isConnected || !overlayHost.isConnected || !video.paused;

  try {
    // Pause playback so we inspect a crisp static frame
    if (!video.paused) {
      video.pause();
      await new Promise((r) => requestAnimationFrame(r));
    }
    if (isStale()) return;

    const reg = await loadRegistry();
    const settings = await getSettings();
    if (isStale()) return;

    const { title, channel, extraContext } = getYouTubeTitleAndChannel();

    let isAllGroupsMode = false;
    let primaryGroups: GroupConfig[] = [];

    if (overrideGroupId === ALL_GROUPS_ID) {
      isAllGroupsMode = true;
    } else if (overrideGroupId) {
      const g = reg.groups.find((item) => item.id === overrideGroupId);
      if (g) primaryGroups = [g];
    } else if (settings.selectedGroupId === ALL_GROUPS_ID) {
      isAllGroupsMode = true;
    } else if (settings.selectedGroupId !== 'auto') {
      const g = reg.groups.find((item) => item.id === settings.selectedGroupId);
      if (g) primaryGroups = [g];
    } else {
      const detected = detectGroupsFromTitle(title, reg, channel, extraContext, 4);
      if (detected.length > 0) {
        primaryGroups = detected;
      } else if (isShorts) {
        // On Shorts with no group keywords in title/channel, search all 51 groups automatically
        isAllGroupsMode = true;
      } else {
        primaryGroups = [reg.groups[0]];
      }
    }

    if (!isAllGroupsMode && primaryGroups.length === 0) {
      primaryGroups = [reg.groups[0]];
    }

    const targetGroupId = isAllGroupsMode ? ALL_GROUPS_ID : primaryGroups[0].id;
    const targetGroupIds = isAllGroupsMode ? undefined : primaryGroups.map((g) => g.id);
    // Shorts defaults to lazy cross-group fallback so 2-3 group cha videos work even when
    // only the host channel's group appears in the title/metadata
    const crossGroupFallback = isShorts && !isAllGroupsMode;

    const multiLabel =
      primaryGroups.length > 1 ? primaryGroups.map((g) => g.displayName).join(' + ') : undefined;
    const scanTargetLabel = isAllGroupsMode
      ? `All ${reg.groups.length} Groups`
      : multiLabel ?? primaryGroups[0].displayName;

    const switcher = {
      groups: reg.groups,
      activeGroupId: isAllGroupsMode
        ? ALL_GROUPS_ID
        : primaryGroups.length > 1
          ? MULTI_GROUPS_ID
          : primaryGroups[0].id,
      multiLabel,
      onSwitch: (newGroupId: string) => {
        triggerIdentify(newGroupId);
      },
    };

    showToast(overlayHost, `Scanning (${scanTargetLabel})...`, 'loading', undefined, shortsLayout);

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

    let frame: { dataUrl: string; width: number; height: number } | null = null;
    try {
      frame = captureVideoFrameDataUrl(video);
    } catch (captureErr) {
      const isFallbackTrigger =
        (captureErr instanceof DOMException && captureErr.name === 'SecurityError') ||
        (captureErr instanceof Error &&
          (captureErr.name === 'SecurityError' || captureErr.name === 'BlankFrameError'));
      if (!isFallbackTrigger) {
        throw captureErr;
      }
    }

    let response: IdentifyResponse;
    let usedVisibleTab = false;
    let fallbackGeom: {
      box: RenderedVideoBox;
      visLeft: number;
      visTop: number;
      visW: number;
      visH: number;
    } | null = null;

    if (frame) {
      response = await sendWithTimeout({
        type: 'IDENTIFY_FRAME',
        imageDataUrl: frame.dataUrl,
        videoWidth: frame.width,
        videoHeight: frame.height,
        groupId: targetGroupId,
        groupIds: targetGroupIds,
        crossGroupFallback,
        captureMethod: 'video-canvas',
      });
    } else {
      usedVisibleTab = true;
      const box = computeRenderedVideoBox(video, overlayHost);
      if (!box) {
        throw new Error('Unable to measure video player bounds');
      }
      const vRect = video.getBoundingClientRect();
      const pRect = player.getBoundingClientRect();
      const visLeft = Math.max(0, box.viewportLeft, vRect.left, pRect.left);
      const visTop = Math.max(0, box.viewportTop, vRect.top, pRect.top);
      const visRight = Math.min(
        window.innerWidth,
        box.viewportLeft + box.width,
        vRect.right,
        pRect.right
      );
      const visBottom = Math.min(
        window.innerHeight,
        box.viewportTop + box.height,
        vRect.bottom,
        pRect.bottom
      );
      const visW = visRight - visLeft;
      const visH = visBottom - visTop;
      if (visW < 16 || visH < 16) {
        throw new Error('Video is scrolled out of view — scroll back to the video to scan');
      }

      fallbackGeom = { box, visLeft, visTop, visW, visH };
      const dpr = window.devicePixelRatio || 1;
      const cropRect: CropRect = {
        x: Math.round(visLeft * dpr),
        y: Math.round(visTop * dpr),
        width: Math.round(visW * dpr),
        height: Math.round(visH * dpr),
      };

      // Hide BiasCheck UI during screenshot capture so previous overlays never bake into re-scans
      const hiddenEls: { el: HTMLElement; prevVisibility: string }[] = [];
      for (const el of document.querySelectorAll<HTMLElement>(
        `#${TOAST_ID}, #${OVERLAY_ID}, .bc-shorts-fab`
      )) {
        hiddenEls.push({ el, prevVisibility: el.style.visibility });
        el.style.visibility = 'hidden';
      }

      try {
        if (hiddenEls.length > 0) {
          await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        }
        if (isStale()) return;

        response = await sendWithTimeout({
          type: 'CAPTURE_TAB_AND_IDENTIFY',
          groupId: targetGroupId,
          groupIds: targetGroupIds,
          crossGroupFallback,
          cropRect,
          videoWidth: cropRect.width,
          videoHeight: cropRect.height,
        });
      } finally {
        for (const { el, prevVisibility } of hiddenEls) {
          if (el.isConnected) {
            el.style.visibility = prevVisibility;
          }
        }
      }
    }

    if (isStale()) return;

    if (!response?.ok) {
      if (overrideGroupId) {
        clearOverlayDom();
      }
      const errText = response?.error ?? 'Unknown error';
      if (
        usedVisibleTab &&
        (errText.includes('activeTab') ||
          errText.includes('<all_urls>') ||
          errText.toLowerCase().includes('permission'))
      ) {
        showToast(
          overlayHost,
          'DRM-protected video — press Alt+I or click the BiasCheck toolbar icon',
          'error',
          switcher,
          shortsLayout
        );
        return;
      }
      showToast(overlayHost, `BiasCheck error: ${errText}`, 'error', switcher, shortsLayout);
      return;
    }

    const faces =
      usedVisibleTab && fallbackGeom
        ? remapCroppedFaces(
            response.faces,
            fallbackGeom.box,
            fallbackGeom.visLeft,
            fallbackGeom.visTop,
            fallbackGeom.visW,
            fallbackGeom.visH
          )
        : response.faces;

    if (faces.length === 0) {
      clearOverlayDom();
      showToast(
        overlayHost,
        'No clear faces detected in this frame',
        'info',
        switcher,
        shortsLayout
      );
      return;
    }

    await renderFacesOverlay(faces, primaryGroups, video, overlayHost, isShorts, true);
    if (isStale()) {
      clearOverlayDom();
      return;
    }

    const t = response.telemetry;
    const identifiedFaces = faces.filter((f) => f.member !== null);
    const identifiedCount = identifiedFaces.length;
    const matchedGroupsCount = new Set(
      identifiedFaces.map((f) => f.groupId ?? primaryGroups[0]?.id).filter(Boolean)
    ).size;
    const modeTag = t ? (t.modelTier === 'hd' ? 'HD' : 'Lite') : '';
    const memberWord = identifiedCount === 1 ? 'member' : 'members';
    const prefix = reg.groups.length > 1 ? '' : `${scanTargetLabel} • `;
    const crossTag =
      matchedGroupsCount > 1
        ? ` (${matchedGroupsCount} groups)`
        : t?.crossGroupHits && t.crossGroupHits > 0
          ? ' (cross-group)'
          : '';
    const summaryText =
      identifiedCount === 0
        ? isShorts
          ? `${prefix}No match (${faces.length} other)`
          : settings.showUnknown
            ? `${prefix}No ${scanTargetLabel} members matched (${faces.length} other)`
            : `${prefix}No ${scanTargetLabel} members matched (${faces.length} other — enable Advanced → Show Unmatched Faces)`
        : `${prefix}${identifiedCount} ${memberWord}${crossTag}${modeTag ? ` • ${modeTag}` : ''}`;
    showToast(overlayHost, summaryText, 'info', switcher, shortsLayout);
  } catch (err) {
    if (myScanId !== activeScanId || !video.isConnected || !overlayHost.isConnected) return;
    if (overrideGroupId) {
      clearOverlayDom();
    }
    const rawMsg = err instanceof Error ? err.message : String(err);
    const friendlyMsg =
      rawMsg.includes('Extension context invalidated') || !chrome.runtime?.id
        ? 'BiasCheck updated — refresh this YouTube tab to reconnect.'
        : `BiasCheck failed: ${rawMsg}`;
    showToast(overlayHost, friendlyMsg, 'error', undefined, shortsLayout);
  } finally {
    if (inFlightScanId === myScanId) {
      inFlightScanId = null;
    }
  }
}

function createScanIconSvg(): SVGSVGElement {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', '22');
  svg.setAttribute('height', '22');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '2');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');

  const pathDefs = [
    'M4 8V6a2 2 0 0 1 2-2h2',
    'M4 16v2a2 2 0 0 0 2 2h2',
    'M16 4h2a2 2 0 0 1 2 2v2',
    'M16 20h2a2 2 0 0 0 2-2v-2',
    'M8.5 16.5c.8-1.6 2-2.3 3.5-2.3s2.7.7 3.5 2.3',
  ];
  for (const d of pathDefs) {
    const p = document.createElementNS(NS, 'path');
    p.setAttribute('d', d);
    svg.appendChild(p);
  }

  const circle = document.createElementNS(NS, 'circle');
  circle.setAttribute('cx', '12');
  circle.setAttribute('cy', '10');
  circle.setAttribute('r', '2.6');
  svg.appendChild(circle);

  return svg;
}

function findShortsActionBar(activeReel: HTMLElement): HTMLElement | null {
  return (
    activeReel.querySelector<HTMLElement>('reel-action-bar-view-model') ??
    activeReel.querySelector<HTMLElement>('#actions') ??
    activeReel.querySelector<HTMLElement>('.action-container')
  );
}

function injectShortsButton() {
  if (!isShortsPage()) {
    document.querySelectorAll<HTMLElement>(`#${SHORTS_BUTTON_WRAP_ID}`).forEach((el) => el.remove());
    return;
  }

  const activeReel = getActiveShortsRenderer();
  if (!activeReel) {
    document.querySelectorAll<HTMLElement>(`#${SHORTS_BUTTON_WRAP_ID}`).forEach((el) => el.remove());
    return;
  }

  const actionBar = findShortsActionBar(activeReel);
  if (actionBar) {
    document.querySelectorAll<HTMLElement>(`#${SHORTS_BUTTON_WRAP_ID}`).forEach((existing) => {
      if (!actionBar.contains(existing) || existing.classList.contains('bc-shorts-fab')) {
        existing.remove();
      }
    });
    if (actionBar.querySelector(`#${SHORTS_BUTTON_WRAP_ID}`)) return;

    const wrap = document.createElement('div');
    wrap.id = SHORTS_BUTTON_WRAP_ID;
    wrap.className = 'bc-shorts-action';
    stopPlayerEventPropagation(wrap);

    const btn = document.createElement('button');
    btn.id = SHORTS_BUTTON_ID;
    btn.type = 'button';
    btn.className = 'bc-shorts-action-btn';
    btn.title = 'BiasCheck: Pause & Identify Members (Alt+I)';
    btn.setAttribute('aria-label', 'BiasCheck: Identify K-Pop Members');
    btn.appendChild(createScanIconSvg());
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      triggerIdentify();
    });

    const label = document.createElement('span');
    label.className = 'bc-shorts-action-label';
    label.textContent = 'BiasID';
    label.setAttribute('aria-hidden', 'true');

    wrap.appendChild(btn);
    wrap.appendChild(label);
    actionBar.prepend(wrap);
    return;
  }

  // Fallback floating button if YouTube Shorts changes its action-bar DOM structure
  const pair = getVideoAndPlayer();
  if (!pair || !pair.isShorts) {
    document.querySelectorAll<HTMLElement>(`#${SHORTS_BUTTON_WRAP_ID}`).forEach((el) => el.remove());
    return;
  }

  const host = pair.overlayHost;
  document.querySelectorAll<HTMLElement>(`#${SHORTS_BUTTON_WRAP_ID}`).forEach((existing) => {
    if (!host.contains(existing)) {
      existing.remove();
    }
  });
  const existingFab = host.querySelector<HTMLElement>(`#${SHORTS_BUTTON_WRAP_ID}`);
  if (existingFab) {
    positionShortsFab(existingFab, pair.video, host);
    return;
  }

  const wrap = document.createElement('div');
  wrap.id = SHORTS_BUTTON_WRAP_ID;
  wrap.className = 'bc-shorts-action bc-shorts-fab';
  stopPlayerEventPropagation(wrap);

  positionShortsFab(wrap, pair.video, host);

  const btn = document.createElement('button');
  btn.id = SHORTS_BUTTON_ID;
  btn.type = 'button';
  btn.className = 'bc-shorts-action-btn';
  btn.title = 'BiasCheck: Pause & Identify Members (Alt+I)';
  btn.setAttribute('aria-label', 'BiasCheck: Identify K-Pop Members');
  btn.appendChild(createScanIconSvg());
  btn.addEventListener('click', (e) => {
    e.preventDefault();
    e.stopPropagation();
    triggerIdentify();
  });

  wrap.appendChild(btn);
  host.appendChild(wrap);
}

function injectPlayerButton() {
  injectShortsButton();

  const controls = document.querySelector<HTMLElement>('#movie_player .ytp-right-controls');

  // Remove any stray buttons injected outside #movie_player (e.g. #inline-preview-player)
  document.querySelectorAll<HTMLElement>(`#${BUTTON_ID}`).forEach((existing) => {
    if (!controls || !controls.contains(existing)) {
      existing.remove();
    }
  });

  if (!controls || controls.closest('#inline-preview-player')) return;
  if (controls.querySelector(`#${BUTTON_ID}`)) return;

  const btn = document.createElement('button');
  btn.id = BUTTON_ID;
  btn.type = 'button';
  btn.className = 'ytp-button bc-player-btn';
  btn.title = 'BiasCheck: Pause & Identify Members (Alt+I)';
  btn.setAttribute('aria-label', 'BiasCheck: Identify K-Pop Members');
  btn.appendChild(createScanIconSvg());
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    triggerIdentify();
  });

  controls.prepend(btn);
}

// Re-position overlay and Shorts chrome cleanly on resize / fullscreen / theater toggle (rAF-throttled)
function repositionOverlay() {
  const hasFaces = lastRenderedFaces.length > 0;
  const hasShortsChrome =
    (isShortsPage() || lastRenderedIsShorts) &&
    Boolean(
      document.querySelector(`#${TOAST_ID}.bc-toast-shorts`) ||
        document.querySelector(`#${SHORTS_BUTTON_WRAP_ID}.bc-shorts-fab`)
    );
  if (!hasFaces && !hasShortsChrome) return;
  if (repositionRafId !== null) return;
  repositionRafId = requestAnimationFrame(() => {
    repositionRafId = null;
    const pair = getVideoAndPlayer();
    if (!pair) return;
    if (lastRenderedFaces.length > 0) {
      renderFacesOverlay(
        lastRenderedFaces,
        lastRenderedGroups,
        pair.video,
        pair.overlayHost,
        pair.isShorts || lastRenderedIsShorts,
        false
      ).catch(() => {});
    }
    repositionShortsChrome(pair);
  });
}

// Live-sync showUnknown and biases changes from popup or other tabs onto open overlays
chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName !== 'local' || !changes.biascheckSettings) return;
  if (lastRenderedFaces.length === 0) return;

  const oldSettings: ExtensionSettings = {
    ...DEFAULT_SETTINGS,
    ...(changes.biascheckSettings.oldValue ?? {}),
  };
  const newSettings: ExtensionSettings = {
    ...DEFAULT_SETTINGS,
    ...(changes.biascheckSettings.newValue ?? {}),
  };

  if (oldSettings.showUnknown !== newSettings.showUnknown) {
    repositionOverlay();
    return;
  }

  const activeGroupIds = new Set<string>();
  document.querySelectorAll<HTMLElement>(`#${OVERLAY_ID} .bc-face-box`).forEach((el) => {
    if (el.dataset.groupId) activeGroupIds.add(el.dataset.groupId);
  });
  for (const g of lastRenderedGroups) {
    activeGroupIds.add(g.id);
  }

  for (const groupId of activeGroupIds) {
    const oldBiases = oldSettings.biases[groupId] ?? [];
    const newBiases = newSettings.biases[groupId] ?? [];
    const biasesChanged =
      oldBiases.length !== newBiases.length ||
      oldBiases.some((name, idx) => name !== newBiases[idx]);
    if (biasesChanged) {
      syncBiasUIForGroup(groupId, new Set(newBiases));
    }
  }
});

// Listen for messages from Popup or Background (keyboard command)
chrome.runtime.onMessage.addListener((msg: RuntimeMessage, _sender, sendResponse) => {
  if (msg.type === 'TRIGGER_IDENTIFY_FROM_POPUP') {
    triggerIdentify();
    sendResponse({ ok: true });
    return false;
  }
  if (msg.type === 'GET_ACTIVE_PAGE_INFO') {
    loadRegistry()
      .then((reg) => {
        const { title, channel, extraContext } = getYouTubeTitleAndChannel();
        const detected = detectGroupsFromTitle(title, reg, channel, extraContext, 4);
        const pair = getVideoAndPlayer();
        sendResponse({
          ok: true,
          isYouTubeWatch: Boolean(pair),
          isShorts: isShortsPage(),
          title,
          detectedGroupId: detected[0]?.id ?? null,
          detectedGroupName:
            detected.length > 0 ? detected.map((g) => g.displayName).join(' + ') : null,
        } satisfies ActivePageInfoResponse);
      })
      .catch((err) => {
        sendResponse({
          ok: false,
          error: err instanceof Error ? err.message : String(err),
          isYouTubeWatch: Boolean(getVideoAndPlayer()),
          isShorts: isShortsPage(),
          title: '',
          detectedGroupId: null,
          detectedGroupName: null,
        } satisfies ActivePageInfoResponse);
      });
    return true;
  }
  return false;
});

// Keyboard shortcuts inside YouTube page (Escape to clear, Alt+I fallback)
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    clearOverlay();
    clearToast();
    return;
  }
  if (
    !isEditableTarget(e.target) &&
    e.code === 'KeyI' &&
    e.altKey &&
    !e.ctrlKey &&
    !e.metaKey &&
    !e.shiftKey
  ) {
    e.preventDefault();
    triggerIdentify();
  }
});

window.addEventListener('resize', repositionOverlay);
document.addEventListener('fullscreenchange', repositionOverlay);

function handleYouTubeNavigation() {
  lastKnownUrl = location.href;
  lastActiveShortsReel = isShortsPage() ? getActiveShortsRenderer() : null;
  clearOverlay();
  clearToast();
  unbindVideoAutoClear();
  window.setTimeout(injectPlayerButton, 400);
}

window.addEventListener('yt-navigate-finish', handleYouTubeNavigation);
window.addEventListener('yt-page-data-updated', () => {
  injectPlayerButton();
});

// Throttled watch for YouTube player DOM mounting
function scheduleInjectPlayerButton() {
  if (injectThrottleTimer !== null) return;
  injectThrottleTimer = window.setTimeout(() => {
    injectThrottleTimer = null;
    injectPlayerButton();
  }, 200);
}

function syncShortsTransition(activeReel: HTMLElement | null): boolean {
  const urlChanged = location.href !== lastKnownUrl;
  const reelChanged = isShortsPage() && activeReel !== lastActiveShortsReel;
  if (!urlChanged && !reelChanged) return false;

  lastKnownUrl = location.href;
  lastActiveShortsReel = activeReel;
  clearOverlay();
  clearToast();
  unbindVideoAutoClear();
  scheduleInjectPlayerButton();
  return true;
}

function handleDomMutations() {
  const isShorts = isShortsPage();
  const activeReel = isShorts ? getActiveShortsRenderer() : null;
  if (syncShortsTransition(activeReel)) return;

  if (isShorts) {
    if (activeReel) {
      const actionBar = findShortsActionBar(activeReel);
      const existing = activeReel.querySelector<HTMLElement>(`#${SHORTS_BUTTON_WRAP_ID}`);
      if (!existing || !activeReel.contains(existing) || (actionBar && !actionBar.contains(existing))) {
        scheduleInjectPlayerButton();
      }
    }
    return;
  }

  const controls = document.querySelector<HTMLElement>('#movie_player .ytp-right-controls');
  if (controls && !controls.querySelector(`#${BUTTON_ID}`)) {
    scheduleInjectPlayerButton();
  }
}

const observer = new MutationObserver(() => {
  if (mutationCheckTimer !== null) return;
  mutationCheckTimer = window.setTimeout(() => {
    mutationCheckTimer = null;
    handleDomMutations();
  }, 120);
});
observer.observe(document.documentElement, {
  childList: true,
  subtree: true,
  attributes: true,
  attributeFilter: ['is-active'],
});
lastActiveShortsReel = isShortsPage() ? getActiveShortsRenderer() : null;
injectPlayerButton();
