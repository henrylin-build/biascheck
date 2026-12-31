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
const SAFE_HEX_COLOR_RE = /^#[0-9a-fA-F]{3,8}$/;

let registry: GroupsRegistry | null = null;
let lastRenderedFaces: IdentifiedFace[] = [];
let lastRenderedGroup: GroupConfig | null = null;
let activeScanId = 0;
let inFlightScanId: number | null = null;
let renderSeq = 0;
let repositionRafId: number | null = null;
let toastDismissTimer: number | null = null;
let injectThrottleTimer: number | null = null;

let boundVideo: HTMLVideoElement | null = null;
let boundVideoClearHandler: (() => void) | null = null;
let overlayResizeObserver: ResizeObserver | null = null;
let observedPlayerEl: HTMLElement | null = null;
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

function saveBiasToggle(groupId: string, stageName: string): Promise<boolean> {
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
    settings.biases = { ...settings.biases, [groupId]: Array.from(current) };
    await chrome.storage.local.set({ biascheckSettings: settings });
    return added;
  });
}

function stopPlayerEventPropagation(el: HTMLElement) {
  const stop = (e: Event) => e.stopPropagation();
  el.addEventListener('click', stop);
  el.addEventListener('mousedown', stop);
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

function getVideoAndPlayer(): { video: HTMLVideoElement; player: HTMLElement } | null {
  const isShorts = location.pathname.startsWith('/shorts/');
  const isWatch = location.pathname.startsWith('/watch');
  const candidates: HTMLElement[] = [];

  if (isShorts) {
    const activeShort = document.querySelector<HTMLElement>(
      'ytd-reel-video-renderer[is-active] .html5-video-player'
    );
    if (activeShort) candidates.push(activeShort);
  } else {
    const mainPlayer = document.querySelector<HTMLElement>('#movie_player.html5-video-player');
    if (mainPlayer) candidates.push(mainPlayer);
    const activeShort = document.querySelector<HTMLElement>(
      'ytd-reel-video-renderer[is-active] .html5-video-player'
    );
    if (activeShort && !candidates.includes(activeShort)) candidates.push(activeShort);
  }

  for (const el of document.querySelectorAll<HTMLElement>('.html5-video-player')) {
    if (!candidates.includes(el)) candidates.push(el);
  }

  let best: { video: HTMLVideoElement; player: HTMLElement; score: number } | null = null;
  for (const player of candidates) {
    if ((isWatch || isShorts) && isInlinePreviewPlayer(player)) continue;
    if (isShorts) {
      const reel = player.closest('ytd-reel-video-renderer');
      if (reel && !reel.hasAttribute('is-active')) continue;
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
  return best ? { video: best.video, player: best.player } : null;
}

function getYouTubeTitleAndChannel(): { title: string; channel: string } {
  const fallbackTitle = document.title.replace(/\s*-\s*YouTube$/, '').trim();

  if (location.pathname.startsWith('/shorts/')) {
    const activeReel = document.querySelector<HTMLElement>('ytd-reel-video-renderer[is-active]');
    const titleEl = activeReel?.querySelector<HTMLElement>(
      'h2.ytShortsVideoTitleViewModelShortsVideoTitle, .ytShortsVideoTitleViewModelShortsVideoTitle, h2.title yt-formatted-string, ytd-reel-player-header-renderer h2, #overlay h2'
    );
    const channelEl = activeReel?.querySelector<HTMLElement>(
      'yt-reel-channel-bar-view-model a, .ytReelChannelBarViewModelChannelName a, ytd-channel-name a, #channel-name a'
    );
    return {
      title: titleEl?.textContent?.trim() || fallbackTitle,
      channel: channelEl?.textContent?.trim() || '',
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
  return { title, channel };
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
  player: HTMLElement
): RenderedVideoBox | null {
  const vRect = video.getBoundingClientRect();
  if (vRect.width <= 0 || vRect.height <= 0 || video.videoWidth <= 0 || video.videoHeight <= 0) {
    return null;
  }
  const pRect = player.getBoundingClientRect();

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

function computeObservedSizeKey(video: HTMLVideoElement, player: HTMLElement): string {
  const pr = player.getBoundingClientRect();
  const vr = video.getBoundingClientRect();
  return `${Math.round(pr.width)}x${Math.round(pr.height)}|${Math.round(vr.width)}x${Math.round(vr.height)}`;
}

function stopOverlayResizeObserver() {
  if (overlayResizeObserver) {
    overlayResizeObserver.disconnect();
    overlayResizeObserver = null;
  }
  observedPlayerEl = null;
  observedVideoEl = null;
  observedSizeKey = '';
}

function startOverlayResizeObserver(video: HTMLVideoElement, player: HTMLElement) {
  if (typeof ResizeObserver === 'undefined') return;
  const currentKey = computeObservedSizeKey(video, player);
  if (
    overlayResizeObserver &&
    observedPlayerEl === player &&
    observedVideoEl === video
  ) {
    observedSizeKey = currentKey;
    return;
  }
  stopOverlayResizeObserver();
  observedPlayerEl = player;
  observedVideoEl = video;
  observedSizeKey = currentKey;
  overlayResizeObserver = new ResizeObserver(() => {
    const nextKey = computeObservedSizeKey(video, player);
    if (nextKey === observedSizeKey) return;
    observedSizeKey = nextKey;
    repositionOverlay();
  });
  overlayResizeObserver.observe(player);
  if (video !== player) {
    overlayResizeObserver.observe(video);
  }
}

function clearToast() {
  if (toastDismissTimer !== null) {
    window.clearTimeout(toastDismissTimer);
    toastDismissTimer = null;
  }
  document.querySelectorAll(`#${TOAST_ID}`).forEach((el) => el.remove());
}

function clearOverlayDom() {
  renderSeq++;
  if (repositionRafId !== null) {
    cancelAnimationFrame(repositionRafId);
    repositionRafId = null;
  }
  stopOverlayResizeObserver();
  lastRenderedFaces = [];
  lastRenderedGroup = null;
  document.querySelectorAll(`#${OVERLAY_ID}`).forEach((el) => el.remove());
}

function clearOverlay() {
  activeScanId++;
  inFlightScanId = null;
  clearOverlayDom();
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
  clearToast();
  const toast = document.createElement('div');
  toast.id = TOAST_ID;
  toast.className = `bc-toast bc-toast-${variant}`;
  toast.setAttribute('role', variant === 'error' ? 'alert' : 'status');
  toast.setAttribute('aria-live', variant === 'error' ? 'assertive' : 'polite');
  stopPlayerEventPropagation(toast);

  if (groupSwitcher && groupSwitcher.groups.length > 1) {
    const select = document.createElement('select');
    select.className = 'bc-toast-select';
    select.title = 'Switch target group & re-identify';
    select.setAttribute('aria-label', 'Switch target K-Pop group and re-identify');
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
      groupSwitcher.onSwitch(select.value);
    });
    toast.appendChild(select);
  }

  const span = document.createElement('span');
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

  player.appendChild(toast);
  if (variant === 'error') {
    toastDismissTimer = window.setTimeout(() => {
      toastDismissTimer = null;
      toast.remove();
    }, 4500);
  }
}

function syncBiasUIForGroup(biasNames: Set<string>) {
  document.querySelectorAll<HTMLElement>(`#${OVERLAY_ID} .bc-face-box`).forEach((frameEl) => {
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
  group: GroupConfig,
  video: HTMLVideoElement,
  player: HTMLElement,
  animate = true
) {
  const myRenderSeq = ++renderSeq;
  lastRenderedFaces = faces;
  lastRenderedGroup = group;

  const settings = await getSettings();
  if (myRenderSeq !== renderSeq || !video.isConnected || !player.isConnected) {
    return;
  }

  document.querySelectorAll(`#${OVERLAY_ID}`).forEach((el) => el.remove());

  const visibleFaces = faces.filter((face) => face.member !== null || settings.showUnknown);
  if (visibleFaces.length === 0) {
    stopOverlayResizeObserver();
    return;
  }

  const box = computeRenderedVideoBox(video, player);
  if (!box) {
    stopOverlayResizeObserver();
    return;
  }

  const pRect = player.getBoundingClientRect();
  const biases = new Set(settings.biases[group.id] ?? []);
  const memberMap = new Map<string, MemberMeta>(group.members.map((m) => [m.stageName, m]));

  const root = document.createElement('div');
  root.id = OVERLAY_ID;
  root.className = animate ? 'bc-overlay-root' : 'bc-overlay-root bc-no-animate';

  for (const face of visibleFaces) {
    const x1 = box.left + face.nx1 * box.width;
    const y1 = box.top + face.ny1 * box.height;
    const w = (face.nx2 - face.nx1) * box.width;
    const h = (face.ny2 - face.ny1) * box.height;

    const meta = face.member ? memberMap.get(face.member) : undefined;
    const color =
      meta?.color && SAFE_HEX_COLOR_RE.test(meta.color) ? meta.color : '#94a3b8';
    const isBias = face.member ? biases.has(face.member) : false;

    const frameEl = document.createElement('div');
    frameEl.className = `bc-face-box bc-conf-${face.confidence}`;
    if (meta) {
      frameEl.dataset.member = meta.stageName;
    }
    frameEl.style.left = `${x1}px`;
    frameEl.style.top = `${y1}px`;
    frameEl.style.width = `${w}px`;
    frameEl.style.height = `${h}px`;
    frameEl.style.setProperty('--bc-color', color);
    frameEl.style.setProperty('--bc-x1', `${x1}px`);
    frameEl.style.setProperty('--bc-x2', `${x1 + w}px`);
    frameEl.style.setProperty('--bc-player-w', `${pRect.width}px`);

    const spaceBelow = pRect.height - (y1 + h);
    if (y1 < 140 && spaceBelow > y1) {
      frameEl.classList.add('bc-flip-below');
    }

    const centerX = x1 + w / 2;
    if (centerX < 115) {
      frameEl.classList.add('bc-align-left');
    } else if (centerX > pRect.width - 115) {
      frameEl.classList.add('bc-align-right');
    }

    // Floating member name pill
    const pill = document.createElement('div');
    pill.className = 'bc-pill';
    pill.tabIndex = 0;
    pill.setAttribute('role', 'button');
    stopPlayerEventPropagation(pill);
    pill.addEventListener('click', (e) => {
      if ((e.target as HTMLElement | null)?.closest('.bc-card')) return;
      const willPin = !pill.classList.contains('bc-card-pinned');
      document
        .querySelectorAll<HTMLElement>(`#${OVERLAY_ID} .bc-pill.bc-card-pinned`)
        .forEach((other) => other.classList.remove('bc-card-pinned'));
      if (willPin) {
        pill.classList.add('bc-card-pinned');
      }
    });

    const labelText =
      face.member === null
        ? 'Unknown'
        : face.confidence === 'medium'
          ? `${face.member}?`
          : face.member;
    pill.setAttribute(
      'aria-label',
      `${labelText}${isBias ? ', my bias' : ''} — inspect member details`
    );

    const dot = document.createElement('span');
    dot.className = 'bc-dot';
    dot.setAttribute('aria-hidden', 'true');
    pill.appendChild(dot);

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
    sub.textContent = meta
      ? `${group.displayName} • ${meta.birthYear} • ${meta.nationality} • ${(face.score * 100).toFixed(0)}%`
      : `Low confidence (${(face.score * 100).toFixed(0)}%) • ${face.facePx}px`;
    card.appendChild(sub);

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
      biasBtn.type = 'button';
      biasBtn.className = `bc-bias-btn ${isBias ? 'active' : ''}`;
      biasBtn.textContent = isBias ? '★ My Bias' : '☆ Set as Bias';
      biasBtn.setAttribute('aria-pressed', String(isBias));
      biasBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        try {
          const nowBias = await saveBiasToggle(group.id, meta.stageName);
          if (nowBias) {
            biases.add(meta.stageName);
          } else {
            biases.delete(meta.stageName);
          }
          syncBiasUIForGroup(biases);
        } catch {
          // Ignore storage error if extension context was invalidated
        }
      });
      card.appendChild(biasBtn);
    }

    pill.appendChild(card);
    frameEl.appendChild(pill);
    root.appendChild(frameEl);
  }

  player.appendChild(root);
  startOverlayResizeObserver(video, player);
}

function unbindVideoAutoClear() {
  if (boundVideo && boundVideoClearHandler) {
    boundVideo.removeEventListener('play', boundVideoClearHandler);
    boundVideo.removeEventListener('seeked', boundVideoClearHandler);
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

  const { video, player } = pair;
  bindVideoAutoClear(video);

  const myScanId = ++activeScanId;
  inFlightScanId = myScanId;

  const isStale = () => myScanId !== activeScanId || !video.isConnected || !video.paused;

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
        groupId: group.id,
        captureMethod: 'video-canvas',
      });
    } else {
      usedVisibleTab = true;
      const box = computeRenderedVideoBox(video, player);
      if (!box) {
        throw new Error('Unable to measure video player bounds');
      }
      const visLeft = Math.max(0, box.viewportLeft);
      const visTop = Math.max(0, box.viewportTop);
      const visRight = Math.min(window.innerWidth, box.viewportLeft + box.width);
      const visBottom = Math.min(window.innerHeight, box.viewportTop + box.height);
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

      // Hide loading toast during screenshot capture so it is not baked into the image
      const toastEl = document.getElementById(TOAST_ID);
      if (toastEl) {
        toastEl.style.visibility = 'hidden';
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      }
      if (isStale()) return;

      try {
        response = await sendWithTimeout({
          type: 'CAPTURE_TAB_AND_IDENTIFY',
          groupId: group.id,
          cropRect,
          videoWidth: cropRect.width,
          videoHeight: cropRect.height,
        });
      } finally {
        if (toastEl && toastEl.isConnected) {
          toastEl.style.visibility = '';
        }
      }
    }

    if (isStale()) return;

    if (!response?.ok) {
      const errText = response?.error ?? 'Unknown error';
      if (
        usedVisibleTab &&
        (errText.includes('activeTab') ||
          errText.includes('<all_urls>') ||
          errText.toLowerCase().includes('permission'))
      ) {
        showToast(
          player,
          'DRM-protected video — press Alt+I or click the BiasCheck toolbar icon',
          'error',
          switcher
        );
        return;
      }
      showToast(player, `BiasCheck error: ${errText}`, 'error', switcher);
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
      showToast(player, 'No clear faces detected in this frame', 'info', switcher);
      return;
    }

    await renderFacesOverlay(faces, group, video, player, true);
    if (isStale()) {
      clearOverlayDom();
      return;
    }

    const t = response.telemetry;
    const identifiedCount = faces.filter((f) => f.member !== null).length;
    const modeTag = t ? (t.modelTier === 'hd' ? 'HD' : 'Lite') : '';
    const memberWord = identifiedCount === 1 ? 'member' : 'members';
    const prefix = reg.groups.length > 1 ? '' : `${group.displayName} • `;
    const summaryText =
      identifiedCount === 0
        ? settings.showUnknown
          ? `${prefix}No ${group.displayName} members matched (${faces.length} other)`
          : `${prefix}No ${group.displayName} members matched (${faces.length} other — enable Advanced → Show Unmatched Faces)`
        : `${prefix}${identifiedCount} ${memberWord} found${modeTag ? ` • ${modeTag}` : ''}`;
    showToast(player, summaryText, 'info', switcher);
  } catch (err) {
    if (myScanId !== activeScanId || !video.isConnected) return;
    const rawMsg = err instanceof Error ? err.message : String(err);
    const friendlyMsg =
      rawMsg.includes('Extension context invalidated') || !chrome.runtime?.id
        ? 'BiasCheck updated — refresh this YouTube tab to reconnect.'
        : `BiasCheck failed: ${rawMsg}`;
    showToast(player, friendlyMsg, 'error');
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

function injectPlayerButton() {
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

// Re-position overlay cleanly on resize / fullscreen / theater toggle (rAF-throttled)
function repositionOverlay() {
  if (lastRenderedFaces.length === 0 || !lastRenderedGroup) return;
  if (repositionRafId !== null) return;
  repositionRafId = requestAnimationFrame(() => {
    repositionRafId = null;
    if (lastRenderedFaces.length === 0 || !lastRenderedGroup) return;
    const pair = getVideoAndPlayer();
    if (!pair) return;
    renderFacesOverlay(lastRenderedFaces, lastRenderedGroup, pair.video, pair.player, false).catch(
      () => {}
    );
  });
}

// Live-sync showUnknown and biases changes from popup or other tabs onto open overlays
chrome.storage.onChanged.addListener((changes, areaName) => {
  if (areaName !== 'local' || !changes.biascheckSettings) return;
  if (lastRenderedFaces.length === 0 || !lastRenderedGroup) return;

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

  const groupId = lastRenderedGroup.id;
  const oldBiases = oldSettings.biases[groupId] ?? [];
  const newBiases = newSettings.biases[groupId] ?? [];
  const biasesChanged =
    oldBiases.length !== newBiases.length ||
    oldBiases.some((name, idx) => name !== newBiases[idx]);
  if (biasesChanged) {
    syncBiasUIForGroup(new Set(newBiases));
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
        const { title, channel } = getYouTubeTitleAndChannel();
        const detected = detectGroupFromTitle(title, reg, channel);
        sendResponse({
          ok: true,
          isYouTubeWatch: Boolean(getVideoAndPlayer()),
          title,
          detectedGroupId: detected?.id ?? null,
          detectedGroupName: detected?.displayName ?? null,
        });
      })
      .catch((err) => {
        sendResponse({
          ok: false,
          error: err instanceof Error ? err.message : String(err),
          isYouTubeWatch: Boolean(getVideoAndPlayer()),
          title: '',
          detectedGroupId: null,
          detectedGroupName: null,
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
  }, 250);
}

const observer = new MutationObserver(() => {
  const controls = document.querySelector<HTMLElement>('#movie_player .ytp-right-controls');
  if (controls && !controls.querySelector(`#${BUTTON_ID}`)) {
    scheduleInjectPlayerButton();
  }
});
observer.observe(document.documentElement, { childList: true, subtree: true });
injectPlayerButton();
