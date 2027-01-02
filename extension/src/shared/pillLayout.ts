export type PillAlign = 'left' | 'right' | 'center';

export interface PillLayoutInput {
  /** Face bounding box in host-local pixels */
  x1: number;
  y1: number;
  w: number;
  h: number;
  /** Natural rendered pill size (offsetWidth / offsetHeight) */
  pillW: number;
  pillH: number;
  /** Initial preferred side before collision resolution */
  initialFlipped: boolean;
  /** Natural unshifted left coordinate of the pill in host-local pixels */
  initialPillLeft: number;
}

export interface PillLayoutBounds {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface PillRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface PillPlacement {
  flipped: boolean;
  /** Extra vertical offset away from the face box (>= 0, in px) */
  lift: number;
  /** Horizontal nudge (in px) to stay inside safe video bounds */
  dx: number;
  /** Box-local X coordinate (px) for the shifted-pill leader stem, or null if face & pill are disjoint */
  stemX: number | null;
  /** Final resolved pill rect in host-local pixels */
  finalPillRect: PillRect;
}

type Rect = PillRect;

const BASE_GAP = 7;
const COLLISION_PAD_X = 4;
const COLLISION_PAD_Y = 4;
const LIFT_STEP_GAP = 5;
const MAX_LIFT_TIERS = 3;

/**
 * Compute the natural unshifted left coordinate of a pill in host-local pixels,
 * matching the CSS positioning rules in `overlay.css` for center/left/right alignment.
 */
export function computeInitialPillLeft(
  x1: number,
  w: number,
  pillW: number,
  align: PillAlign,
  bounds: PillLayoutBounds
): number {
  const boundsW = bounds.right - bounds.left;
  if (align === 'left') {
    return x1 + Math.max(0, 8 - (x1 - bounds.left));
  }
  if (align === 'right') {
    const rightInset = Math.max(0, x1 + w - bounds.left - boundsW + 8);
    return x1 + w - rightInset - pillW;
  }
  return x1 + w / 2 - pillW / 2;
}

function overlapArea(a: Rect, b: Rect, padX = 0, padY = 0): number {
  const ox = Math.max(0, Math.min(a.right + padX, b.right) - Math.max(a.left - padX, b.left));
  const oy = Math.max(0, Math.min(a.bottom + padY, b.bottom) - Math.max(a.top - padY, b.top));
  return ox * oy;
}

function outOfBoundsOverflow(r: Rect, safeTop: number, safeBottom: number): number {
  const topOver = Math.max(0, safeTop - r.top);
  const botOver = Math.max(0, r.bottom - safeBottom);
  return topOver + botOver;
}

/**
 * Resolve overlapping floating member pills (especially on narrow 9:16 Shorts
 * or crowded multi-member stages) by:
 * 1. Keeping each pill horizontally clamped inside the visible video bounds.
 * 2. Trying the natural side first, then flipping to the opposite side of the
 *    face box (staying 7px from the face when clear of other faces/pills).
 * 3. Lifting upward/downward in compact tiers if both sides are occupied.
 */
export function computePillPlacements(
  items: readonly PillLayoutInput[],
  bounds: PillLayoutBounds,
  isShorts: boolean
): PillPlacement[] {
  const n = items.length;
  if (n === 0) return [];

  const safeLeft = bounds.left + 6;
  const safeRight = bounds.right - 6;
  const rawSafeTop = bounds.top + (isShorts ? 98 : 44);
  const rawSafeBottom = bounds.bottom - (isShorts ? 128 : 44);
  let safeTop = rawSafeTop;
  let safeBottom = rawSafeBottom;
  if (safeTop > safeBottom) {
    const midY = (bounds.top + bounds.bottom) / 2;
    if (bounds.top <= bounds.bottom) {
      safeTop = Math.max(bounds.top, Math.min(bounds.bottom, Math.min(safeTop, midY)));
      safeBottom = Math.max(safeTop, Math.min(bounds.bottom, Math.max(safeBottom, midY)));
    } else {
      safeTop = midY;
      safeBottom = midY;
    }
  }

  const faceRects: Rect[] = items.map((it) => ({
    left: it.x1,
    top: it.y1,
    right: it.x1 + it.w,
    bottom: it.y1 + it.h,
  }));

  // Process faces left-to-right so alternating rows pack deterministically
  const order = items.map((_, i) => i).sort((a, b) => items[a].x1 - items[b].x1);
  const placements = new Array<PillPlacement>(n);
  const placedRects: Rect[] = [];

  for (const idx of order) {
    const it = items[idx];

    // Clamp pill horizontally inside [safeLeft, safeRight]
    const maxLeft = Math.max(safeLeft, safeRight - it.pillW);
    const clampedLeft = Math.max(safeLeft, Math.min(maxLeft, it.initialPillLeft));
    const dx = Math.round(clampedLeft - it.initialPillLeft);
    const pillLeft = it.initialPillLeft + dx;
    const pillRight = pillLeft + it.pillW;

    const stepY = it.pillH + LIFT_STEP_GAP;

    // Candidate order: natural side -> opposite side -> tiered lifts (natural, then opposite)
    const candidates: { flipped: boolean; lift: number; flipPenalty: number }[] = [
      { flipped: it.initialFlipped, lift: 0, flipPenalty: 0 },
      { flipped: !it.initialFlipped, lift: 0, flipPenalty: 1 },
    ];
    for (let tier = 1; tier <= MAX_LIFT_TIERS; tier++) {
      const lift = tier * stepY;
      candidates.push({ flipped: it.initialFlipped, lift, flipPenalty: 2 + tier * 3 });
      candidates.push({ flipped: !it.initialFlipped, lift, flipPenalty: 3 + tier * 3 });
    }

    let bestCandidate: { flipped: boolean; lift: number; rect: Rect; cost: number } | null = null;

    for (const cand of candidates) {
      const top = cand.flipped
        ? it.y1 + it.h + BASE_GAP + cand.lift
        : it.y1 - BASE_GAP - cand.lift - it.pillH;
      const bottom = top + it.pillH;
      const rect: Rect = { left: pillLeft, top, right: pillRight, bottom };

      let pillOverlap = 0;
      for (const prev of placedRects) {
        pillOverlap += overlapArea(rect, prev, COLLISION_PAD_X, COLLISION_PAD_Y);
      }

      let faceOverlap = 0;
      for (let f = 0; f < n; f++) {
        if (f === idx) continue;
        faceOverlap += overlapArea(rect, faceRects[f], 2, 2);
      }

      const overflow = outOfBoundsOverflow(rect, safeTop, safeBottom);

      // Ideal zero-collision, in-bounds placement found -> accept immediately
      if (pillOverlap === 0 && faceOverlap === 0 && overflow === 0) {
        bestCandidate = { flipped: cand.flipped, lift: cand.lift, rect, cost: 0 };
        break;
      }

      const cost =
        pillOverlap * 12 +
        faceOverlap * 4 +
        overflow * 80 +
        cand.flipPenalty * 10;

      if (!bestCandidate || cost < bestCandidate.cost) {
        bestCandidate = { flipped: cand.flipped, lift: cand.lift, rect, cost };
      }
    }

    const chosen = bestCandidate!;
    const roundedLift = Math.round(chosen.lift);
    const finalTop = chosen.flipped
      ? it.y1 + it.h + BASE_GAP + roundedLift
      : it.y1 - BASE_GAP - roundedLift - it.pillH;
    const finalPillRect: PillRect = {
      left: pillLeft,
      top: finalTop,
      right: pillRight,
      bottom: finalTop + it.pillH,
    };

    const pillPad = Math.min(8, it.pillW / 2);
    const stemMin = Math.max(0, pillLeft + pillPad - it.x1);
    const stemMax = Math.min(it.w, pillRight - pillPad - it.x1);
    const stemX =
      stemMin <= stemMax ? Math.max(stemMin, Math.min(stemMax, it.w / 2)) : null;

    placements[idx] = {
      flipped: chosen.flipped,
      lift: roundedLift,
      dx,
      stemX,
      finalPillRect,
    };
    placedRects.push(finalPillRect);
  }

  return placements;
}
