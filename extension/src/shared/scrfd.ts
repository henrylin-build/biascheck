import type { Point2D } from './umeyama';

export interface DetectedFace {
  bbox: [number, number, number, number]; // [x1, y1, x2, y2] in source image pixels
  score: number;
  kps: Point2D[]; // 5 landmarks
}

const STRIDES = [8, 16, 32] as const;
const NUM_ANCHORS = 2;

const anchorCache = new Map<string, Float32Array>();

function getAnchorCenters(h: number, w: number, stride: number): Float32Array {
  const key = `${h}x${w}_${stride}`;
  const cached = anchorCache.get(key);
  if (cached) return cached;

  const total = h * w * NUM_ANCHORS;
  const centers = new Float32Array(total * 2);
  let ptr = 0;
  for (let y = 0; y < h; y++) {
    const cy = y * stride;
    for (let x = 0; x < w; x++) {
      const cx = x * stride;
      for (let a = 0; a < NUM_ANCHORS; a++) {
        centers[ptr++] = cx;
        centers[ptr++] = cy;
      }
    }
  }
  anchorCache.set(key, centers);
  return centers;
}

/**
 * Convert RGBA ImageData (H x W) to NCHW Float32Array RGB normalized by (px - mean) / std.
 */
export function rgbaToNchwFloat32(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  mean: number,
  std: number
): Float32Array {
  const planeSize = width * height;
  const out = new Float32Array(3 * planeSize);
  const invStd = 1.0 / std;

  for (let i = 0; i < planeSize; i++) {
    const base = i * 4;
    out[i] = (rgba[base] - mean) * invStd; // R
    out[planeSize + i] = (rgba[base + 1] - mean) * invStd; // G
    out[2 * planeSize + i] = (rgba[base + 2] - mean) * invStd; // B
  }
  return out;
}

function iou(a: readonly [number, number, number, number], b: readonly [number, number, number, number]): number {
  const xx1 = Math.max(a[0], b[0]);
  const yy1 = Math.max(a[1], b[1]);
  const xx2 = Math.min(a[2], b[2]);
  const yy2 = Math.min(a[3], b[3]);
  const w = Math.max(0, xx2 - xx1 + 1);
  const h = Math.max(0, yy2 - yy1 + 1);
  const inter = w * h;
  const areaA = Math.max(0, a[2] - a[0] + 1) * Math.max(0, a[3] - a[1] + 1);
  const areaB = Math.max(0, b[2] - b[0] + 1) * Math.max(0, b[3] - b[1] + 1);
  return inter / (areaA + areaB - inter + 1e-6);
}

export function nms(faces: DetectedFace[], iouThresh = 0.4): DetectedFace[] {
  const sorted = [...faces].sort((a, b) => b.score - a.score);
  const kept: DetectedFace[] = [];
  for (const cand of sorted) {
    let suppressed = false;
    for (const k of kept) {
      if (iou(cand.bbox, k.bbox) > iouThresh) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) kept.push(cand);
  }
  return kept;
}

/**
 * Decode SCRFD 9-tensor output (3 scores, 3 bbox deltas, 3 kps deltas across strides 8/16/32)
 * back to original image pixel coordinates.
 */
export function decodeScrfdOutputs(
  outputs: Float32Array[],
  inputWidth: number,
  inputHeight: number,
  scale: number,
  scoreThresh = 0.42,
  nmsThresh = 0.4,
  minFaceSize = 24,
  imgWidth?: number,
  imgHeight?: number
): DetectedFace[] {
  const fmc = STRIDES.length;
  if (outputs.length !== fmc * 3) {
    throw new Error(`Expected ${fmc * 3} SCRFD output tensors, got ${outputs.length}`);
  }
  if (
    !Number.isFinite(scale) ||
    scale <= 0 ||
    inputWidth <= 0 ||
    inputHeight <= 0 ||
    inputWidth % 32 !== 0 ||
    inputHeight % 32 !== 0
  ) {
    throw new Error(
      `Invalid SCRFD input geometry: ${inputWidth}x${inputHeight}, scale=${scale}`
    );
  }

  const rawFaces: DetectedFace[] = [];

  for (let idx = 0; idx < fmc; idx++) {
    const stride = STRIDES[idx];
    const scores = outputs[idx];
    const bboxes = outputs[idx + fmc];
    const kpss = outputs[idx + fmc * 2];
    const centers = getAnchorCenters(inputHeight / stride, inputWidth / stride, stride);

    const expectedAnchors = centers.length / 2;
    if (
      scores.length !== expectedAnchors ||
      bboxes.length !== expectedAnchors * 4 ||
      kpss.length !== expectedAnchors * 10
    ) {
      throw new Error(
        `SCRFD stride ${stride} tensor shape mismatch: expected ${expectedAnchors} anchors, got scores=${scores.length}, bboxes=${bboxes.length}, kpss=${kpss.length}`
      );
    }

    const n = scores.length;
    for (let i = 0; i < n; i++) {
      const score = scores[i];
      if (!Number.isFinite(score) || score < scoreThresh) continue;

      const cx = centers[i * 2];
      const cy = centers[i * 2 + 1];

      const bBase = i * 4;
      const x1 = (cx - bboxes[bBase] * stride) / scale;
      const y1 = (cy - bboxes[bBase + 1] * stride) / scale;
      const x2 = (cx + bboxes[bBase + 2] * stride) / scale;
      const y2 = (cy + bboxes[bBase + 3] * stride) / scale;

      const kBase = i * 10;
      const kps: Point2D[] = [];
      for (let k = 0; k < 5; k++) {
        kps.push([
          (cx + kpss[kBase + k * 2] * stride) / scale,
          (cy + kpss[kBase + k * 2 + 1] * stride) / scale,
        ]);
      }

      rawFaces.push({
        bbox: [x1, y1, x2, y2],
        score,
        kps,
      });
    }
  }

  const maxW = imgWidth !== undefined ? imgWidth : Infinity;
  const maxH = imgHeight !== undefined ? imgHeight : Infinity;

  return nms(rawFaces, nmsThresh)
    .map((f): DetectedFace => {
      const cx1 = Math.max(0, Math.min(maxW, f.bbox[0]));
      const cy1 = Math.max(0, Math.min(maxH, f.bbox[1]));
      const cx2 = Math.max(cx1, Math.min(maxW, f.bbox[2]));
      const cy2 = Math.max(cy1, Math.min(maxH, f.bbox[3]));
      return {
        ...f,
        bbox: [cx1, cy1, cx2, cy2],
      };
    })
    .filter((f) => {
      const w = f.bbox[2] - f.bbox[0];
      const h = f.bbox[3] - f.bbox[1];
      return Math.min(w, h) >= minFaceSize;
    });
}
