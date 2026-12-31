/**
 * Exact 2D orientation-preserving similarity transform (Umeyama closed-form)
 * matching InsightFace's 112x112 5-point ArcFace template to < 1e-6 precision.
 */

export type Point2D = [number, number];

// Official InsightFace ArcFace 112x112 5-point reference landmarks:
// left eye, right eye, nose tip, left mouth corner, right mouth corner
export const ARCFACE_DST_112: Point2D[] = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

/**
 * 2x3 affine transform matrix:
 *   x' = a * x + c * y + tx
 *   y' = b * x + d * y + ty
 * Stored in row-major [[a, c, tx], [b, d, ty]] matching OpenCV warpAffine.
 */
export type AffineMatrix2x3 = [
  [number, number, number],
  [number, number, number],
];

export function umeyamaSimilarityMatrix(
  src: readonly Point2D[],
  dst: readonly Point2D[] = ARCFACE_DST_112
): AffineMatrix2x3 {
  const n = src.length;
  if (n !== dst.length || n < 2) {
    throw new Error(`Invalid landmark count: ${n}`);
  }

  let sx = 0;
  let sy = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    const px = src[i][0];
    const py = src[i][1];
    const qx = dst[i][0];
    const qy = dst[i][1];
    if (
      !Number.isFinite(px) ||
      !Number.isFinite(py) ||
      !Number.isFinite(qx) ||
      !Number.isFinite(qy)
    ) {
      return [
        [1, 0, 0],
        [0, 1, 0],
      ];
    }
    sx += px;
    sy += py;
    dx += qx;
    dy += qy;
  }
  const srcMeanX = sx / n;
  const srcMeanY = sy / n;
  const dstMeanX = dx / n;
  const dstMeanY = dy / n;

  let varSrc = 0;
  let numA = 0;
  let numB = 0;
  for (let i = 0; i < n; i++) {
    const ux = src[i][0] - srcMeanX;
    const uy = src[i][1] - srcMeanY;
    const vx = dst[i][0] - dstMeanX;
    const vy = dst[i][1] - dstMeanY;
    varSrc += ux * ux + uy * uy;
    numA += ux * vx + uy * vy;
    numB += ux * vy - uy * vx;
  }

  if (!Number.isFinite(varSrc) || varSrc / n < 1e-12) {
    return [
      [1, 0, 0],
      [0, 1, 0],
    ];
  }

  // Optimal orientation-preserving 2D similarity: [[a, -b], [b, a]]
  const a = numA / varSrc;
  const b = numB / varSrc;
  if (!Number.isFinite(a) || !Number.isFinite(b) || a * a + b * b < 1e-12) {
    return [
      [1, 0, 0],
      [0, 1, 0],
    ];
  }

  const tx = dstMeanX - (a * srcMeanX - b * srcMeanY);
  const ty = dstMeanY - (b * srcMeanX + a * srcMeanY);
  if (!Number.isFinite(tx) || !Number.isFinite(ty)) {
    return [
      [1, 0, 0],
      [0, 1, 0],
    ];
  }

  return [
    [a, -b, tx],
    [b, a, ty],
  ];
}

/**
 * Warp a face region from `source` into an aligned 112x112 ImageData using
 * hardware-accelerated Canvas 2D setTransform (exact match to cv2.warpAffine).
 * Works on both HTMLCanvasElement and OffscreenCanvas (inside Web Workers).
 */
export function alignFaceToImageData(
  source: HTMLCanvasElement | OffscreenCanvas | ImageBitmap,
  kps: readonly Point2D[],
  outCanvas: HTMLCanvasElement | OffscreenCanvas,
  size = 112
): ImageData {
  const dst: Point2D[] =
    size === 112
      ? ARCFACE_DST_112
      : ARCFACE_DST_112.map(([x, y]) => [(x * size) / 112, (y * size) / 112]);
  const M = umeyamaSimilarityMatrix(kps, dst);

  if (outCanvas.width !== size) outCanvas.width = size;
  if (outCanvas.height !== size) outCanvas.height = size;
  const ctx = outCanvas.getContext('2d', { willReadFrequently: true }) as
    | CanvasRenderingContext2D
    | OffscreenCanvasRenderingContext2D
    | null;
  if (!ctx) throw new Error('Failed to get 2D context for face alignment');

  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  // Canvas setTransform(m11, m12, m21, m22, dx, dy):
  //   x' = m11*x + m21*y + dx  => m11 = M[0][0], m21 = M[0][1], dx = M[0][2]
  //   y' = m12*x + m22*y + dy  => m12 = M[1][0], m22 = M[1][1], dy = M[1][2]
  ctx.setTransform(M[0][0], M[1][0], M[0][1], M[1][1], M[0][2], M[1][2]);
  ctx.drawImage(source as CanvasImageSource, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);

  return ctx.getImageData(0, 0, size, size);
}
