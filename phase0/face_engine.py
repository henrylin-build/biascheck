"""Pure ONNX face detection (SCRFD), 5-point Umeyama alignment, ArcFace embedding,
and closed-set gallery matching (centroid, multi-prototype, top-k, Hungarian).

Designed with zero InsightFace runtime dependency so the exact preprocessing and
matching math can be ported 1:1 to TypeScript / ONNX Runtime Web later.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment

# Official InsightFace ArcFace 112x112 5-point reference landmarks
# Order: left eye, right eye, nose tip, left mouth corner, right mouth corner
ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class DetectedFace:
    bbox: np.ndarray  # shape (4,) -> [x1, y1, x2, y2] in original image pixels
    score: float
    kps: np.ndarray  # shape (5, 2) -> 5 landmarks in original image pixels

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> Tuple[float, float]:
        return (
            float((self.bbox[0] + self.bbox[2]) * 0.5),
            float((self.bbox[1] + self.bbox[3]) * 0.5),
        )


def umeyama_similarity_matrix(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Exact 2D similarity transform (scale, rotation, translation) via Umeyama SVD.

    Matches skimage.transform.SimilarityTransform.estimate(src, dst) used by InsightFace,
    is fully deterministic, and ports cleanly to JS/TS.
    Returns a 2x3 float32 affine matrix for cv2.warpAffine.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    num = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    A = (dst_demean.T @ src_demean) / num
    d = np.ones((2,), dtype=np.float64)
    if np.linalg.det(A) < 0:
        d[1] = -1.0

    U, S, Vt = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    elif rank == 1:
        if np.linalg.det(U) * np.linalg.det(Vt) > 0:
            R = U @ Vt
        else:
            s = d[1]
            d[1] = -1.0
            R = U @ np.diag(d) @ Vt
            d[1] = s
    else:
        R = U @ np.diag(d) @ Vt

    var_src = np.sum(src_demean ** 2) / num
    scale = 1.0 / var_src * (S @ d) if var_src > 1e-12 else 1.0
    t = dst_mean - scale * (R @ src_mean)

    M = np.zeros((2, 3), dtype=np.float32)
    M[:, :2] = (scale * R).astype(np.float32)
    M[:, 2] = t.astype(np.float32)
    return M


def align_face(img_bgr: np.ndarray, kps: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Align face to 112x112 BGR crop using 5-point similarity transform."""
    dst = ARCFACE_DST_112 * (image_size / 112.0)
    M = umeyama_similarity_matrix(kps, dst)
    return cv2.warpAffine(
        img_bgr,
        M,
        (image_size, image_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )


def estimate_frontal_score(kps: np.ndarray) -> float:
    """Heuristic [0, 1] frontalness score from 5 landmarks (1.0 = dead-on frontal)."""
    le, re, nose, lm, rm = kps
    eye_dist = float(np.linalg.norm(re - le))
    if eye_dist < 1e-3:
        return 0.0
    eye_mid_x = 0.5 * (le[0] + re[0])
    # Horizontal nose offset relative to eye midpoint (0 = frontal, >0.5 = strong profile)
    yaw_offset = abs(nose[0] - eye_mid_x) / eye_dist
    # Eye horizontal tilt
    roll_ratio = abs(re[1] - le[1]) / eye_dist
    # Ensure nose is horizontally between eyes (or close)
    score = max(0.0, 1.0 - 1.5 * yaw_offset - 0.5 * roll_ratio)
    return float(min(1.0, score))


def estimate_sharpness(aligned_bgr: np.ndarray) -> float:
    """Laplacian variance sharpness metric on aligned 112x112 face crop."""
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _nms(dets: np.ndarray, thresh: float) -> List[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDDetector:
    """Pure ONNX SCRFD detector compatible with det_500m.onnx and det_10g.onnx."""

    def __init__(self, model_path: str | Path, input_size: Tuple[int, int] = (640, 640)):
        self.model_path = str(model_path)
        self.input_size = input_size  # (width, height)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            self.model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.strides = [8, 16, 32]
        self.num_anchors = 2
        self._center_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def _get_anchor_centers(self, h: int, w: int, stride: int) -> np.ndarray:
        key = (h, w, stride)
        if key not in self._center_cache:
            centers = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
            centers = (centers * stride).reshape((-1, 2))
            if self.num_anchors > 1:
                centers = np.stack([centers] * self.num_anchors, axis=1).reshape((-1, 2))
            self._center_cache[key] = centers
        return self._center_cache[key]

    def detect(
        self,
        img_bgr: np.ndarray,
        score_thresh: float = 0.45,
        nms_thresh: float = 0.4,
        min_face_size: int = 20,
    ) -> List[DetectedFace]:
        in_w, in_h = self.input_size
        im_h, im_w = img_bgr.shape[:2]
        scale = min(in_h / im_h, in_w / im_w)
        new_w = int(round(im_w * scale))
        new_h = int(round(im_h * scale))

        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        # RGB, (pixel - 127.5) / 128.0, NCHW float32
        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True
        )
        net_outs = self.session.run(self.output_names, {self.input_name: blob})

        fmc = len(self.strides)
        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(self.strides):
            scores = net_outs[idx].reshape(-1)
            bbox_preds = net_outs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = net_outs[idx + fmc * 2].reshape(-1, 10) * stride

            pos_inds = np.where(scores >= score_thresh)[0]
            if pos_inds.size == 0:
                continue

            centers = self._get_anchor_centers(in_h // stride, in_w // stride, stride)
            pos_centers = centers[pos_inds]
            pos_scores = scores[pos_inds]
            pos_bbox_d = bbox_preds[pos_inds]
            pos_kps_d = kps_preds[pos_inds]

            x1 = pos_centers[:, 0] - pos_bbox_d[:, 0]
            y1 = pos_centers[:, 1] - pos_bbox_d[:, 1]
            x2 = pos_centers[:, 0] + pos_bbox_d[:, 2]
            y2 = pos_centers[:, 1] + pos_bbox_d[:, 3]
            bboxes = np.stack([x1, y1, x2, y2], axis=-1)

            kps = np.empty((pos_inds.size, 5, 2), dtype=np.float32)
            for k in range(5):
                kps[:, k, 0] = pos_centers[:, 0] + pos_kps_d[:, 2 * k]
                kps[:, k, 1] = pos_centers[:, 1] + pos_kps_d[:, 2 * k + 1]

            scores_list.append(pos_scores)
            bboxes_list.append(bboxes)
            kpss_list.append(kps)

        if not scores_list:
            return []

        all_scores = np.concatenate(scores_list, axis=0)
        all_bboxes = np.concatenate(bboxes_list, axis=0) / scale
        all_kpss = np.concatenate(kpss_list, axis=0) / scale

        dets = np.hstack([all_bboxes, all_scores[:, None]]).astype(np.float32)
        keep = _nms(dets, nms_thresh)

        faces: List[DetectedFace] = []
        for i in keep:
            box = all_bboxes[i]
            w = float(box[2] - box[0])
            h = float(box[3] - box[1])
            if min(w, h) < min_face_size:
                continue
            faces.append(
                DetectedFace(
                    bbox=box.astype(np.float32),
                    score=float(all_scores[i]),
                    kps=all_kpss[i].astype(np.float32),
                )
            )
        faces.sort(key=lambda f: f.score, reverse=True)
        return faces


class ArcFaceRecognizer:
    """Pure ONNX ArcFace recognizer compatible with w600k_mbf.onnx and w600k_r50.onnx."""

    def __init__(self, model_path: str | Path):
        self.model_path = str(model_path)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            self.model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def get_embedding(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            aligned_bgr_112, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        emb = self.session.run([self.output_name], {self.input_name: blob})[0][0]
        norm = float(np.linalg.norm(emb))
        return (emb / norm).astype(np.float32) if norm > 1e-12 else emb.astype(np.float32)

    def get_embeddings_batch(self, aligned_list: Sequence[np.ndarray]) -> np.ndarray:
        if not aligned_list:
            return np.zeros((0, 512), dtype=np.float32)
        # Note: some ONNX ArcFace models have static output batch=1 shape hint or support dynamic batch;
        # running per-face loop is rock-solid and takes <10ms per face.
        return np.stack([self.get_embedding(img) for img in aligned_list], axis=0)


def spherical_kmeans(
    vectors: np.ndarray, k: int, n_iter: int = 30, seed: int = 42
) -> np.ndarray:
    """Spherical (cosine) K-Means for building multi-prototype member representations."""
    n = vectors.shape[0]
    if n <= k:
        return vectors.copy()

    rng = np.random.default_rng(seed)
    # K-means++ initialization on cosine distance (1 - cos_sim)
    centroids = np.empty((k, vectors.shape[1]), dtype=np.float32)
    first_idx = int(rng.integers(0, n))
    centroids[0] = vectors[first_idx]
    for c in range(1, k):
        sims = vectors @ centroids[:c].T  # (n, c)
        max_sims = sims.max(axis=1)
        dists = np.clip(1.0 - max_sims, 0.0, 2.0) ** 2
        total = float(dists.sum())
        if total < 1e-12:
            centroids[c] = vectors[int(rng.integers(0, n))]
        else:
            probs = dists / total
            centroids[c] = vectors[int(rng.choice(n, p=probs))]

    for _ in range(n_iter):
        sims = vectors @ centroids.T
        labels = np.argmax(sims, axis=1)
        new_centroids = centroids.copy()
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                mean_v = vectors[mask].mean(axis=0)
                norm = float(np.linalg.norm(mean_v))
                if norm > 1e-12:
                    new_centroids[c] = mean_v / norm
        if np.allclose(centroids, new_centroids, atol=1e-5):
            break
        centroids = new_centroids
    return centroids


MatchStrategy = Literal[
    "centroid",
    "kmeans_3_max",
    "kmeans_5_max",
    "all_max",
    "all_top3_mean",
]


class GalleryMatcher:
    """Closed-set group face matcher supporting multiple prototype strategies and Hungarian matching."""

    def __init__(self, member_embeddings: Dict[str, np.ndarray]):
        self.members: List[str] = list(member_embeddings.keys())
        self.raw: Dict[str, np.ndarray] = {}
        self.centroids: Dict[str, np.ndarray] = {}
        self.kmeans_3: Dict[str, np.ndarray] = {}
        self.kmeans_5: Dict[str, np.ndarray] = {}

        for name, embs in member_embeddings.items():
            arr = np.asarray(embs, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.clip(norms, 1e-12, None)
            self.raw[name] = arr

            mean_v = arr.mean(axis=0)
            self.centroids[name] = (mean_v / max(float(np.linalg.norm(mean_v)), 1e-12))[None, :]
            self.kmeans_3[name] = spherical_kmeans(arr, k=3, seed=42)
            self.kmeans_5[name] = spherical_kmeans(arr, k=5, seed=42)

    def similarity_matrix(
        self, query_embs: np.ndarray, strategy: MatchStrategy = "all_top3_mean"
    ) -> np.ndarray:
        """Compute (N_faces, N_members) cosine similarity matrix."""
        if query_embs.ndim == 1:
            query_embs = query_embs[None, :]
        n_faces = query_embs.shape[0]
        n_members = len(self.members)
        sim_mat = np.zeros((n_faces, n_members), dtype=np.float32)

        for j, name in enumerate(self.members):
            if strategy == "centroid":
                sims = query_embs @ self.centroids[name].T
                sim_mat[:, j] = sims[:, 0]
            elif strategy == "kmeans_3_max":
                sims = query_embs @ self.kmeans_3[name].T
                sim_mat[:, j] = sims.max(axis=1)
            elif strategy == "kmeans_5_max":
                sims = query_embs @ self.kmeans_5[name].T
                sim_mat[:, j] = sims.max(axis=1)
            elif strategy == "all_max":
                sims = query_embs @ self.raw[name].T
                sim_mat[:, j] = sims.max(axis=1)
            elif strategy == "all_top3_mean":
                sims = query_embs @ self.raw[name].T
                k = min(3, sims.shape[1])
                top_k = np.sort(sims, axis=1)[:, -k:]
                sim_mat[:, j] = top_k.mean(axis=1)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
        return sim_mat

    def match_single(
        self, query_emb: np.ndarray, strategy: MatchStrategy = "all_top3_mean"
    ) -> Tuple[str, float, Dict[str, float]]:
        sims = self.similarity_matrix(query_emb[None, :], strategy=strategy)[0]
        best_idx = int(np.argmax(sims))
        scores_dict = {self.members[i]: float(sims[i]) for i in range(len(self.members))}
        return self.members[best_idx], float(sims[best_idx]), scores_dict

    def match_group_hungarian(
        self,
        query_embs: np.ndarray,
        strategy: MatchStrategy = "all_top3_mean",
        threshold: float = 0.30,
    ) -> List[Tuple[Optional[str], float, Dict[str, float]]]:
        """1-to-1 optimal assignment with dummy 'unknown' columns at `threshold`.

        Returns a list of length N_faces: (assigned_member_or_None, assigned_score, all_member_scores).
        """
        n_faces = query_embs.shape[0]
        if n_faces == 0:
            return []
        sim_mat = self.similarity_matrix(query_embs, strategy=strategy)
        n_members = len(self.members)

        # Augment with N dummy 'unknown' columns with constant utility = threshold
        dummy = np.full((n_faces, n_faces), fill_value=threshold, dtype=np.float32)
        aug = np.hstack([sim_mat, dummy])
        row_ind, col_ind = linear_sum_assignment(-aug)

        results: List[Tuple[Optional[str], float, Dict[str, float]]] = [
            (None, 0.0, {}) for _ in range(n_faces)
        ]
        for r, c in zip(row_ind, col_ind):
            all_scores = {self.members[m]: float(sim_mat[r, m]) for m in range(n_members)}
            if c < n_members and sim_mat[r, c] >= threshold:
                results[r] = (self.members[c], float(sim_mat[r, c]), all_scores)
            else:
                best_m = int(np.argmax(sim_mat[r]))
                results[r] = (None, float(sim_mat[r, best_m]), all_scores)
        return results
