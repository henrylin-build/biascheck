"""Extract clean reference frames (Era A), cross-era solo test frames (Era B),
and multi-face group frames (Interview / Full Cam / MV) from downloaded videos.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from face_engine import (
    DetectedFace,
    SCRFDDetector,
    align_face,
    estimate_frontal_score,
    estimate_sharpness,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VIDEOS_DIR = DATA_DIR / "videos"
FRAMES_DIR = DATA_DIR / "frames"
MANIFEST_PATH = DATA_DIR / "dataset_manifest.json"
DET_CURATOR_PATH = BASE_DIR / "models" / "buffalo_l" / "det_10g.onnx"


def find_video_file(video_id: str) -> Path:
    matches = list(VIDEOS_DIR.glob(f"{video_id}.*"))
    if not matches:
        raise FileNotFoundError(f"Video file for ID '{video_id}' not found in {VIDEOS_DIR}")
    return matches[0]


def iter_sampled_frames(video_path: Path, interval_sec: float, margin_sec: float = 8.0):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps

    start_sec = min(margin_sec, duration * 0.1)
    end_sec = max(start_sec + 1.0, duration - margin_sec)
    t = start_sec
    while t < end_sec:
        frame_idx = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            yield t, frame
        t += interval_sec
    cap.release()


def primary_solo_face(
    faces: List[DetectedFace], img_w: int, dominance_ratio: float = 2.2
) -> DetectedFace | None:
    """Return the sole dominant centered face in a solo fancam, or None if ambiguous."""
    if not faces:
        return None
    by_area = sorted(faces, key=lambda f: f.area, reverse=True)
    main = by_area[0]
    if len(by_area) >= 2 and main.area < dominance_ratio * by_area[1].area:
        return None
    cx, _ = main.center
    # Must be reasonably within horizontal middle 80% of the frame
    if cx < 0.10 * img_w or cx > 0.90 * img_w:
        return None
    return main


def select_diverse_indices(total: int, target_k: int) -> List[int]:
    if total <= target_k:
        return list(range(total))
    return sorted(set(int(round(i)) for i in np.linspace(0, total - 1, target_k)))


def extract_solo_ref_frames(
    detector: SCRFDDetector,
    member: str,
    video_ids: List[str],
    per_video_target: int = 15,
) -> List[dict]:
    out_dir = FRAMES_DIR / "ref" / member
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    for vid in video_ids:
        vpath = find_video_file(vid)
        candidates = []
        for ts, frame in iter_sampled_frames(vpath, interval_sec=1.5, margin_sec=8.0):
            h, w = frame.shape[:2]
            faces = detector.detect(frame, score_thresh=0.55, min_face_size=60)
            main = primary_solo_face(faces, w, dominance_ratio=2.5)
            if main is None:
                continue
            aligned = align_face(frame, main.kps, 112)
            sharp = estimate_sharpness(aligned)
            frontal = estimate_frontal_score(main.kps)
            # Filter out heavily blurred or extreme profile frames for reference gallery
            if sharp < 35.0 or frontal < 0.35 or min(main.width, main.height) < 70:
                continue
            candidates.append((ts, frame, main, sharp, frontal))

        if not candidates:
            print(f"  [WARN] No clean ref frames for {member} in {vid}")
            continue

        # Sort by time, divide into bins, and pick sharpest in each bin for temporal/pose diversity
        n_bins = min(per_video_target, len(candidates))
        bins = np.array_split(np.arange(len(candidates)), n_bins)
        chosen = []
        for b in bins:
            if len(b) == 0:
                continue
            best_i = max(b, key=lambda idx: candidates[idx][3] * (0.5 + 0.5 * candidates[idx][4]))
            chosen.append(candidates[int(best_i)])

        for ts, frame, main, sharp, frontal in chosen:
            fname = f"{vid}_{int(ts*10):04d}.jpg"
            fpath = out_dir / fname
            cv2.imwrite(str(fpath), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            records.append(
                {
                    "member": member,
                    "video_id": vid,
                    "timestamp": round(ts, 2),
                    "path": str(fpath.relative_to(DATA_DIR)),
                    "face_px": int(round(min(main.width, main.height))),
                    "sharpness": round(sharp, 1),
                    "frontal": round(frontal, 2),
                }
            )
    return records


def extract_solo_test_frames(
    detector: SCRFDDetector,
    member: str,
    video_id: str,
    target_count: int = 30,
) -> List[dict]:
    """Extract realistic cross-era test frames (without cherry-picking only easy frontal shots)."""
    out_dir = FRAMES_DIR / "test_solo" / member
    out_dir.mkdir(parents=True, exist_ok=True)
    vpath = find_video_file(video_id)

    candidates = []
    for ts, frame in iter_sampled_frames(vpath, interval_sec=1.5, margin_sec=8.0):
        h, w = frame.shape[:2]
        faces = detector.detect(frame, score_thresh=0.45, min_face_size=40)
        main = primary_solo_face(faces, w, dominance_ratio=2.2)
        if main is None:
            continue
        aligned = align_face(frame, main.kps, 112)
        sharp = estimate_sharpness(aligned)
        frontal = estimate_frontal_score(main.kps)
        # Only reject completely unreadable blur; keep side profiles & expressions!
        if sharp < 15.0:
            continue
        candidates.append((ts, frame, main, sharp, frontal))

    chosen_idxs = select_diverse_indices(len(candidates), target_count)
    records = []
    for idx in chosen_idxs:
        ts, frame, main, sharp, frontal = candidates[idx]
        fname = f"{video_id}_{int(ts*10):04d}.jpg"
        fpath = out_dir / fname
        cv2.imwrite(str(fpath), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        records.append(
            {
                "member": member,
                "video_id": video_id,
                "timestamp": round(ts, 2),
                "path": str(fpath.relative_to(DATA_DIR)),
                "face_px": int(round(min(main.width, main.height))),
                "sharpness": round(sharp, 1),
                "frontal": round(frontal, 2),
            }
        )
    return records


def extract_group_frames(
    detector: SCRFDDetector,
    tier_name: str,
    video_id: str,
    target_count: int = 8,
    min_faces: int = 3,
) -> List[dict]:
    """Extract multi-face group frames across time for visual benchmark."""
    out_dir = FRAMES_DIR / "test_group" / tier_name
    out_dir.mkdir(parents=True, exist_ok=True)
    vpath = find_video_file(video_id)

    candidates = []
    for ts, frame in iter_sampled_frames(vpath, interval_sec=3.0, margin_sec=8.0):
        faces = detector.detect(frame, score_thresh=0.45, min_face_size=28)
        if len(faces) < min_faces:
            continue
        avg_sharp = float(
            np.mean([estimate_sharpness(align_face(frame, f.kps, 112)) for f in faces])
        )
        min_px = int(round(min(min(f.width, f.height) for f in faces)))
        candidates.append((ts, frame, len(faces), avg_sharp, min_px))

    # Fallback if few frames met min_faces (e.g. fast-cut MV with closeups)
    if len(candidates) < target_count and min_faces > 2:
        for ts, frame in iter_sampled_frames(vpath, interval_sec=2.5, margin_sec=8.0):
            faces = detector.detect(frame, score_thresh=0.45, min_face_size=28)
            if len(faces) < 2:
                continue
            avg_sharp = float(
                np.mean([estimate_sharpness(align_face(frame, f.kps, 112)) for f in faces])
            )
            min_px = int(round(min(min(f.width, f.height) for f in faces)))
            candidates.append((ts, frame, len(faces), avg_sharp, min_px))
        # Deduplicate by timestamp
        seen = set()
        dedup = []
        for c in sorted(candidates, key=lambda x: x[0]):
            if round(c[0], 1) not in seen:
                seen.add(round(c[0], 1))
                dedup.append(c)
        candidates = dedup

    # Pick spread across time, preferring more faces & higher sharpness within each temporal bin
    n_bins = min(target_count, len(candidates))
    bins = np.array_split(np.arange(len(candidates)), n_bins) if n_bins > 0 else []
    records = []
    for b in bins:
        if len(b) == 0:
            continue
        best_i = max(
            b,
            key=lambda idx: (
                min(candidates[idx][2], 5) * 100.0 + min(candidates[idx][3], 250.0)
            ),
        )
        ts, frame, n_faces, avg_sharp, min_px = candidates[int(best_i)]
        fname = f"{tier_name}_{video_id}_{int(ts*10):04d}.jpg"
        fpath = out_dir / fname
        cv2.imwrite(str(fpath), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        records.append(
            {
                "tier": tier_name,
                "video_id": video_id,
                "timestamp": round(ts, 2),
                "path": str(fpath.relative_to(DATA_DIR)),
                "detected_faces_curator": n_faces,
                "min_face_px": min_px,
                "avg_sharpness": round(avg_sharp, 1),
            }
        )
    return records


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    detector = SCRFDDetector(DET_CURATOR_PATH, input_size=(640, 640))

    index: Dict[str, object] = {"ref": {}, "test_solo": {}, "test_group": {}}

    print("=== Extracting Era A Reference Frames ===")
    for member, vids in manifest["ref_era"].items():
        recs = extract_solo_ref_frames(detector, member, vids, per_video_target=15)
        index["ref"][member] = recs
        print(f"  {member:7s}: {len(recs)} frames from {vids}")

    print("\n=== Extracting Era B Cross-Era Solo Test Frames ===")
    for member, vid in manifest["test_era"].items():
        recs = extract_solo_test_frames(detector, member, vid, target_count=30)
        index["test_solo"][member] = recs
        print(f"  {member:7s}: {len(recs)} frames from {vid}")

    print("\n=== Extracting Track B Multi-Face Group Frames ===")
    for tier, info in manifest["group_videos"].items():
        recs = extract_group_frames(
            detector,
            tier,
            info["id"],
            target_count=info.get("target_frames", 8),
            min_faces=info.get("min_faces", 3),
        )
        index["test_group"][tier] = recs
        print(f"  {tier:24s}: {len(recs)} frames from {info['id']}")

    out_index = DATA_DIR / "frames_index.json"
    out_index.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved frame index -> {out_index}")


if __name__ == "__main__":
    main()
