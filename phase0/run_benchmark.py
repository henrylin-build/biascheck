"""Phase 0 Accuracy Benchmark for BiasCheck (ILLIT).

Evaluates:
  - 4 ONNX model pairs: (det_500m | det_10g) x (w600k_mbf | w600k_r50)
  - 5 gallery matching strategies: centroid, kmeans_3_max, kmeans_5_max, all_max, all_top3_mean
  - Track A: Automated zero-leakage cross-era solo benchmark (150 frames across 5 members)
    with confusion matrix, threshold sweep, margin analysis, and failure-case contact sheet.
  - Track B: Real multi-face group benchmark (Interview / Magnetic FullCam / Cherish FullCam / Cherish MV)
    comparing greedy vs Hungarian dedup and generating side-by-side visual comparisons.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from face_engine import (
    ArcFaceRecognizer,
    DetectedFace,
    GalleryMatcher,
    MatchStrategy,
    SCRFDDetector,
    align_face,
    estimate_frontal_score,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
INDEX_PATH = DATA_DIR / "frames_index.json"

MEMBERS = ["YUNAH", "MINJU", "MOKA", "WONHEE", "IROHA"]
STRATEGIES: List[MatchStrategy] = [
    "centroid",
    "kmeans_3_max",
    "kmeans_5_max",
    "all_max",
    "all_top3_mean",
]

MODEL_CONFIGS = {
    "sc_mbf": (
        BASE_DIR / "models" / "buffalo_sc" / "det_500m.onnx",
        BASE_DIR / "models" / "buffalo_sc" / "w600k_mbf.onnx",
        "det_500m + w600k_mbf (15.4MB)",
    ),
    "l_mbf": (
        BASE_DIR / "models" / "buffalo_l" / "det_10g.onnx",
        BASE_DIR / "models" / "buffalo_sc" / "w600k_mbf.onnx",
        "det_10g  + w600k_mbf (29.0MB)",
    ),
    "sc_r50": (
        BASE_DIR / "models" / "buffalo_sc" / "det_500m.onnx",
        BASE_DIR / "models" / "buffalo_l" / "w600k_r50.onnx",
        "det_500m + w600k_r50 (168MB FP32)",
    ),
    "l_r50": (
        BASE_DIR / "models" / "buffalo_l" / "det_10g.onnx",
        BASE_DIR / "models" / "buffalo_l" / "w600k_r50.onnx",
        "det_10g  + w600k_r50 (182MB FP32)",
    ),
}

MEMBER_COLORS = {
    "YUNAH": (66, 133, 244),    # Blue (BGR)
    "MINJU": (180, 105, 255),   # Pink
    "MOKA": (0, 200, 120),      # Green
    "WONHEE": (0, 190, 255),    # Amber/Yellow
    "IROHA": (235, 130, 80),    # Sky/Cyan-Blue
    None: (140, 140, 140),      # Gray (Unknown)
}


def pick_primary_face(faces: List[DetectedFace], img_w: int) -> DetectedFace | None:
    if not faces:
        return None
    # Prefer largest face near horizontal center
    return max(faces, key=lambda f: f.area * (1.0 - 0.3 * abs(f.center[0] / img_w - 0.5)))


def build_gallery(
    index: dict, detector: SCRFDDetector, recognizer: ArcFaceRecognizer
) -> Tuple[GalleryMatcher, Dict[str, int]]:
    member_embs: Dict[str, np.ndarray] = {}
    counts: Dict[str, int] = {}
    for member in MEMBERS:
        embs = []
        for rec in index["ref"][member]:
            img = cv2.imread(str(DATA_DIR / rec["path"]))
            if img is None:
                continue
            faces = detector.detect(img, score_thresh=0.45, min_face_size=40)
            main = pick_primary_face(faces, img.shape[1])
            if main is None:
                continue
            aligned = align_face(img, main.kps, 112)
            embs.append(recognizer.get_embedding(aligned))
        member_embs[member] = np.stack(embs, axis=0)
        counts[member] = len(embs)
    return GalleryMatcher(member_embs), counts


def save_gallery_json(matcher: GalleryMatcher, out_path: Path):
    payload = {
        "group": "ILLIT",
        "members": {
            m: {
                "centroid": np.round(matcher.centroids[m][0], 5).tolist(),
                "kmeans_5": np.round(matcher.kmeans_5[m], 5).tolist(),
                "all": np.round(matcher.raw[m], 5).tolist(),
            }
            for m in matcher.members
        },
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")


def evaluate_track_a(
    index: dict,
    detector: SCRFDDetector,
    recognizer: ArcFaceRecognizer,
    matcher: GalleryMatcher,
):
    samples = []
    det_times_ms = []
    rec_times_ms = []

    for member in MEMBERS:
        for rec in index["test_solo"][member]:
            img_path = DATA_DIR / rec["path"]
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            t0 = time.perf_counter()
            faces = detector.detect(img, score_thresh=0.40, min_face_size=28)
            t1 = time.perf_counter()
            det_times_ms.append((t1 - t0) * 1000.0)

            main = pick_primary_face(faces, img.shape[1])
            if main is None:
                samples.append(
                    {
                        "gt": member,
                        "detected": False,
                        "path": rec["path"],
                        "face_px": rec["face_px"],
                        "frontal": rec["frontal"],
                    }
                )
                continue

            t2 = time.perf_counter()
            aligned = align_face(img, main.kps, 112)
            emb = recognizer.get_embedding(aligned)
            t3 = time.perf_counter()
            rec_times_ms.append((t3 - t2) * 1000.0)

            samples.append(
                {
                    "gt": member,
                    "detected": True,
                    "path": rec["path"],
                    "face_px": int(round(min(main.width, main.height))),
                    "frontal": round(estimate_frontal_score(main.kps), 2),
                    "emb": emb,
                    "aligned": aligned,
                    "bbox": main.bbox,
                }
            )

    total = len(samples)
    detected_samples = [s for s in samples if s["detected"]]
    det_rate = len(detected_samples) / max(total, 1)

    strategy_results = {}
    for strat in STRATEGIES:
        correct_det = 0
        conf = np.zeros((len(MEMBERS), len(MEMBERS)), dtype=int)
        pos_scores = []
        hard_neg_scores = []
        margins = []
        errors = []
        preds_for_thresh = []

        for s in detected_samples:
            pred, score, all_scores = matcher.match_single(s["emb"], strategy=strat)
            gt_i = MEMBERS.index(s["gt"])
            pr_i = MEMBERS.index(pred)
            conf[gt_i, pr_i] += 1

            gt_score = all_scores[s["gt"]]
            other_scores = [v for k, v in all_scores.items() if k != s["gt"]]
            hard_neg = max(other_scores)
            pos_scores.append(gt_score)
            hard_neg_scores.append(hard_neg)
            margins.append(gt_score - hard_neg)
            preds_for_thresh.append((s["gt"], pred, score))

            if pred == s["gt"]:
                correct_det += 1
            else:
                errors.append(
                    {
                        "gt": s["gt"],
                        "pred": pred,
                        "pred_score": round(score, 3),
                        "gt_score": round(gt_score, 3),
                        "face_px": s["face_px"],
                        "frontal": s["frontal"],
                        "path": s["path"],
                        "aligned": s["aligned"],
                    }
                )

        # Threshold sweep
        thresh_stats = {}
        for th in [0.25, 0.30, 0.35, 0.40, 0.45]:
            accepted = [p for p in preds_for_thresh if p[2] >= th]
            acc_prec = (
                sum(1 for p in accepted if p[0] == p[1]) / len(accepted)
                if accepted
                else 0.0
            )
            cov = len(accepted) / max(len(detected_samples), 1)
            thresh_stats[f"{th:.2f}"] = {
                "precision": round(acc_prec, 4),
                "coverage": round(cov, 4),
            }

        # Pose / size breakdown
        frontal_hi = [
            s
            for s in detected_samples
            if s["frontal"] >= 0.65
        ]
        frontal_lo = [
            s
            for s in detected_samples
            if s["frontal"] < 0.65
        ]

        def acc_subset(sub):
            if not sub:
                return None
            c = sum(1 for s in sub if matcher.match_single(s["emb"], strat)[0] == s["gt"])
            return round(c / len(sub), 4)

        strategy_results[strat] = {
            "acc_on_detected": round(correct_det / max(len(detected_samples), 1), 4),
            "acc_end_to_end": round(correct_det / max(total, 1), 4),
            "mean_pos_sim": round(float(np.mean(pos_scores)), 4),
            "mean_hard_neg_sim": round(float(np.mean(hard_neg_scores)), 4),
            "mean_margin": round(float(np.mean(margins)), 4),
            "acc_frontal_ge_065": acc_subset(frontal_hi),
            "acc_profile_lt_065": acc_subset(frontal_lo),
            "confusion_matrix": conf.tolist(),
            "per_member_acc": {
                MEMBERS[i]: round(int(conf[i, i]) / max(int(conf[i].sum()), 1), 4)
                for i in range(len(MEMBERS))
            },
            "thresholds": thresh_stats,
            "errors": errors,
        }

    return {
        "total_frames": total,
        "detected_frames": len(detected_samples),
        "detection_rate": round(det_rate, 4),
        "mean_det_ms": round(float(np.mean(det_times_ms)), 1),
        "mean_rec_ms": round(float(np.mean(rec_times_ms)), 1),
        "strategies": strategy_results,
    }


def draw_annotations(
    img_bgr: np.ndarray,
    faces: List[DetectedFace],
    assignments: List[Tuple[str | None, float, Dict[str, float]]],
    title: str,
) -> np.ndarray:
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    # Header banner
    cv2.rectangle(canvas, (0, 0), (w, 46), (20, 20, 20), -1)
    cv2.putText(
        canvas, title, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA
    )

    for face, (member, score, _all_scores) in zip(faces, assignments):
        x1, y1, x2, y2 = [int(round(v)) for v in face.bbox]
        color = MEMBER_COLORS.get(member, (140, 140, 140))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)

        face_px = int(round(min(face.width, face.height)))
        if member is None:
            label = f"UNK ({score:.2f}) {face_px}px"
        elif score < 0.40:
            label = f"{member}? ({score:.2f}) {face_px}px"
        else:
            label = f"{member} ({score:.2f}) {face_px}px"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        ly = max(th + 10, y1 - 8)
        cv2.rectangle(canvas, (x1, ly - th - 8), (x1 + tw + 10, ly + 4), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 5, ly - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )
    return canvas


def save_error_contact_sheet(errors: List[dict], out_path: Path, title: str):
    if not errors:
        return
    tile_w, tile_h = 180, 195
    cols = min(6, len(errors))
    rows = int(np.ceil(len(errors) / cols))
    sheet = np.full((rows * tile_h + 44, cols * tile_w, 3), 24, dtype=np.uint8)
    cv2.putText(
        sheet, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA
    )
    for idx, err in enumerate(errors[: cols * rows]):
        r, c = divmod(idx, cols)
        y0 = 44 + r * tile_h
        x0 = c * tile_w
        crop = cv2.resize(err["aligned"], (140, 140), interpolation=cv2.INTER_LINEAR)
        sheet[y0 + 6 : y0 + 146, x0 + 20 : x0 + 160] = crop
        l1 = f"GT:{err['gt']} -> {err['pred']}"
        l2 = f"p:{err['pred_score']:.2f} gt:{err['gt_score']:.2f} {err['face_px']}px"
        cv2.putText(
            sheet, l1, (x0 + 8, y0 + 166), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 130, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            sheet, l2, (x0 + 8, y0 + 185), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1, cv2.LINE_AA
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def run_track_b(
    index: dict,
    pipelines: Dict[str, Tuple[SCRFDDetector, ArcFaceRecognizer, GalleryMatcher]],
    best_strategy: MatchStrategy,
    threshold: float = 0.28,
):
    vis_root = OUTPUTS_DIR / "group_vis"
    vis_root.mkdir(parents=True, exist_ok=True)
    summary = {}

    for tier, records in index["test_group"].items():
        tier_dir = vis_root / tier
        tier_dir.mkdir(parents=True, exist_ok=True)
        tier_stats = {
            k: {
                "frames": 0,
                "total_faces": 0,
                "assigned_faces": 0,
                "greedy_duplicate_frames": 0,
                "mean_assigned_score": [],
                "mean_latency_ms": [],
            }
            for k in pipelines
        }

        for rec in records:
            img = cv2.imread(str(DATA_DIR / rec["path"]))
            if img is None:
                continue

            rendered = {}
            for key, (det, rec_m, matcher) in pipelines.items():
                t0 = time.perf_counter()
                faces = det.detect(img, score_thresh=0.42, min_face_size=24)
                aligned = [align_face(img, f.kps, 112) for f in faces]
                embs = rec_m.get_embeddings_batch(aligned)

                # Check greedy duplicate rate vs Hungarian
                greedy_preds = [
                    matcher.match_single(e, strategy=best_strategy)[0]
                    for e in embs
                    if matcher.match_single(e, strategy=best_strategy)[1] >= threshold
                ]
                has_dup = len(greedy_preds) != len(set(greedy_preds))

                hungarian = matcher.match_group_hungarian(
                    embs, strategy=best_strategy, threshold=threshold
                )
                t1 = time.perf_counter()

                st = tier_stats[key]
                st["frames"] += 1
                st["total_faces"] += len(faces)
                assigned = [h for h in hungarian if h[0] is not None]
                st["assigned_faces"] += len(assigned)
                if has_dup:
                    st["greedy_duplicate_frames"] += 1
                st["mean_assigned_score"].extend([h[1] for h in assigned])
                st["mean_latency_ms"].append((t1 - t0) * 1000.0)

                rendered[key] = draw_annotations(
                    img,
                    faces,
                    hungarian,
                    f"{MODEL_CONFIGS[key][2]} | {best_strategy} | {len(faces)} faces | {(t1-t0)*1000:.0f}ms",
                )

            # Create side-by-side comparison: sc_mbf (left) vs l_r50 (right)
            if "sc_mbf" in rendered and "l_r50" in rendered:
                left = rendered["sc_mbf"]
                right = rendered["l_r50"]
                # Resize each half to width 960 for crisp readable side-by-side JPEG
                scale = 960.0 / left.shape[1]
                new_size = (960, int(round(left.shape[0] * scale)))
                pair = np.hstack(
                    [
                        cv2.resize(left, new_size, interpolation=cv2.INTER_AREA),
                        cv2.resize(right, new_size, interpolation=cv2.INTER_AREA),
                    ]
                )
                out_file = tier_dir / f"{Path(rec['path']).stem}_compare.jpg"
                cv2.imwrite(str(out_file), pair, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # Finalize stats
        summary[tier] = {}
        for key, st in tier_stats.items():
            summary[tier][key] = {
                "frames": st["frames"],
                "total_faces": st["total_faces"],
                "assigned_faces": st["assigned_faces"],
                "greedy_duplicate_frames": st["greedy_duplicate_frames"],
                "mean_assigned_score": round(float(np.mean(st["mean_assigned_score"])), 4)
                if st["mean_assigned_score"]
                else 0.0,
                "mean_latency_ms": round(float(np.mean(st["mean_latency_ms"])), 1)
                if st["mean_latency_ms"]
                else 0.0,
            }
    return summary


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))

    # Cache loaded ONNX sessions to avoid reloading shared models
    det_cache: Dict[Path, SCRFDDetector] = {}
    rec_cache: Dict[Path, ArcFaceRecognizer] = {}
    pipelines: Dict[str, Tuple[SCRFDDetector, ArcFaceRecognizer, GalleryMatcher]] = {}

    full_report: Dict[str, object] = {"track_a": {}, "track_b": {}, "gallery_sizes": {}}

    print("=" * 72)
    print("PHASE 0 BENCHMARK: ILLIT ZERO-LEAKAGE CROSS-ERA EVALUATION")
    print("=" * 72)

    for key, (det_path, rec_path, label) in MODEL_CONFIGS.items():
        print(f"\n>>> Running [{key}] {label}")
        if det_path not in det_cache:
            det_cache[det_path] = SCRFDDetector(det_path, input_size=(640, 640))
        if rec_path not in rec_cache:
            rec_cache[rec_path] = ArcFaceRecognizer(rec_path)

        det = det_cache[det_path]
        rec = rec_cache[rec_path]

        matcher, ref_counts = build_gallery(index, det, rec)
        pipelines[key] = (det, rec, matcher)

        if key in ("sc_mbf", "l_r50"):
            gpath = OUTPUTS_DIR / f"illit_gallery_{key}.json"
            save_gallery_json(matcher, gpath)
            full_report["gallery_sizes"][key] = {
                "ref_counts": ref_counts,
                "json_kb": round(gpath.stat().st_size / 1024.0, 1),
            }

        res = evaluate_track_a(index, det, rec, matcher)

        # Save error contact sheets for best strategy before stripping image arrays
        best_strat_for_model = max(
            STRATEGIES, key=lambda s: res["strategies"][s]["acc_on_detected"]
        )
        if key in ("sc_mbf", "sc_r50", "l_r50"):
            errs = res["strategies"][best_strat_for_model]["errors"]
            save_error_contact_sheet(
                errs,
                OUTPUTS_DIR / "error_cases" / f"errors_{key}_{best_strat_for_model}.jpg",
                f"Errors [{key}] ({best_strat_for_model}) - {len(errs)}/{res['detected_frames']} wrong",
            )

        # Strip numpy images from JSON report
        for s in STRATEGIES:
            for e in res["strategies"][s]["errors"]:
                e.pop("aligned", None)

        full_report["track_a"][key] = res

        print(
            f"  Detection: {res['detected_frames']}/{res['total_frames']} "
            f"({res['detection_rate']*100:.1f}%) | "
            f"Latency: det {res['mean_det_ms']}ms + rec {res['mean_rec_ms']}ms"
        )
        for s in STRATEGIES:
            sr = res["strategies"][s]
            print(
                f"    {s:14s} -> Acc(det): {sr['acc_on_detected']*100:5.1f}% | "
                f"E2E: {sr['acc_end_to_end']*100:5.1f}% | "
                f"Pos: {sr['mean_pos_sim']:.3f} / Neg: {sr['mean_hard_neg_sim']:.3f} "
                f"(Margin: {sr['mean_margin']:+.3f})"
            )

    # Run Track B on group multi-face videos
    print("\n" + "=" * 72)
    print("TRACK B: MULTI-FACE GROUP VIDEOS (HUNGARIAN DEDUP + VISUAL DIFF)")
    print("=" * 72)
    track_b = run_track_b(index, pipelines, best_strategy="all_top3_mean", threshold=0.28)
    full_report["track_b"] = track_b
    for tier, stats in track_b.items():
        print(f"\n  [{tier}]")
        for key, st in stats.items():
            print(
                f"    {key:7s}: faces={st['total_faces']:2d}, assigned={st['assigned_faces']:2d}, "
                f"greedy_dups={st['greedy_duplicate_frames']}/{st['frames']} frames, "
                f"avg_sim={st['mean_assigned_score']:.3f}, latency={st['mean_latency_ms']}ms"
            )

    report_path = OUTPUTS_DIR / "benchmark_report.json"
    report_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full JSON report -> {report_path}")


if __name__ == "__main__":
    main()
