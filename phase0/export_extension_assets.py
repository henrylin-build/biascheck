"""Export production self-cleaned centroid galleries (HD r50 + Lite mbf),
group registry metadata, PNG extension icons, and Python-to-TS parity fixtures.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image, ImageDraw

from face_engine import (
    ARCFACE_DST_112,
    ArcFaceRecognizer,
    GalleryMatcher,
    SCRFDDetector,
    align_face,
    umeyama_similarity_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
PHASE0 = ROOT / "phase0"
DATA_DIR = PHASE0 / "data"
MODELS_DIR = PHASE0 / "models"
EXT_PUBLIC = ROOT / "extension" / "public"

MEMBERS = ["YUNAH", "MINJU", "MOKA", "WONHEE", "IROHA"]

MEMBER_META = {
    "YUNAH": {
        "stageName": "YUNAH",
        "koreanName": "윤아",
        "birthYear": 2004,
        "nationality": "KR",
        "color": "#4F8EF7",
    },
    "MINJU": {
        "stageName": "MINJU",
        "koreanName": "민주",
        "birthYear": 2004,
        "nationality": "KR",
        "color": "#EC6CB9",
    },
    "MOKA": {
        "stageName": "MOKA",
        "koreanName": "모카",
        "birthYear": 2004,
        "nationality": "JP",
        "color": "#2ECC71",
    },
    "WONHEE": {
        "stageName": "WONHEE",
        "koreanName": "원희",
        "birthYear": 2007,
        "nationality": "KR",
        "color": "#F5B041",
    },
    "IROHA": {
        "stageName": "IROHA",
        "koreanName": "이로하",
        "birthYear": 2008,
        "nationality": "JP",
        "color": "#5BC0EB",
    },
}


def build_clean_centroids(
    index: dict, det_path: Path, rec_path: Path
) -> Dict[str, List[float]]:
    det = SCRFDDetector(det_path)
    rec = ArcFaceRecognizer(rec_path)

    raw_ref: Dict[str, np.ndarray] = {}
    for m in MEMBERS:
        embs = []
        for r in index["ref"][m]:
            img = cv2.imread(str(DATA_DIR / r["path"]))
            if img is None:
                continue
            faces = det.detect(img, score_thresh=0.45, min_face_size=40)
            if not faces:
                continue
            main = max(
                faces,
                key=lambda f: f.area * (1.0 - 0.3 * abs(f.center[0] / img.shape[1] - 0.5)),
            )
            embs.append(rec.get_embedding(align_face(img, main.kps, 112)))
        raw_ref[m] = np.stack(embs, axis=0)

    init_c = {m: v.mean(axis=0) / np.linalg.norm(v.mean(axis=0)) for m, v in raw_ref.items()}
    centroids: Dict[str, List[float]] = {}
    for m in MEMBERS:
        embs = raw_ref[m]
        own = embs @ init_c[m]
        other = np.max(np.stack([embs @ init_c[o] for o in MEMBERS if o != m], axis=1), axis=1)
        keep = (own >= 0.50) & (own > other + 0.05)
        kept = embs[keep] if keep.sum() >= 3 else embs
        mean_v = kept.mean(axis=0)
        mean_v = mean_v / np.linalg.norm(mean_v)
        centroids[m] = [round(float(x), 6) for x in mean_v]
        print(f"  [{rec_path.stem}] {m:7s}: kept {len(kept):2d}/{len(embs):2d} clean refs")
    return centroids


def generate_icons(icons_dir: Path):
    icons_dir.mkdir(parents=True, exist_ok=True)
    for size in (16, 48, 128):
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        # Sleek dark rounded badge with pink-violet gradient feel + face-frame brackets
        pad = max(1, size // 16)
        r = max(3, size // 4)
        draw.rounded_rectangle(
            [pad, pad, size - pad - 1, size - pad - 1],
            radius=r,
            fill=(24, 24, 38, 255),
            outline=(236, 108, 185, 255),
            width=max(1, size // 18),
        )
        # Inner viewfinder corners (cyan/pink accent)
        m = int(size * 0.24)
        L = max(3, int(size * 0.18))
        lw = max(1, size // 16)
        c1 = (91, 192, 235, 255)
        c2 = (236, 108, 185, 255)
        # Top-left
        draw.line([(m, m + L), (m, m), (m + L, m)], fill=c1, width=lw)
        # Top-right
        draw.line([(size - m - L, m), (size - m, m), (size - m, m + L)], fill=c2, width=lw)
        # Bottom-left
        draw.line([(m, size - m - L), (m, size - m), (m + L, size - m)], fill=c2, width=lw)
        # Bottom-right
        draw.line([(size - m - L, size - m), (size - m, size - m), (size - m, size - m - L)], fill=c1, width=lw)
        # Center sparkle dot
        cr = max(2, int(size * 0.12))
        cx = cy = size // 2
        draw.ellipse([cx - cr, cy - cr, cx + cr, cy + cr], fill=(255, 255, 255, 255))
        img.save(icons_dir / f"icon{size}.png")
    print(f"Generated icons in {icons_dir}")


def export_parity_fixtures(r50_centroids: Dict[str, List[float]]):
    # 1. Umeyama fixture
    src_kps = np.array(
        [
            [215.4, 180.2],
            [291.8, 192.6],
            [248.1, 231.5],
            [212.3, 271.9],
            [274.5, 281.4],
        ],
        dtype=np.float32,
    )
    M = umeyama_similarity_matrix(src_kps, ARCFACE_DST_112)

    # 2. Hungarian fixture (including below-threshold distractor & near-tie conflict)
    sim_matrix = np.array(
        [
            [0.62, 0.21, 0.15, 0.10, 0.18],  # Face 0 -> YUNAH
            [0.58, 0.55, 0.12, 0.11, 0.14],  # Face 1 -> MINJU (forced by Hungarian!)
            [0.24, 0.22, 0.19, 0.25, 0.20],  # Face 2 -> UNKNOWN (< 0.30)
            [0.10, 0.12, 0.49, 0.20, 0.15],  # Face 3 -> MOKA
        ],
        dtype=np.float32,
    )
    from scipy.optimize import linear_sum_assignment

    th = 0.30
    dummy = np.full((4, 4), th, dtype=np.float32)
    rows, cols = linear_sum_assignment(-np.hstack([sim_matrix, dummy]))
    expected_assign = [None] * 4
    for r, c in zip(rows, cols):
        if c < 5 and sim_matrix[r, c] >= th:
            expected_assign[r] = MEMBERS[c]

    # 3. Real group frame detection + recognition fixture (Magnetic 5-person frame)
    test_img_path = DATA_DIR / "frames" / "test_group" / "tier2_fullcam_magnetic" / "tier2_fullcam_magnetic_gCdNHUYP1iE_0230.jpg"
    img = cv2.imread(str(test_img_path))
    det = SCRFDDetector(MODELS_DIR / "quantized" / "det_10g_int8_qdq.onnx")
    rec = ArcFaceRecognizer(MODELS_DIR / "quantized" / "w600k_r50_int8_qdq.onnx")
    faces = det.detect(img, score_thresh=0.42, min_face_size=24)
    embs = np.stack([rec.get_embedding(align_face(img, f.kps, 112)) for f in faces], axis=0)
    matcher = GalleryMatcher({m: np.array([v], dtype=np.float32) for m, v in r50_centroids.items()})
    hung = matcher.match_group_hungarian(embs, strategy="centroid", threshold=0.30)

    fixture = {
        "umeyama": {
            "src": src_kps.tolist(),
            "dst": ARCFACE_DST_112.tolist(),
            "matrix": M.tolist(),
        },
        "hungarian": {
            "members": MEMBERS,
            "threshold": th,
            "sim_matrix": sim_matrix.tolist(),
            "expected": expected_assign,
        },
        "real_group_frame": {
            "width": img.shape[1],
            "height": img.shape[0],
            "faces": [
                {
                    "bbox": f.bbox.tolist(),
                    "score": round(f.score, 4),
                    "member": h[0],
                    "sim": round(h[1], 4),
                }
                for f, h in zip(faces, hung)
            ],
        },
    }
    out_p = PHASE0 / "outputs" / "ts_parity_fixtures.json"
    out_p.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
    print(f"Exported parity fixtures -> {out_p}")


def main():
    index = json.loads((DATA_DIR / "frames_index.json").read_text(encoding="utf-8"))

    galleries_dir = EXT_PUBLIC / "galleries"
    galleries_dir.mkdir(parents=True, exist_ok=True)
    models_out = EXT_PUBLIC / "models"
    models_out.mkdir(parents=True, exist_ok=True)

    print("=== Building Clean Centroid Galleries ===")
    r50_centroids = build_clean_centroids(
        index, MODELS_DIR / "buffalo_l" / "det_10g.onnx", MODELS_DIR / "buffalo_l" / "w600k_r50.onnx"
    )
    mbf_centroids = build_clean_centroids(
        index, MODELS_DIR / "buffalo_sc" / "det_500m.onnx", MODELS_DIR / "buffalo_sc" / "w600k_mbf.onnx"
    )

    for fname, vecs in [("illit_r50.json", r50_centroids), ("illit_mbf.json", mbf_centroids)]:
        payload = {"groupId": "illit", "dim": 512, "members": vecs}
        out_f = galleries_dir / fname
        out_f.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        print(f"  Saved {out_f.name}: {out_f.stat().st_size / 1024:.1f} KB")

    groups_registry = {
        "version": 1,
        "groups": [
            {
                "id": "illit",
                "displayName": "ILLIT",
                "koreanName": "아일릿",
                "keywords": [
                    "illit",
                    "아일릿",
                    "アイリット",
                    "magnetic",
                    "cherish (my love)",
                    "lucky girl syndrome",
                    "tick-tack",
                    "midnight fiction",
                    "iykyk",
                    "do the dance",
                ],
                "galleries": {
                    "hd": "galleries/illit_r50.json",
                    "lite": "galleries/illit_mbf.json",
                },
                "members": [MEMBER_META[m] for m in MEMBERS],
            }
        ],
    }
    (galleries_dir / "groups.json").write_text(
        json.dumps(groups_registry, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== Copying ONNX Models for Local Extension Bundle ===")
    model_copies = [
        (MODELS_DIR / "buffalo_sc" / "det_500m.onnx", models_out / "det_500m.onnx"),
        (MODELS_DIR / "buffalo_sc" / "w600k_mbf.onnx", models_out / "w600k_mbf.onnx"),
        (MODELS_DIR / "quantized" / "det_10g_int8_qdq.onnx", models_out / "det_10g_int8_qdq.onnx"),
        (MODELS_DIR / "quantized" / "w600k_r50_int8_qdq.onnx", models_out / "w600k_r50_int8_qdq.onnx"),
    ]
    for src, dst in model_copies:
        shutil.copy2(src, dst)
        print(f"  Copied {dst.name} ({dst.stat().st_size / (1024*1024):.1f} MB)")

    generate_icons(EXT_PUBLIC / "icons")
    export_parity_fixtures(r50_centroids)


if __name__ == "__main__":
    main()
