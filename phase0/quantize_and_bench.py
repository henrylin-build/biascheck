"""Quantize det_10g and w600k_r50 to FP16 and Static QDQ INT8, then benchmark
accuracy, download size (raw & gzip), embedding fidelity vs FP32, and
1-thread CPU latency on the Phase 0 ILLIT zero-leakage cross-era benchmark.
"""

from __future__ import annotations

import gzip
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnx
from onnx import version_converter
import onnxruntime as ort

warnings.filterwarnings("ignore", category=UserWarning)
from onnxconverter_common import float16
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)

from face_engine import ArcFaceRecognizer, GalleryMatcher, SCRFDDetector, align_face

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
QUANT_DIR = MODELS_DIR / "quantized"
QUANT_DIR.mkdir(parents=True, exist_ok=True)

MEMBERS = ["YUNAH", "MINJU", "MOKA", "WONHEE", "IROHA"]


class FaceCropCalibReader(CalibrationDataReader):
    """Calibration reader feeding real aligned 112x112 ILLIT reference crops to ArcFace."""

    def __init__(self, input_name: str, aligned_crops: List[np.ndarray]):
        self.input_name = input_name
        self.blobs = [
            cv2.dnn.blobFromImage(c, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
            for c in aligned_crops
        ]
        self._iter = iter(self.blobs)

    def get_next(self):
        blob = next(self._iter, None)
        return None if blob is None else {self.input_name: blob}

    def rewind(self):
        self._iter = iter(self.blobs)


class FullFrameCalibReader(CalibrationDataReader):
    """Calibration reader feeding real 640x640 padded ILLIT frames to SCRFD."""

    def __init__(self, input_name: str, frames: List[np.ndarray]):
        self.input_name = input_name
        self.blobs = []
        for img in frames:
            im_h, im_w = img.shape[:2]
            scale = min(640 / im_h, 640 / im_w)
            nw, nh = int(round(im_w * scale)), int(round(im_h * scale))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.zeros((640, 640, 3), dtype=np.uint8)
            canvas[:nh, :nw, :] = resized
            blob = cv2.dnn.blobFromImage(
                canvas, 1.0 / 128.0, (640, 640), (127.5, 127.5, 127.5), swapRB=True
            )
            self.blobs.append(blob)
        self._iter = iter(self.blobs)

    def get_next(self):
        blob = next(self._iter, None)
        return None if blob is None else {self.input_name: blob}

    def rewind(self):
        self._iter = iter(self.blobs)


def convert_fp16(src_path: Path, dst_path: Path):
    if dst_path.exists():
        return
    model = onnx.load(str(src_path))
    model_fp16 = float16.convert_float_to_float16(
        model, keep_io_types=True, disable_shape_infer=False
    )
    onnx.save(model_fp16, str(dst_path))


def convert_int8_qdq(src_path: Path, dst_path: Path, calib_reader: CalibrationDataReader):
    if dst_path.exists():
        return
    # Upgrade opset to >=13 so per-channel DequantizeLinear(axis=...) is valid ONNX
    op13_path = QUANT_DIR / f"{src_path.stem}_op13.onnx"
    prep_path = QUANT_DIR / f"{src_path.stem}_prep.onnx"
    model = onnx.load(str(src_path))
    cur_opset = max((op.version for op in model.opset_import if op.domain in ("", "ai.onnx")), default=11)
    if cur_opset < 13:
        model = version_converter.convert_version(model, 13)
    onnx.save(model, str(op13_path))

    quant_pre_process(str(op13_path), str(prep_path), skip_symbolic_shape=True)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(dst_path),
        calibration_data_reader=calib_reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    op13_path.unlink(missing_ok=True)
    prep_path.unlink(missing_ok=True)


def gzip_size_mb(path: Path) -> float:
    data = path.read_bytes()
    comp = gzip.compress(data, compresslevel=6)
    return len(comp) / (1024 * 1024)


def make_single_thread_detector(path: Path) -> SCRFDDetector:
    det = SCRFDDetector(path, input_size=(640, 640))
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    det.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    return det


def make_single_thread_recognizer(path: Path) -> ArcFaceRecognizer:
    rec = ArcFaceRecognizer(path)
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    rec.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    return rec


def eval_combo(
    index: dict,
    det_path: Path,
    rec_path: Path,
    ref_images: Dict[str, List[np.ndarray]],
    test_images: List[Tuple[str, np.ndarray]],
    fp32_gallery_embs: Dict[str, np.ndarray] | None = None,
):
    det = SCRFDDetector(det_path)
    rec = ArcFaceRecognizer(rec_path)

    # 1. Build self-cleaned gallery with this combo
    raw_ref: Dict[str, np.ndarray] = {}
    for m in MEMBERS:
        embs = []
        for img in ref_images[m]:
            faces = det.detect(img, score_thresh=0.45, min_face_size=40)
            if not faces:
                continue
            main = max(faces, key=lambda f: f.area * (1.0 - 0.3 * abs(f.center[0] / img.shape[1] - 0.5)))
            embs.append(rec.get_embedding(align_face(img, main.kps, 112)))
        raw_ref[m] = np.stack(embs, axis=0)

    init_c = {m: v.mean(axis=0) / np.linalg.norm(v.mean(axis=0)) for m, v in raw_ref.items()}
    clean_ref: Dict[str, np.ndarray] = {}
    for m in MEMBERS:
        embs = raw_ref[m]
        own = embs @ init_c[m]
        other = np.max(np.stack([embs @ init_c[o] for o in MEMBERS if o != m], axis=1), axis=1)
        keep = (own >= 0.50) & (own > other + 0.05)
        clean_ref[m] = embs[keep] if keep.sum() >= 3 else embs

    matcher = GalleryMatcher(clean_ref)
    fp32_matcher = GalleryMatcher(fp32_gallery_embs) if fp32_gallery_embs is not None else None

    # 2. Evaluate Track A (multi-thread default)
    correct, det_cnt = 0, 0
    pos_s, neg_s = [], []
    preds = []
    cross_correct = 0
    t_det_mt, t_rec_mt = [], []

    for gt, img in test_images:
        t0 = time.perf_counter()
        faces = det.detect(img, score_thresh=0.40, min_face_size=28)
        t1 = time.perf_counter()
        t_det_mt.append((t1 - t0) * 1000.0)
        if not faces:
            continue
        det_cnt += 1
        main = max(faces, key=lambda f: f.area * (1.0 - 0.3 * abs(f.center[0] / img.shape[1] - 0.5)))
        t2 = time.perf_counter()
        emb = rec.get_embedding(align_face(img, main.kps, 112))
        t3 = time.perf_counter()
        t_rec_mt.append((t3 - t2) * 1000.0)

        pred, score, all_s = matcher.match_single(emb, strategy="centroid")
        if pred == gt:
            correct += 1
        pos_s.append(all_s[gt])
        neg_s.append(max(v for k, v in all_s.items() if k != gt))
        preds.append((gt, pred, score))

        if fp32_matcher is not None:
            cp, _, _ = fp32_matcher.match_single(emb, strategy="centroid")
            if cp == gt:
                cross_correct += 1

    # 3. Single-thread CPU latency check on 20 frames (simulating constrained CPU/WASM)
    det_1t = make_single_thread_detector(det_path)
    rec_1t = make_single_thread_recognizer(rec_path)
    t_det_1t, t_rec_1t = [], []
    for _, img in test_images[:20]:
        t0 = time.perf_counter()
        faces = det_1t.detect(img, score_thresh=0.40, min_face_size=28)
        t1 = time.perf_counter()
        t_det_1t.append((t1 - t0) * 1000.0)
        if faces:
            main = max(faces, key=lambda f: f.area)
            t2 = time.perf_counter()
            rec_1t.get_embedding(align_face(img, main.kps, 112))
            t3 = time.perf_counter()
            t_rec_1t.append((t3 - t2) * 1000.0)

    def prec_cov(th):
        acc = [p for p in preds if p[2] >= th]
        prec = sum(1 for p in acc if p[0] == p[1]) / len(acc) if acc else 0.0
        cov = len(acc) / max(det_cnt, 1)
        return round(prec * 100, 1), round(cov * 100, 1)

    p30, c30 = prec_cov(0.30)
    p40, c40 = prec_cov(0.40)

    raw_mb = (det_path.stat().st_size + rec_path.stat().st_size) / (1024 * 1024)
    gz_mb = gzip_size_mb(det_path) + gzip_size_mb(rec_path)

    return {
        "raw_mb": round(raw_mb, 1),
        "gzip_mb": round(gz_mb, 1),
        "det_rate": f"{det_cnt}/{len(test_images)}",
        "acc": round(correct / max(det_cnt, 1) * 100, 1),
        "acc_vs_fp32_gallery": round(cross_correct / max(det_cnt, 1) * 100, 1)
        if fp32_matcher is not None
        else None,
        "margin": round(float(np.mean(pos_s) - np.mean(neg_s)), 3),
        "prec_030": f"{p30}% ({c30}%)",
        "prec_040": f"{p40}% ({c40}%)",
        "lat_mt_5face_ms": round(float(np.mean(t_det_mt) + 5 * np.mean(t_rec_mt)), 1),
        "lat_1t_5face_ms": round(float(np.mean(t_det_1t) + 5 * np.mean(t_rec_1t)), 1),
        "clean_ref": clean_ref,
    }


def main():
    index = json.loads((DATA_DIR / "frames_index.json").read_text(encoding="utf-8"))

    # Preload images into RAM once for fast benchmarking
    ref_images: Dict[str, List[np.ndarray]] = {}
    for m in MEMBERS:
        ref_images[m] = [
            cv2.imread(str(DATA_DIR / r["path"]))
            for r in index["ref"][m]
        ]
        ref_images[m] = [im for im in ref_images[m] if im is not None]

    test_images: List[Tuple[str, np.ndarray]] = []
    for m in MEMBERS:
        for r in index["test_solo"][m]:
            im = cv2.imread(str(DATA_DIR / r["path"]))
            if im is not None:
                test_images.append((m, im))

    det_500m = MODELS_DIR / "buffalo_sc" / "det_500m.onnx"
    rec_mbf = MODELS_DIR / "buffalo_sc" / "w600k_mbf.onnx"
    det_10g = MODELS_DIR / "buffalo_l" / "det_10g.onnx"
    rec_r50 = MODELS_DIR / "buffalo_l" / "w600k_r50.onnx"

    det_10g_fp16 = QUANT_DIR / "det_10g_fp16.onnx"
    rec_r50_fp16 = QUANT_DIR / "w600k_r50_fp16.onnx"
    det_10g_int8 = QUANT_DIR / "det_10g_int8_qdq.onnx"
    rec_r50_int8 = QUANT_DIR / "w600k_r50_int8_qdq.onnx"

    print("=== Step 1: Converting to FP16 ===")
    convert_fp16(det_10g, det_10g_fp16)
    convert_fp16(rec_r50, rec_r50_fp16)
    print(f"  det_10g_fp16 : {det_10g_fp16.stat().st_size/1e6:.1f} MB")
    print(f"  r50_fp16     : {rec_r50_fp16.stat().st_size/1e6:.1f} MB")

    print("\n=== Step 2: Static QDQ INT8 Quantization (Calibrated on real ILLIT frames) ===")
    det_fp32 = SCRFDDetector(det_10g)
    calib_crops = []
    calib_frames = []
    for m in MEMBERS:
        for idx, img in enumerate(ref_images[m]):
            if idx < 6:
                calib_frames.append(img)
            faces = det_fp32.detect(img, 0.45, min_face_size=40)
            if faces:
                main = max(faces, key=lambda f: f.area)
                calib_crops.append(align_face(img, main.kps, 112))

    rec_in_name = ort.InferenceSession(str(rec_r50), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    det_in_name = ort.InferenceSession(str(det_10g), providers=["CPUExecutionProvider"]).get_inputs()[0].name

    convert_int8_qdq(rec_r50, rec_r50_int8, FaceCropCalibReader(rec_in_name, calib_crops))
    convert_int8_qdq(det_10g, det_10g_int8, FullFrameCalibReader(det_in_name, calib_frames))
    print(f"  det_10g_int8 : {det_10g_int8.stat().st_size/1e6:.1f} MB")
    print(f"  r50_int8     : {rec_r50_int8.stat().st_size/1e6:.1f} MB")

    # Quick cosine fidelity check between FP32 vs FP16 vs INT8 embeddings on 30 face crops
    rec_fp32_m = ArcFaceRecognizer(rec_r50)
    rec_fp16_m = ArcFaceRecognizer(rec_r50_fp16)
    rec_int8_m = ArcFaceRecognizer(rec_r50_int8)
    sim_fp16, sim_int8 = [], []
    for c in calib_crops[:40]:
        e32 = rec_fp32_m.get_embedding(c)
        e16 = rec_fp16_m.get_embedding(c)
        e8 = rec_int8_m.get_embedding(c)
        sim_fp16.append(float(e32 @ e16))
        sim_int8.append(float(e32 @ e8))
    print(f"\n=== Embedding Cosine Fidelity vs FP32 (40 real faces) ===")
    print(f"  FP16 vs FP32: mean={np.mean(sim_fp16):.6f}, min={np.min(sim_fp16):.6f}")
    print(f"  INT8 vs FP32: mean={np.mean(sim_int8):.6f}, min={np.min(sim_int8):.6f}")

    print("\n=== Step 3: Full Benchmark Comparison (Self-Cleaned Centroid, 150 Cross-Era Frames) ===")
    # Run FP32 baseline first so we can also test cross-precision compatibility (FP32 gallery + FP16/INT8 query)
    fp32_res = eval_combo(index, det_10g, rec_r50, ref_images, test_images)
    fp32_gallery = fp32_res.pop("clean_ref")

    combos = [
        ("sc_mbf (FP32 Lite)", det_500m, rec_mbf, None),
        ("det10g_fp16 + mbf (Hybrid)", det_10g_fp16, rec_mbf, None),
        ("det500m + r50_int8", det_500m, rec_r50_int8, fp32_gallery),
        ("det10g_int8 + r50_int8", det_10g_int8, rec_r50_int8, fp32_gallery),
        ("det10g_fp16 + r50_int8", det_10g_fp16, rec_r50_int8, fp32_gallery),
        ("det10g_fp16 + r50_fp16", det_10g_fp16, rec_r50_fp16, fp32_gallery),
    ]

    results = {"det10g_fp32 + r50_fp32 (Ref)": fp32_res}
    for name, dp, rp, ref_g in combos:
        r = eval_combo(index, dp, rp, ref_images, test_images, fp32_gallery_embs=ref_g)
        r.pop("clean_ref")
        results[name] = r

    header = f"{'Model Combo':28s} | {'Raw':>6s} | {'Gzip':>6s} | {'Det':>7s} | {'Acc':>5s} | {'xFP32':>5s} | {'Margin':>6s} | {'P@0.30 (Cov)':>13s} | {'5f MT':>7s} | {'5f 1T':>7s}"
    print("\n" + header)
    print("-" * len(header))
    for name, r in results.items():
        xf = f"{r['acc_vs_fp32_gallery']:.1f}%" if r["acc_vs_fp32_gallery"] is not None else "  -  "
        print(
            f"{name:28s} | {r['raw_mb']:5.1f}M | {r['gzip_mb']:5.1f}M | {r['det_rate']:>7s} | "
            f"{r['acc']:4.1f}% | {xf:>5s} | {r['margin']:+6.3f} | {r['prec_030']:>13s} | "
            f"{r['lat_mt_5face_ms']:5.0f}ms | {r['lat_1t_5face_ms']:5.0f}ms"
        )

    out_path = BASE_DIR / "outputs" / "quantization_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
