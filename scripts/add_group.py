"""Automated K-Pop group gallery builder for BiasCheck.

Workflow:
  1. Fetch stage (network):
       .venv/bin/python scripts/add_group.py --fetch groups_config/ive.json
     Discovers and downloads 2 distinct solo fancams per member from official
     broadcast channels via yt-dlp.
  2. Build stage (100% local):
       .venv/bin/python scripts/add_group.py --build groups_config/ive.json
     Extracts sharp dominant solo faces, builds self-cleaned L2 centroids for
     both HD (w600k_r50) and Lite (w600k_mbf), runs pairwise similarity health
     gates, generates a 5-second visual review contact sheet, and updates
     extension/public/galleries/groups.json.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase0"))

from face_engine import (  # noqa: E402
    ArcFaceRecognizer,
    DetectedFace,
    SCRFDDetector,
    align_face,
    estimate_frontal_score,
    estimate_sharpness,
)

MODELS_DIR = ROOT / "phase0" / "models"
GALLERY_WORK_DIR = ROOT / "data_groups"
EXT_GALLERIES_DIR = ROOT / "extension" / "public" / "galleries"

TRUSTED_CHANNELS = (
    "m2",
    "kbs kpop",
    "mbckpop",
    "sbskpop",
    "studio choom",
    "all the k-pop",
    "arirang k-pop",
    "the k-pop",
    "1thek",
    "mnet",
)

BAD_TITLE_TERMS = (
    "fullcam",
    "full cam",
    "full focused",
    "풀캠",
    "단체",
    "reaction",
    "리액션",
    "compilation",
    "모음",
    "shorts",
    "cover",
    "커버",
    "mirror",
    "dance practice",
    "안무",
    "teaser",
    "mv",
)


def run_yt_search(query: str, max_results: int = 8) -> List[dict]:
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--print",
        "%(id)s\t%(duration)s\t%(channel)s\t%(title)s",
        f"ytsearch{max_results}:{query}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    items = []
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) != 4:
            continue
        vid, dur_s, chan, title = parts
        try:
            dur = float(dur_s)
        except ValueError:
            dur = 0.0
        items.append({"id": vid.strip(), "duration": dur, "channel": chan.strip(), "title": title.strip()})
    return items


def score_fancam_candidate(
    item: dict,
    group_names: List[str],
    member_names: List[str],
    other_member_names: List[str],
) -> float:
    title_l = item["title"].lower()
    chan_l = item["channel"].lower()
    dur = item["duration"]

    # Solo fancams are typically 1.5 - 5.5 minutes
    if dur < 75 or dur > 360:
        return -100.0
    if any(bad in title_l for bad in BAD_TITLE_TERMS):
        return -100.0

    # Must mention the group name (EN or KR)
    if not any(g.lower() in title_l for g in group_names):
        return -50.0

    # Must mention target member (EN or KR); use word-boundary for short ASCII names (e.g. K, Q, V, JO, SAN)
    def _matches_name(name: str, text: str) -> bool:
        n_l = name.lower()
        if n_l.isascii() and len(n_l) <= 3:
            return re.search(rf"(?<![a-z0-9]){re.escape(n_l)}(?![a-z0-9])", text) is not None
        return n_l in text

    if not any(_matches_name(m, title_l) for m in member_names):
        return -50.0

    # Reject if another member's name is also in title (duo fancam / unit)
    for om in other_member_names:
        om_l = om.lower()
        # Skip if other member's short name is a substring of target member's own name (e.g. 린 inside 혜린/설린)
        if any(om_l in mn.lower() for mn in member_names):
            continue
        if len(om_l) >= 2:
            # Use word boundary for short ascii names
            if om_l.isascii() and len(om_l) <= 4:
                if re.search(rf"\b{re.escape(om_l)}\b", title_l):
                    return -40.0
            elif om_l in title_l:
                return -40.0

    score = 10.0
    if any(tc in chan_l for tc in TRUSTED_CHANNELS):
        score += 30.0
    if any(k in title_l for k in ("직캠", "fancam", "facecam", "입덕직캠", "얼빡직캠", "unfiltered cam")):
        score += 25.0
    if "4k" in title_l or "8k" in title_l:
        score += 10.0
    if any(k in title_l for k in ("facecam", "입덕직캠", "얼빡직캠")):
        score += 8.0  # Closer face framing = super clean gallery embeddings
    return score


def discover_member_videos(
    cfg: dict,
    member: dict,
    target_videos: int = 2,
) -> List[dict]:
    group_en = cfg["displayName"]
    group_kr = cfg["koreanName"]
    group_names = list(dict.fromkeys([group_en, group_kr] + cfg.get("keywords", [])))

    m_names = [member["stageName"], member["koreanName"]] + member.get("searchAliases", [])
    other_names: List[str] = []
    for m in cfg["members"]:
        if m["stageName"] == member["stageName"]:
            continue
        other_names.append(m["stageName"])
        other_names.append(m["koreanName"])

    search_terms = cfg.get("fancamSearchSongs", [""])
    queries = []
    for song in search_terms[:2]:
        q_kr = f"{group_kr} {member['koreanName']} {song} 직캠 4K".strip()
        q_en = f"{group_en} {member['stageName']} {song} fancam 4K".strip()
        queries.append(q_kr)
        queries.append(q_en)
    # Fallback general fancam query without song filter
    queries.append(f"{group_kr} {member['koreanName']} 직캠")

    seen_ids = set()
    scored: List[Tuple[float, dict]] = []
    for q in queries:
        for item in run_yt_search(q, max_results=6):
            if item["id"] in seen_ids:
                continue
            seen_ids.add(item["id"])
            sc = score_fancam_candidate(item, group_names, m_names, other_names)
            if sc > 0:
                scored.append((sc, item))
        # Early exit if we already have >= 4 strong candidates from diverse channels
        strong = [x for x in scored if x[0] >= 50]
        if len(strong) >= 4 and len({x[1]["channel"] for x in strong}) >= 2:
            break

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen: List[dict] = []
    used_channels = set()

    # Prefer distinct channels / broadcast dates for stage/outfit diversity
    for sc, item in scored:
        if len(chosen) >= target_videos:
            break
        if item["channel"] not in used_channels or len(scored) <= target_videos:
            chosen.append(item)
            used_channels.add(item["channel"])

    # Fill remainder if all high-scoring videos were from same channel
    for sc, item in scored:
        if len(chosen) >= target_videos:
            break
        if item not in chosen:
            chosen.append(item)

    return chosen


def fetch_group_videos(cfg: dict, videos_per_member: int = 2):
    gid = cfg["id"]
    gdir = GALLERY_WORK_DIR / gid
    vdir = gdir / "videos"
    vdir.mkdir(parents=True, exist_ok=True)
    sources_path = gdir / "sources.json"

    sources: Dict[str, List[dict]] = {}
    if sources_path.exists():
        sources = json.loads(sources_path.read_text(encoding="utf-8"))

    print(f"=== Discovering solo fancams for {cfg['displayName']} ({len(cfg['members'])} members) ===")
    urls_to_download = []
    for member in cfg["members"]:
        stage = member["stageName"]
        if stage in sources and len(sources[stage]) >= videos_per_member:
            chosen = sources[stage]
            print(f"  {stage:10s}: reusing {len(chosen)} cached sources")
        else:
            chosen = discover_member_videos(cfg, member, target_videos=videos_per_member)
            sources[stage] = chosen
            print(f"  {stage:10s}: found {len(chosen)} fancams")
            for c in chosen:
                print(f"      - [{c['id']}] ({c['channel']}) {c['title']}")
        for c in chosen:
            urls_to_download.append(f"https://www.youtube.com/watch?v={c['id']}")

    if not urls_to_download:
        raise RuntimeError(f"No fancam videos discovered for {cfg['displayName']} (check network/queries)")

    sources_path.write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")

    # Download all missing videos in one fast yt-dlp batch
    urls_file = gdir / "urls.txt"
    urls_file.write_text("\n".join(dict.fromkeys(urls_to_download)) + "\n", encoding="utf-8")
    print(f"\n=== Downloading {len(set(urls_to_download))} videos -> {vdir} ===")
    cmd = [
        "yt-dlp",
        "-a",
        str(urls_file),
        "-f",
        "bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]",
        "-o",
        str(vdir / "%(id)s.%(ext)s"),
        "--no-overwrites",
        "--concurrent-fragments",
        "4",
    ]
    subprocess.run(cmd, check=True)
    print(f"Download complete for {cfg['displayName']}!")


def iter_sampled_frames(video_path: Path, interval_sec: float = 1.6, margin_sec: float = 8.0):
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
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if ok and frame is not None:
            yield t, frame
        t += interval_sec
    cap.release()


def primary_solo_face(faces: List[DetectedFace], img_w: int) -> DetectedFace | None:
    if not faces:
        return None
    by_area = sorted(faces, key=lambda f: f.area, reverse=True)
    main = by_area[0]
    if len(by_area) >= 2 and main.area < 2.3 * by_area[1].area:
        return None
    cx, _ = main.center
    if cx < 0.10 * img_w or cx > 0.90 * img_w:
        return None
    return main


def build_group_galleries(cfg: dict, per_video_target: int = 16):
    gid = cfg["id"]
    gdir = GALLERY_WORK_DIR / gid
    vdir = gdir / "videos"
    sources_path = gdir / "sources.json"
    if not sources_path.exists():
        raise FileNotFoundError(f"Run --fetch first; missing {sources_path}")
    sources: Dict[str, List[dict]] = json.loads(sources_path.read_text(encoding="utf-8"))

    det_hd = SCRFDDetector(MODELS_DIR / "buffalo_l" / "det_10g.onnx")
    rec_hd = ArcFaceRecognizer(MODELS_DIR / "buffalo_l" / "w600k_r50.onnx")
    rec_lite = ArcFaceRecognizer(MODELS_DIR / "buffalo_sc" / "w600k_mbf.onnx")

    members = [m["stageName"] for m in cfg["members"]]
    raw_hd: Dict[str, np.ndarray] = {}
    raw_lite: Dict[str, np.ndarray] = {}
    raw_crops: Dict[str, List[np.ndarray]] = {}

    print(f"=== Extracting aligned faces & embeddings for {cfg['displayName']} ===")
    for stage in members:
        vids = [item["id"] for item in sources.get(stage, [])]
        embs_hd, embs_lite, crops = [], [], []
        for vid in vids:
            matches = list(vdir.glob(f"{vid}.*"))
            if not matches:
                print(f"  [WARN] Missing video file for {stage}: {vid}")
                continue
            vpath = matches[0]
            cands = []
            for ts, frame in iter_sampled_frames(vpath, interval_sec=1.6, margin_sec=8.0):
                min_dim = min(frame.shape[:2])
                min_px = max(28, int(min_dim * 0.055))
                faces = det_hd.detect(frame, score_thresh=0.50, min_face_size=min_px)
                main = primary_solo_face(faces, frame.shape[1])
                if main is None:
                    continue
                aligned = align_face(frame, main.kps, 112)
                sharp = estimate_sharpness(aligned)
                frontal = estimate_frontal_score(main.kps)
                sharp_min = 18.0 if min(main.width, main.height) < 60 else 28.0
                if sharp < sharp_min or frontal < 0.32 or min(main.width, main.height) < min_px:
                    continue
                cands.append((ts, aligned, sharp, frontal))

            if not cands:
                print(f"  [WARN] No clean faces in {vid} for {stage}")
                continue

            # Pick sharpest frame in each temporal bin for angle/lighting diversity
            n_bins = min(per_video_target, len(cands))
            for b in np.array_split(np.arange(len(cands)), n_bins):
                if len(b) == 0:
                    continue
                best_i = max(b, key=lambda idx: cands[idx][2] * (0.5 + 0.5 * cands[idx][3]))
                _, aligned, _, _ = cands[int(best_i)]
                embs_hd.append(rec_hd.get_embedding(aligned))
                embs_lite.append(rec_lite.get_embedding(aligned))
                crops.append(aligned)

        if not embs_hd:
            raise RuntimeError(f"Zero embeddings extracted for {stage} — check sources.json!")
        raw_hd[stage] = np.stack(embs_hd, axis=0)
        raw_lite[stage] = np.stack(embs_lite, axis=0)
        raw_crops[stage] = crops
        print(f"  {stage:10s}: extracted {len(embs_hd):2d} candidate faces from {len(vids)} videos")

    # 2-pass self-cleaning outlier removal using HD r50 embeddings
    print("\n=== Self-Cleaning Outlier Removal & Health Gate ===")
    init_c = {m: v.mean(axis=0) / np.linalg.norm(v.mean(axis=0)) for m, v in raw_hd.items()}
    hd_centroids: Dict[str, List[float]] = {}
    lite_centroids: Dict[str, List[float]] = {}
    review_crops: Dict[str, List[np.ndarray]] = {}
    warnings_list: List[str] = []

    for m in members:
        embs = raw_hd[m]
        own = embs @ init_c[m]
        others = np.max(np.stack([embs @ init_c[o] for o in members if o != m], axis=1), axis=1)
        keep = (own >= 0.50) & (own > others + 0.05)
        kept_idx = np.where(keep)[0]
        if len(kept_idx) < 5:
            # Relax threshold slightly if lighting was extreme
            keep = (own >= 0.40) & (own > others)
            kept_idx = np.where(keep)[0]
        if len(kept_idx) < 12:
            warnings_list.append(f"{m}: only {len(kept_idx)} clean frames kept (< 12)")

        clean_hd = raw_hd[m][kept_idx]
        clean_lite = raw_lite[m][kept_idx]

        ch = clean_hd.mean(axis=0)
        ch = ch / np.linalg.norm(ch)
        cl = clean_lite.mean(axis=0)
        cl = cl / np.linalg.norm(cl)

        hd_centroids[m] = [round(float(x), 6) for x in ch]
        lite_centroids[m] = [round(float(x), 6) for x in cl]

        # Select 4 diverse representative crops (highest sim to clean centroid spread across kept)
        sims_clean = clean_hd @ ch
        order = np.argsort(sims_clean)[::-1]
        pick = [int(kept_idx[i]) for i in order[:4]]
        review_crops[m] = [raw_crops[m][i] for i in pick]

        print(
            f"  {m:10s}: kept {len(kept_idx):2d}/{len(embs):2d} clean | "
            f"med_sim={float(np.median(sims_clean)):.3f} min_sim={float(sims_clean.min()):.3f}"
        )

    # Pairwise inter-member centroid similarity check (Health Gate!)
    print("\n=== Inter-Member Centroid Similarity Matrix (HD r50) ===")
    c_mat = np.stack([np.array(hd_centroids[m], dtype=np.float32) for m in members], axis=0)
    pair_sim = c_mat @ c_mat.T
    header = " " * 11 + " ".join(f"{m[:7]:>7s}" for m in members)
    print(header)
    max_off_diag = -1.0
    max_pair = ("", "")
    for i, m in enumerate(members):
        row_s = " ".join(f"{pair_sim[i, j]:7.3f}" for j in range(len(members)))
        print(f"  {m:8s} {row_s}")
        for j in range(i + 1, len(members)):
            if pair_sim[i, j] > max_off_diag:
                max_off_diag = float(pair_sim[i, j])
                max_pair = (members[i], members[j])
            if pair_sim[i, j] > 0.55:
                warnings_list.append(
                    f"HIGH SIMILARITY ALERT: {members[i]} <-> {members[j]} = {pair_sim[i, j]:.3f} (>0.55! Check if wrong fancam!)"
                )

    print(f"\n  Max inter-member similarity: {max_pair[0]} <-> {max_pair[1]} = {max_off_diag:.3f}")
    if warnings_list:
        print("  [HEALTH GATE WARNINGS]:")
        for w in warnings_list:
            print(f"    ! {w}")
    else:
        print("  [HEALTH GATE PASSED] All members well separated & sufficient clean frames!")

    # Render 5-second visual review contact sheet (1 row per member x 4 aligned crops)
    tile = 128
    label_w = 155
    sheet_h = 44 + len(members) * (tile + 10)
    sheet_w = label_w + 4 * (tile + 8) + 12
    sheet = np.full((sheet_h, sheet_w, 3), 20, dtype=np.uint8)
    cv2.putText(
        sheet,
        f"{cfg['displayName']} Gallery Review (4 clean refs/member | max pair sim: {max_off_diag:.3f})",
        (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    for row_i, m in enumerate(members):
        y0 = 44 + row_i * (tile + 10)
        cv2.putText(
            sheet, m, (12, y0 + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (236, 170, 255), 2, cv2.LINE_AA
        )
        m_meta = next(x for x in cfg["members"] if x["stageName"] == m)
        cv2.putText(
            sheet,
            f"{m_meta['birthYear']} {m_meta['nationality']}",
            (12, y0 + 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (160, 175, 195),
            1,
            cv2.LINE_AA,
        )
        for col_i, crop in enumerate(review_crops[m]):
            x0 = label_w + col_i * (tile + 8)
            resized = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_LINEAR)
            sheet[y0 : y0 + tile, x0 : x0 + tile] = resized

    review_path = gdir / f"review_{gid}.jpg"
    cv2.imwrite(str(review_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"\nSaved visual review contact sheet -> {review_path}")

    # Export HD and Lite gallery JSONs into extension/public/galleries/
    EXT_GALLERIES_DIR.mkdir(parents=True, exist_ok=True)
    hd_file = EXT_GALLERIES_DIR / f"{gid}_r50.json"
    lite_file = EXT_GALLERIES_DIR / f"{gid}_mbf.json"
    hd_file.write_text(
        json.dumps({"groupId": gid, "dim": 512, "members": hd_centroids}, separators=(",", ":")),
        encoding="utf-8",
    )
    lite_file.write_text(
        json.dumps({"groupId": gid, "dim": 512, "members": lite_centroids}, separators=(",", ":")),
        encoding="utf-8",
    )
    print(f"Exported {hd_file.name} ({hd_file.stat().st_size/1024:.1f} KB) & {lite_file.name} ({lite_file.stat().st_size/1024:.1f} KB)")

    # Upsert group entry in extension/public/galleries/groups.json
    reg_path = EXT_GALLERIES_DIR / "groups.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"version": 1, "groups": []}
    entry = {
        "id": gid,
        "displayName": cfg["displayName"],
        "koreanName": cfg["koreanName"],
        "keywords": cfg["keywords"],
        "songKeywords": cfg.get("songKeywords", []),
        "galleries": {
            "hd": f"galleries/{gid}_r50.json",
            "lite": f"galleries/{gid}_mbf.json",
        },
        "members": [
            {
                "stageName": m["stageName"],
                "koreanName": m["koreanName"],
                "birthYear": m["birthYear"],
                "nationality": m["nationality"],
                "color": m["color"],
            }
            for m in cfg["members"]
        ],
    }
    groups_list = [g for g in reg["groups"] if g["id"] != gid]
    groups_list.append(entry)
    reg["groups"] = groups_list
    reg_path.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated group registry -> {reg_path} (total groups: {len(groups_list)})")


def main():
    parser = argparse.ArgumentParser(description="BiasCheck automated K-Pop group gallery builder")
    parser.add_argument(
        "configs",
        type=Path,
        nargs="+",
        help="Path(s) to group config JSON (e.g. groups_config/aespa.json ...)",
    )
    parser.add_argument("--fetch", action="store_true", help="Discover and download solo fancams via yt-dlp")
    parser.add_argument("--build", action="store_true", help="Extract faces, clean centroids, and export gallery JSONs")
    parser.add_argument("--videos-per-member", type=int, default=2, help="Solo fancams per member (default: 2)")
    args = parser.parse_args()

    if not args.fetch and not args.build:
        parser.error("Specify --fetch, --build, or both.")

    for cfg_path in args.configs:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        print(f"\n{'='*70}\n>>> GROUP: {cfg['displayName']} ({cfg['id']})\n{'='*70}")
        if args.fetch:
            fetch_group_videos(cfg, videos_per_member=args.videos_per_member)
        if args.build:
            build_group_galleries(cfg)


if __name__ == "__main__":
    main()
