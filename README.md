<div align="center">

<img src="extension/public/icons/icon128.png" alt="BiasCheck Logo" width="96" height="96" />

# BiasCheck

### Pause any YouTube K-Pop video. Identify every member in under 1 second — 100% on-device.

[![Chrome Manifest V3](https://img.shields.io/badge/Chrome-Manifest%20V3-4285F4?style=flat-square&logo=googlechrome&logoColor=white)](extension/public/manifest.json)
[![Groups & Idols](https://img.shields.io/badge/Roster-51%20Groups%20%C2%B7%20350%20Idols-EC6CB9?style=flat-square)](#supported-groups-51-groups--350-idols)
[![100% Offline](https://img.shields.io/badge/Inference-100%25%20Offline%20%C2%B7%20%240%20Server-2ECC71?style=flat-square)](#architecture)
[![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime%20Web-WASM%20SIMD%20%2F%20WebGPU-5BC0EB?style=flat-square)](#benchmarks)
[![Tests](https://img.shields.io/badge/Vitest%20Parity-17%2F17%20Passing-A78BFA?style=flat-square)](extension/tests/parity.test.ts)
[![License: MIT](https://img.shields.io/badge/License-MIT%20(Code)-F5B041?style=flat-square)](LICENSE)

<p>
  <a href="#screenshots">Screenshots</a> &nbsp;&middot;&nbsp;
  <a href="#why-biascheck">Why BiasCheck</a> &nbsp;&middot;&nbsp;
  <a href="#supported-groups-51-groups--350-idols">51 Groups</a> &nbsp;&middot;&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#privacy--license">Privacy</a>
</p>

<br />

<img src="cws_assets/screenshot_1_pause_to_id.png" alt="BiasCheck Pause-to-ID on YouTube" width="100%" />

</div>

---

## Why BiasCheck?

K-Pop comeback stages are the ultimate face-blindness stress test: matching styling, sudden hair-color changes, bright stage filters, and 0.5-second camera cuts.

Existing tools break down in two ways:
- **Phone scanner apps** force you to pull out your phone and point it at your laptop screen, while searching noisy 1,700+ idol databases that misfire under stage makeup.
- **Cloud / VLM backends** rack up GPU bills, struggle without reference faces, and upload your video frames to third-party servers.

**BiasCheck solves this natively inside YouTube.** Press **`Alt + I`** (or click the viewfinder icon in the YouTube player bar) to pause on a crisp single frame. BiasCheck auto-detects the group from the video title—collapsing the search space to a tight **`5–24` member closed set**—and runs quantized ONNX face recognition **100% locally inside your browser**.

---

## Screenshots

<table>
  <tr>
    <td width="50%">
      <img src="cws_assets/screenshot_2_large_group.png" alt="Large Group Recognition" />
      <p align="center"><b>Built for Huge Groups (Up to 24 Members)</b><br /><sub>Hungarian 1-to-1 matching prevents duplicate tags and blocks backup dancers.</sub></p>
    </td>
    <td width="50%">
      <img src="cws_assets/screenshot_3_hover_card.png" alt="Hover Member Card and Set as Bias" />
      <p align="center"><b>Hover or Click Nameplates &amp; ★ Set as Bias</b><br /><sub>Korean name, birth year, nationality, Top-2 match scores &amp; local Bias list.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="cws_assets/screenshot_4_popup_offline.png" alt="100% Offline Extension Popup" />
      <p align="center"><b>HD / Lite Modes &amp; 100% Offline Engine</b><br /><sub>Zero cloud APIs, zero CDNs, and automatic 0 MB RAM idle unload after 3 min.</sub></p>
    </td>
    <td width="50%">
      <img src="cws_assets/screenshot_5_shorts_cross_group.png" alt="YouTube Shorts & Cross-Group Cha Support" />
      <p align="center"><b>YouTube Shorts &amp; Cross-Group Cha Support</b><br /><sub>Native BiasID button, auto-merged groups, same-group colors &amp; anti-overlap tags.</sub></p>
    </td>
  </tr>
</table>

<sub>*Promotional screenshots feature original fictional stage visuals to respect real artists' image rights.*</sub>

---

## Key Features

| Feature | How It Works |
| :--- | :--- |
| **Pause-to-ID (`Alt + I`)** | Auto-pauses visible YouTube Watch &amp; Shorts `<video>` players (native player bar icon on Watch + circular **`BiasID`** button in the Shorts action bar), extracts a clean frame (with automatic `captureVisibleTab` fallback for DRM), and renders overlays that clear instantly on Play, Seek, Shorts swipe, or `Esc`. |
| **Closed-Set &amp; Cross-Group "Cha" Matching** | Word-boundary-safe EN/KR/JP title, hashtag, `@handle`, and Shorts sound detection auto-locks single groups or merges **2–4 groups** on cross-group dance challenges. On Shorts, a lazy **All-51-Groups cross-group fallback** (`< 1 ms` / `700 KB` RAM) rescues guest idols automatically, with manual **`All 51 Groups (Cross-Group / Cha)`** selection in Popup &amp; Toast. |
| **Same-Group Colors &amp; Anti-Overlap Pills** | Single-group frames use per-member colors; multi-group frames automatically unify colors per group with tinted group badges. `pillLayout.ts` staggers crowded narrow-screen Shorts &amp; large-group pills above/below or in clean leader-line tiers with zero overlap. |
| **Honest Confidence UI** | High confidence (`≥ 0.40`) renders solid `NAME`; medium (`0.30–0.40`) renders dashed `NAME?`; unmatched faces (`< 0.30`) stay hidden by default (toggleable via `Advanced → Show Unmatched Faces`). |
| **Dual On-Device Modes** | **HD (Best Accuracy)**: Opset-13 QDQ INT8 (`det_10g + w600k_r50`) on WASM SIMD. **Lite (Ultra Fast)**: FP32 (`det_500m + w600k_mbf`) with WebGPU acceleration + automatic WASM fallback. |
| **Zero-Friction UX** | Hover or click any nameplate for member bio &amp; per-group **`★ Set as Bias`**; 1-click group &amp; All-51-Groups switcher in the toast; **Reaction Video Mode** for split-screen videos; automatic `0 MB` RAM unload after 3 minutes idle. |
| **100% Offline CWS Package** | Bundles local `onnxruntime-web` JSEP WASM/MJS, HD &amp; Lite models, and all 51 group centroids in a single **58.49 MB** ZIP (125 files) with zero external CDN requests. |

---

## Supported Groups (51 Groups · 350 Idols)

All 51 groups are built from cross-broadcast solo fancams using self-cleaned 512-dim L2 unit centroids (~19–113 KB per group) and visually audited with zero mislabeled members.

| Category | Count | Included Groups |
| :--- | :---: | :--- |
| **Girl Groups** | 30 | `ILLIT` · `TUIDE` · `IVE` · `aespa` · `LE SSERAFIM` · `NewJeans` · `NMIXX` · `i-dle` · `BABYMONSTER` · `Hearts2Hearts` · `MEOVV` · `KiiiKiii` · `KISS OF LIFE` · `KATSEYE` · `TWICE` · `BLACKPINK` · `ITZY` · `Red Velvet` · `STAYC` · `izna` · `XG` · `FIFTY FIFTY` · `fromis_9` · `Kep1er` · `UNIS` · `NiziU` · `QWER` · `RESCENE` · `SAY MY NAME` · `tripleS` *(S1–S24)* |
| **Co-Ed** | 1 | `ALLDAY PROJECT` |
| **Boy Groups** | 20 | `Stray Kids` · `ENHYPEN` · `TXT` · `SEVENTEEN` · `BTS` · `ZEROBASEONE` · `RIIZE` · `BOYNEXTDOOR` · `TWS` · `NCT WISH` · `CORTIS` · `KickFlip` · `&TEAM` · `ATEEZ` · `TREASURE` · `THE BOYZ` · `P1Harmony` · `NCT DREAM` · `NCT 127` · `EXO` |

---

## Architecture

BiasCheck uses a **Chrome MV3 four-tier isolated architecture** so heavy ONNX inference never blocks YouTube playback, never freezes the extension Popup, and never touches YouTube's Content Security Policy:

```mermaid
flowchart TD
    YT["<b>1. YouTube Page (Content Script)</b><br/>Watch &amp; Shorts BiasID button · Multi-group title/hashtag/audio lock<br/>Anti-overlap pill layout · Group-unified colors · Hover/pinned mini-cards"]
    SW["<b>2. Background Service Worker</b><br/>Serialized Offscreen lifecycle · inFlightCount lock · 3-min idle teardown<br/>Alt+I command · captureVisibleTab DRM fallback · Sanitized settings"]
    OFF["<b>3. Offscreen Document (Thin Proxy)</b><br/>Resolves local chrome.runtime.getURL paths for models, WASM &amp; galleries<br/>120s watchdog · Keeps extension main thread &amp; Popup 100% responsive"]
    WKR["<b>4. Dedicated Web Worker (inference-worker.js)</b><br/>onnxruntime-web (JSEP) · Strict sequential det → rec init + runQueue<br/>Auto routing: INT8 HD → WASM SIMD | FP32 Lite → WebGPU / WASM<br/>SCRFD 640×640 → Umeyama 112×112 → ArcFace 512-d → Multi-Group / Lazy 51-Group Matcher"]

    YT -- "chrome.runtime.sendMessage (20s timeout + cancel token)" --> SW
    SW -- "chrome.runtime.sendMessage" --> OFF
    OFF -- "Worker.postMessage" --> WKR
    WKR -- "Identified faces + normalized coords + telemetry" --> YT
```

---

## Benchmarks

Zero-leakage cross-era benchmark on **ILLIT** (built strictly from Era A solo fancams, tested on 150 Era B stage frames across hair/makeup changes, using self-cleaned single centroids):

| Model Tier | Disk Size | Gzip Size | Detection | Cross-Era Top-1 | Shared FP32 Gallery | 5-Face CPU (Multi / Single) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `det_10g + w600k_r50` *(FP32 Baseline)* | 182.4 MB | 167.8 MB | 150 / 150 | 89.3% | — | 130 ms / 292 ms |
| **`HD: det_10g_int8 + w600k_r50_int8`** | **46.1 MB** | **36.3 MB** | **149 / 150** | **89.3%** *(~93–94% readable)* | **90.6%** | **94 ms / 280 ms** |
| **`Lite: det_500m + w600k_mbf`** | **15.4 MB** | **14.3 MB** | **149 / 150** | **85.9%** | — | **20 ms / 36 ms** |

- **78% smaller** than FP32 with **0% accuracy loss** via Opset-13 per-channel static QDQ INT8 quantization.
- **Numeric parity verified**: TypeScript Umeyama 2D similarity warp, SCRFD anchor decoding, multi-group / cross-group Hungarian matching, and anti-overlap pill layout match the Python/OpenCV/SciPy reference to `< 5e-6` (`17/17` Vitest checks).

---

## Quick Start

### Prerequisites
- **Node.js** `>= 20` &amp; **npm**
- **Chrome** `>= 116` (`minimum_chrome_version: "116"`)
- **Python** `>= 3.11`, `yt-dlp`, and `ffmpeg` *(only needed to regenerate ONNX models or build new group galleries)*

### 1. Populate Local ONNX Models *(Gitignored)*

Pretrained `.onnx` binaries are excluded from Git (`extension/public/models/` and `phase0/models/`).

```bash
python3 -m venv .venv
.venv/bin/pip install insightface onnxruntime onnx onnxconverter-common opencv-python-headless numpy scipy pillow
```

Download InsightFace **`buffalo_l`** (`det_10g.onnx`, `w600k_r50.onnx`) and **`buffalo_sc`** (`det_500m.onnx`, `w600k_mbf.onnx`) from [InsightFace releases](https://github.com/deepinsight/insightface/releases) into `phase0/models/buffalo_l/` and `phase0/models/buffalo_sc/`, then quantize and export to `extension/public/models/`:

```bash
.venv/bin/python phase0/quantize_and_bench.py
.venv/bin/python phase0/export_extension_assets.py
```

### 2. Typecheck, Test &amp; Package

```bash
cd extension
npm install

# TypeScript check + 17 Python <-> TS parity, Shorts/Cha & 51-group gallery integrity tests
npm run typecheck
npm run test

# Build full-offline extension into extension/dist/ + run CWS audit & package ZIP (58.49 MB)
npm run package
```

### 3. Load in Chrome

1. Navigate to `chrome://extensions/` and toggle **Developer mode** on.
2. Click **Load unpacked** and select `extension/dist/`.
3. Open any K-Pop video on YouTube and press **`Alt + I`** (or click the BiasCheck viewfinder icon in the player bar).

---

## Adding a New Group

BiasCheck ships with a fully automated two-stage gallery CLI ([scripts/add_group.py](scripts/add_group.py)):

1. Add a config JSON at `groups_config/<group_id>.json` (use any of the 51 existing files in `groups_config/` as a template).
2. Fetch 2 cross-broadcast 720p solo fancams per member, build both HD &amp; Lite self-cleaned centroids, and auto-clean temporary videos:

```bash
.venv/bin/python scripts/add_group.py --fetch groups_config/<group_id>.json
.venv/bin/python scripts/add_group.py --build --cleanup groups_config/<group_id>.json
```

3. Inspect `data_groups/<group_id>/review_<group_id>.jpg` (2 crops per source video per member) to confirm zero mix-ups, then run `npm --prefix extension run test && npm --prefix extension run package`.

---

## Project Structure

```text
biascheck/
├── extension/                       # Chrome MV3 extension (TypeScript + Vite + onnxruntime-web)
│   ├── public/
│   │   ├── galleries/               # 51 groups × 2 models (102 centroid JSONs) + groups.json
│   │   ├── icons/                   # 8× supersampled anti-aliased icons (16, 32, 48, 128px)
│   │   ├── manifest.json            # MV3 manifest (Chrome 116+, YouTube-only host permission)
│   │   └── THIRD_PARTY_NOTICES.txt  # Bundled OSS & pretrained model weight attributions
│   ├── scripts/                     # build.mjs & package.mjs (zero-CDN / eval audit + ZIP packager)
│   ├── src/                         # background/, content/, offscreen/ (worker), popup/, shared/ (incl. pillLayout.ts)
│   └── tests/                       # Vitest parity, multi-group Cha & layout suite (17 tests) + fixtures
├── groups_config/                   # Declarative metadata & fancam search configs (51 groups)
├── scripts/add_group.py             # Automated fancam discovery, self-cleaning & review sheet CLI
├── phase0/                          # Cross-era benchmark & Opset-13 QDQ INT8 quantization pipeline
├── cws_assets/                      # Copyright-free 1280×800 screenshots, 440×280 promo & listing copy
├── PRD.md                           # Product Requirements Document (v0.4)
├── PROGRESS.md                      # Single source of truth: Decision Log, benchmarks & 51-group table
├── PRIVACY.md                       # Chrome Web Store Privacy Policy
└── LICENSE                          # MIT License (source code)
```

---

## Documentation

| Document | Purpose |
| :--- | :--- |
| **[PRD.md](PRD.md)** | Product vision, user flow, architecture specification, and roadmap |
| **[PROGRESS.md](PROGRESS.md)** | Authoritative Decision Log, Phase 0/0.5 benchmarks, and 51-group audit metrics |
| **[PRIVACY.md](PRIVACY.md)** | Chrome Web Store Privacy Policy (100% local, zero data collection) |
| **[cws_assets/CWS_LISTING.md](cws_assets/CWS_LISTING.md)** | Chrome Web Store copy, permission justifications, and reviewer notes |

---

## Privacy &amp; License

- **Privacy First**: BiasCheck requests only `activeTab`, `offscreen`, `storage`, and `https://www.youtube.com/*`. Video frames are processed solely in volatile local browser memory and discarded immediately after labels render—zero servers, zero analytics, zero uploads. See [PRIVACY.md](PRIVACY.md).
- **Source Code License**: Released under the [MIT License](LICENSE).
- **Pretrained Model Attribution**: The bundled ONNX weights (`det_10g`, `w600k_r50`, `det_500m`, `w600k_mbf`) derive from [InsightFace](https://github.com/deepinsight/insightface) / WebFace600K pretrained models, which are explicitly excluded from the MIT License and restricted to **non-commercial research and personal use only**. Commercial monetization requires swapping in commercially licensed or custom-trained weights. See [extension/public/THIRD_PARTY_NOTICES.txt](extension/public/THIRD_PARTY_NOTICES.txt).
