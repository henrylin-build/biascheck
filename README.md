# BiasCheck

**Pause-to-ID K-Pop member recognition right inside YouTube — 100% on-device, zero server cost, zero image uploads.**

BiasCheck is a Chrome Manifest V3 extension that lets you pause any K-Pop MV, music show stage, fancam, or variety interview on YouTube and instantly label every member on screen. Instead of searching a noisy multi-thousand-face database, BiasCheck detects the group from the YouTube title and solves a tight closed-set matching problem (`5–24` candidates) locally in your browser using quantized ONNX models.

---

## Highlights

- **51 K-Pop Groups · 350 Idols Built In** — 30 Girl Groups (including full 24-member `tripleS`), 1 Co-Ed (`ALLDAY PROJECT`), and 20 Boy Groups, each built from cross-stage solo fancams and visually audited.
- **100% Offline & Private** — Every frame stays in your browser. Zero cloud APIs, zero external CDNs, zero image uploads. Only irreversible 512-dim mathematical centroids (`~19–113 KB` per group) are bundled.
- **Pause-to-ID on YouTube (`Alt + I`)** — Click the BiasCheck button in the YouTube player bar or press `Alt + I` to pause and tag faces in `< 1s`. Press Play, seek, or hit `Esc` to clear overlays immediately.
- **Closed-Set Accuracy + Hungarian Matching** — Self-cleaned single-centroid ArcFace embeddings paired with dummy-column Hungarian 1-to-1 assignment prevent duplicate labels and block backup dancers from stealing member slots.
- **Honest Confidence UI** — Solid border (`NAME`) for high confidence (`≥ 0.40`), dashed border (`NAME?`) for medium confidence (`0.30–0.40`), and unmatched faces (`< 0.30`) hidden by default (toggleable under `Advanced → Show Unmatched Faces`).
- **Dual On-Device Modes**:
  - **HD (Best Accuracy)**: Opset-13 QDQ INT8 `det_10g + w600k_r50` (~46 MB) running on WASM SIMD (`~93–94%` accuracy on readable cross-era stage faces).
  - **Lite (Ultra Fast)**: `det_500m + w600k_mbf` (~15 MB), WebGPU-accelerated with automatic WASM fallback for low-spec laptops.
  - **Auto Memory Release**: Dedicated inference worker unloads ONNX sessions and closes the Offscreen Document after 3 minutes of inactivity (`0 MB` idle RAM).
- **Hover Member Cards & Reaction Mode** — Hover any nameplate for Korean name, birth year, nationality, Top-2 scores, and `★ Set as Bias`. Toggle **Reaction Video Mode** for split-screen videos where the same member appears twice.

---

## Supported Groups (51 Groups · 350 Idols)

| Category | Groups |
| --- | --- |
| **Girl Groups (30)** | `ILLIT`, `TUIDE`, `IVE`, `aespa`, `LE SSERAFIM`, `NewJeans`, `NMIXX`, `i-dle`, `BABYMONSTER`, `Hearts2Hearts`, `MEOVV`, `KiiiKiii`, `KISS OF LIFE`, `KATSEYE`, `TWICE`, `BLACKPINK`, `ITZY`, `Red Velvet`, `STAYC`, `izna`, `XG`, `FIFTY FIFTY`, `fromis_9`, `Kep1er`, `UNIS`, `NiziU`, `QWER`, `RESCENE`, `SAY MY NAME`, `tripleS` (S1–S24) |
| **Co-Ed (1)** | `ALLDAY PROJECT` |
| **Boy Groups (20)** | `Stray Kids`, `ENHYPEN`, `TXT`, `SEVENTEEN`, `BTS`, `ZEROBASEONE`, `RIIZE`, `BOYNEXTDOOR`, `TWS`, `NCT WISH`, `CORTIS`, `KickFlip`, `&TEAM`, `ATEEZ`, `TREASURE`, `THE BOYZ`, `P1Harmony`, `NCT DREAM`, `NCT 127`, `EXO` |

---

## Architecture (MV3 Four-Tier Isolation)

```text
YouTube Page (Content Script — content.ts)
  ├─ Auto-pauses visible #movie_player / Shorts <video>, draws clean frame (DRM/black-frame fallback: captureVisibleTab)
  ├─ Detects group from title/channel (EN/KR/JP + word-boundary safe) & renders letterbox-aware overlays
  ↓ chrome.runtime.sendMessage (20s timeout guard)
Background Service Worker (service-worker.ts)
  ├─ Manages lazy Offscreen Document lifecycle (auto-closes after 3 min idle)
  ├─ Handles Alt+I shortcut, captureVisibleTab fallback, and telemetry persistence
  ↓ chrome.runtime.sendMessage
Offscreen Proxy (offscreen.ts)
  ├─ Resolves local chrome.runtime.getURL paths for models, ORT WASM/MJS, and group galleries
  ↓ Worker.postMessage (keeps extension UI / Popup 100% responsive)
Dedicated Inference Worker (inference.worker.ts — onnxruntime-web JSEP)
  ├─ Strict sequential session initialization + serialized runQueue (prevents Asyncify deadlocks)
  ├─ Auto provider routing: INT8 HD → WASM SIMD; FP32 Lite → WebGPU (fallback WASM)
  └─ SCRFD 640×640 detection → 5-point Umeyama alignment (OffscreenCanvas 112×112) → ArcFace 512-dim L2 → Hungarian 1-to-1 matching
```

---

## Local Development & Building

### Prerequisites
- **Node.js** `>= 20` & **npm**
- **Python** `>= 3.11` (for gallery building / model quantization) + `yt-dlp` & `ffmpeg`

### 1. Prepare Local ONNX Models (Gitignored)
Pretrained ONNX model binaries are excluded from Git (`extension/public/models/` and `phase0/models/`). To populate them locally:

1. Create a Python virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install insightface onnxruntime onnx onnxconverter-common opencv-python-headless numpy scipy pillow
   ```
2. Obtain the InsightFace **`buffalo_l`** (`det_10g.onnx`, `w600k_r50.onnx`) and **`buffalo_sc`** (`det_500m.onnx`, `w600k_mbf.onnx`) pretrained ONNX packs from [InsightFace releases](https://github.com/deepinsight/insightface/releases) (or via `insightface.app.FaceAnalysis`) and place them in:
   - `phase0/models/buffalo_l/det_10g.onnx` & `w600k_r50.onnx`
   - `phase0/models/buffalo_sc/det_500m.onnx` & `w600k_mbf.onnx`
3. Quantize `buffalo_l` to Opset-13 QDQ INT8 (using calibration frames under `phase0/data/`) and copy the four final `.onnx` files (`det_500m.onnx`, `w600k_mbf.onnx`, `det_10g_int8_qdq.onnx`, `w600k_r50_int8_qdq.onnx`) into `extension/public/models/`:
   ```bash
   .venv/bin/python phase0/quantize_and_bench.py
   .venv/bin/python phase0/export_extension_assets.py
   ```

### 2. Typecheck, Test & Build Extension
```bash
cd extension
npm install

# TypeScript check + Python <-> TS numeric parity unit tests (Umeyama, Hungarian, SCRFD, title detector)
npm run typecheck
npm run test

# Build full-offline extension into extension/dist/ and audit + package CWS ZIP (~58.5 MB)
npm run package
```

### 3. Load in Chrome
1. Open `chrome://extensions/` and enable **Developer mode**.
2. Click **Load unpacked** and select `extension/dist/`.
3. Open any K-Pop video on YouTube and press **`Alt + I`** (or click the BiasCheck icon in the player control bar).

---

## Adding a New Group

BiasCheck includes a fully automated two-stage gallery builder (`scripts/add_group.py`):

1. Create `groups_config/<group_id>.json` (see any existing file in `groups_config/` as a template).
2. Fetch 2 cross-broadcast 720p solo fancams per member and build both HD (`r50`) & Lite (`mbf`) self-cleaned centroids:

```bash
.venv/bin/python scripts/add_group.py --fetch groups_config/<group_id>.json
.venv/bin/python scripts/add_group.py --build groups_config/<group_id>.json
```

3. Visually inspect `data_groups/<group_id>/review_<group_id>.jpg` to verify zero mislabeled fancams, remove temporary videos (`rm -rf data_groups/*/videos`), and rebuild the extension with `npm --prefix extension run package`.

---

## Repository Layout

```text
biascheck/
├── extension/                 # Chrome MV3 extension (TypeScript + Vite + onnxruntime-web)
│   ├── public/galleries/      # 51 group dual-model centroids + groups.json registry
│   ├── public/icons/          # Anti-aliased PNG icons (16, 32, 48, 128px)
│   ├── public/THIRD_PARTY_NOTICES.txt # Bundled OSS & model weight notices
│   ├── scripts/               # build.mjs & package.mjs (CWS zero-CDN & eval audit + ZIP packager)
│   ├── src/                   # background/, content/, offscreen/ (worker), popup/, shared/
│   └── tests/                 # Vitest numeric parity suite + committed fixtures
├── groups_config/             # Declarative member metadata & fancam search configs (51 groups)
├── scripts/add_group.py       # Automated yt-dlp fancam discovery, self-cleaning & review sheet CLI
├── phase0/                    # Cross-era ILLIT benchmark & Opset-13 QDQ INT8 quantization scripts
├── LICENSE                    # MIT License (code only; excludes InsightFace non-commercial weights)
├── PRIVACY.md                 # Chrome Web Store Privacy Policy (100% local, zero data collection)
├── PRD.md                     # Product Requirements Document (v0.3)
└── PROGRESS.md                # Single source of truth: Decision Log, benchmarks & roster metrics
```

---

## Documentation

- **[PRD.md](PRD.md)** — Product vision, user flow, architecture, and roadmap.
- **[PROGRESS.md](PROGRESS.md)** — Authoritative Decision Log, Phase 0/0.5 accuracy & latency benchmarks, and 51-group gallery audit table.
- **[PRIVACY.md](PRIVACY.md)** — Chrome Web Store Privacy Policy detailing local-only transient frame processing and zero data collection.
- **[LICENSE](LICENSE)** & **[THIRD_PARTY_NOTICES.txt](extension/public/THIRD_PARTY_NOTICES.txt)** — Source code MIT license and third-party / pretrained model attributions.

---

## Privacy & Model Attribution

- **Zero Data Collection**: BiasCheck targets Chrome 116+ (`minimum_chrome_version: "116"`) and requests only `activeTab`, `offscreen`, `storage`, and `https://www.youtube.com/*`. No frames, biometrics, browsing history, or telemetry leave your device. See [PRIVACY.md](PRIVACY.md).
- **License & Model Notice**: BiasCheck's source code is released under the [MIT License](LICENSE). The bundled ONNX weights (`det_10g`, `w600k_r50`, `det_500m`, `w600k_mbf`) are derived from [InsightFace](https://github.com/deepinsight/insightface) / WebFace600K pretrained models, which are explicitly excluded from the MIT License and restricted to **non-commercial research and personal use only**. Commercial monetization requires replacing these weights with commercially licensed or custom-trained face models. See [extension/public/THIRD_PARTY_NOTICES.txt](extension/public/THIRD_PARTY_NOTICES.txt).
