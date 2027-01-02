# Chrome Web Store Listing & Review Submission Sheet — BiasCheck

Ready-to-paste fields for the [Chrome Web Store Developer Dashboard](https://chrome.google.com/webstore/devconsole).

---

## 1. Package & Store Graphics Checklist

- **Extension ZIP**: `extension/release/biascheck-v0.2.0.zip` (`58.49 MB`, `125` files, `manifest.json` at root, zero external CDNs)
- **Store Icon (`128×128` PNG)**: `extension/public/icons/icon128.png`
- **Screenshots (`1280×800` RGB PNG, no alpha, 100% original copyright-free visuals)**:
  1. `cws_assets/screenshot_1_pause_to_id.png`
  2. `cws_assets/screenshot_2_large_group.png`
  3. `cws_assets/screenshot_3_hover_card.png`
  4. `cws_assets/screenshot_4_popup_offline.png`
  5. `cws_assets/screenshot_5_shorts_cross_group.png`
- **Small Promo Tile (`440×280` RGB PNG, no alpha)**:
  - `cws_assets/promo_small_440x280.png`

---

## 2. Store Listing Tab

### Extension Name (≤ 75 chars)
```text
BiasCheck — K-Pop Pause-to-ID
```

### Short Description / Summary (≤ 132 chars)
```text
Pause any YouTube K-Pop video to identify group members 100% locally in your browser — 51 groups, 350 idols, zero uploads.
```

### Detailed Description
```text
Ever paused a K-Pop music video, comeback stage, or fancam and wondered "wait — which member is that?"

BiasCheck adds one-click Pause-to-ID member recognition directly inside YouTube Watch and YouTube Shorts. Press Alt+I (or click the BiasCheck viewfinder icon in the YouTube player bar / the BiasID button on Shorts) to pause the video and tag every visible member on screen in under a second — 100% locally in your browser with zero cloud servers and zero image uploads.

✨ KEY FEATURES
• 51 K-Pop Groups · 350 Idols Built In
  Covers 30 Girl Groups (including full 24-member tripleS), Co-Ed (ALLDAY PROJECT), and 20 Boy Groups — including ILLIT, IVE, aespa, LE SSERAFIM, NewJeans, NMIXX, TWICE, BLACKPINK, BABYMONSTER, Hearts2Hearts, MEOVV, Stray Kids, ENHYPEN, TXT, SEVENTEEN, BTS, ZEROBASEONE, RIIZE, BOYNEXTDOOR, TWS, NCT WISH, ATEEZ, NCT DREAM, NCT 127, EXO, and more.
• Native YouTube Shorts & Cross-Group Dance Challenge ("Cha") Support
  Automatically merges 2–4 groups mentioned in titles, hashtags, @handles, or Shorts audio tags, and runs a smart local cross-group fallback across all 51 groups on Shorts so multi-group collaborations are tagged cleanly with same-group colors and anti-overlap nameplates.
• Closed-Set Accuracy + 1-to-1 Matching
  Uses closed-set Hungarian matching so the same member is never labeled twice and backup dancers won't steal member slots — plus a manual "All 51 Groups (Cross-Group / Cha)" mode when a video has no group name in the title.
• Hover Member Mini-Card & ★ Set as Bias
  Hover any nameplate to view the member's Korean name, birth year, nationality, Top-2 match scores, and star your Bias locally.
• Dual On-Device Modes (HD & Lite)
  - HD (Best Accuracy): Quantized INT8 neural models running on WASM SIMD for cross-era stage & hair-color changes.
  - Lite (Ultra Fast): Lightweight WebGPU-accelerated models for instant scans on any laptop.
• Reaction Video Mode
  Toggle duplicate matching for split-screen reaction videos where the same idol appears twice.
• 100% Offline, Private & Lightweight
  All models and mathematical centroids are bundled inside the extension. Zero external CDNs, zero analytics, zero data sent off your device — and models automatically unload after 3 minutes of inactivity (0 MB idle RAM).

⌨️ SHORTCUTS
• Alt + I — Pause & Identify members on the active YouTube video
• Esc (or press Play) — Clear face labels immediately

🔒 PRIVACY
BiasCheck processes video frames strictly in volatile local browser memory and discards them immediately after rendering labels. No personal data, biometrics, watch history, or frames ever leave your device.
```

### Category & Language
- **Category**: `Entertainment` (or `Fun`)
- **Language**: `English`
- **Homepage URL**: `https://github.com/henrylin-build/biascheck`
- **Support URL**: `https://github.com/henrylin-build/biascheck/issues`

---

## 3. Privacy Practices Tab

### Privacy Policy URL
```text
https://github.com/henrylin-build/biascheck/blob/main/PRIVACY.md
```

### Single Purpose Description
```text
BiasCheck identifies and labels K-Pop group members on the active YouTube video frame when explicitly invoked by the user, performing all inference 100% locally inside the browser.
```

### Permission Justifications

- **Host permissions (`https://www.youtube.com/*`)**:
```text
Used exclusively on YouTube pages to inject the BiasCheck trigger button into the YouTube player control bar, read the active video title/channel to auto-select the target K-Pop group, capture the paused video frame locally, and render member nameplate overlays above the video player.
```

- **`activeTab`**:
```text
Required by Chromium for the local-only chrome.tabs.captureVisibleTab fallback when DRM or browser canvas restrictions prevent direct <video> frame extraction upon explicit user invocation (Alt+I or toolbar popup click). Captured frames stay strictly in local volatile memory and are never transmitted.
```

- **`offscreen`**:
```text
Required in Manifest V3 to host an isolated Offscreen Document and dedicated Web Worker running bundled ONNX Runtime Web (WASM SIMD / WebGPU) models locally without being blocked by YouTube's Content Security Policy or freezing the YouTube page/popup UI. The Offscreen Document automatically closes after 3 minutes of inactivity to release RAM.
```

- **`storage`**:
```text
Used strictly to persist local user preferences on-device (HD/Lite quality mode, hardware acceleration choice, manual group override, Reaction Video Mode, Show Unmatched Faces debug toggle, starred Bias names, and in-session scan latency telemetry).
```

- **Are you using remote code?**
  - Select: **No, I am not using remote code**

- **Data Usage Certifications**:
  - Check **NO** user data types collected.
  - Check all 3 compliance certifications (not sold to third parties, not used for purposes unrelated to core functionality, not used for creditworthiness/lending).

---

## 4. Reviewer Notes (Test Instructions — Optional Box at Bottom of Privacy Tab)

```text
HOW TO TEST:
1. Open any YouTube K-Pop group performance, music video (https://www.youtube.com/watch), or dance challenge Short (https://www.youtube.com/shorts) — for example, search "ILLIT Magnetic 4K fancam" or "SEVENTEEN MAESTRO stage".
2. Click the BiasCheck viewfinder icon in the YouTube player bottom-right controls (or the circular "BiasID" button in the Shorts action bar), click the BiasCheck extension toolbar icon -> "Pause & Identify (Alt+I)", or press Alt+I.
3. The video pauses automatically and BiasCheck renders colored member nameplates locally within ~1 second. Hover or click any nameplate to see the member card and "Set as Bias" button. Press Play, swipe to another Short, or press Esc to dismiss.

TECHNICAL NOTE ON BUNDLED ONNX RUNTIME:
All inference models, group embeddings, and onnxruntime-web@1.21.0 JSEP WASM/MJS binaries are bundled locally inside this package (zero external CDN requests; works offline in airplane mode). The standard onnxruntime-web JSEP Emscripten runtime contains an inert embind `new Function` reference that is never invoked under our strict MV3 CSP (`script-src 'self' 'wasm-unsafe-eval'; object-src 'self'`) and does not load or execute any remote code.
```
