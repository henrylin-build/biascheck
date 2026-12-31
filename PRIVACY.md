# Privacy Policy — BiasCheck

**Effective Date:** December 31, 2026  
**Extension:** BiasCheck — K-Pop Pause-to-ID (Chrome Manifest V3)

---

## Summary

BiasCheck is built to be **100% local, offline, and private**:

- **Zero personal or biometric data collection**
- **Zero network transmission** (no servers, no cloud AI APIs, no analytics, no telemetry uploads)
- **Transient on-device video frame processing only** (frames are discarded immediately after inference)
- **Local-only browser preferences** stored in Chrome's built-in extension storage

---

## 1. How BiasCheck Processes Video Frames

When you explicitly invoke BiasCheck on a YouTube video (by clicking the BiasCheck button in the YouTube player bar, clicking **Identify** in the extension popup, or pressing `Alt + I`):

1. BiasCheck pauses the active YouTube `<video>` element and captures a single still frame locally inside your browser (using direct canvas extraction, or `chrome.tabs.captureVisibleTab` solely as a local fallback when DRM/browser restrictions prevent direct canvas reads).
2. The frame is passed internally within your browser to a local Manifest V3 Offscreen Document and dedicated Web Worker running bundled ONNX models via `onnxruntime-web` (WebAssembly SIMD / WebGPU).
3. Face detection and closed-set matching are computed entirely on your device, and the member labels are rendered as an overlay on the YouTube page.
4. **The captured video frame and all intermediate face embeddings are held only in transient volatile memory for that single request and are immediately discarded once labels are rendered.** They are never written to disk, never saved to storage, and never sent over the network.
5. After 3 minutes of inactivity, BiasCheck automatically unloads its local ONNX models and closes the Offscreen Document to release memory.

---

## 2. Biometric & Facial Recognition Data Disclosure

- **No User Biometrics Collected or Stored:** BiasCheck does **not** identify users, does **not** access your webcam, and does **not** collect, store, build, or transmit biometric identifiers or facial geometry of any user or third party.
- **Bundled Public Artist Centroids Only:** The extension ships strictly with precomputed, irreversible 512-dimensional mathematical centroid vectors for publicly performing K-Pop group members, paired with public stage metadata (stage name, Korean name, birth year, nationality, and display color). No photographs or copyrighted images of artists are bundled or distributed.

---

## 3. Zero Network Activity

All inference runtimes (`onnxruntime-web` JSEP WASM/MJS), ONNX neural network models, and group centroid galleries are bundled locally inside the extension package. BiasCheck:

- Makes **zero** outbound network requests to external servers or CDNs.
- Uses **no** third-party analytics, tracking pixels, advertising SDKs, or remote error-reporting services.
- Never reads, logs, or transmits your YouTube watch history, search history, Google account identity, cookies, or browsing activity.

---

## 4. Local Browser Storage (`chrome.storage`)

BiasCheck uses Chrome's built-in storage APIs solely on your local device:

- **`chrome.storage.local`**: Stores your user-configured preferences — selected model mode (`HD` or `Lite`), acceleration mode (`Auto`, `WebGPU`, or `WASM`), Reaction Video Mode toggle, Show Unmatched Faces toggle, and your locally starred "Bias" member names.
- **`chrome.storage.session`**: Stores transient in-session diagnostic telemetry (last scan latency in milliseconds and active execution backend) solely to display performance info inside the extension popup. This data is automatically cleared when your browser session ends and never leaves your device.

You can clear all stored preferences at any time by removing the extension or clearing extension storage in Chrome.

---

## 5. Chrome Permissions Used

BiasCheck requests only the minimum Manifest V3 permissions required to function on YouTube:

- **`https://www.youtube.com/*` (Host Permission & Content Script):** Allows injecting the player control button, reading the active YouTube video title to auto-detect the K-Pop group, and rendering face label overlays exclusively on YouTube pages.
- **`activeTab`:** Required by Chromium for the local-only `chrome.tabs.captureVisibleTab` fallback when DRM or protected streams prevent direct `<video>` frame extraction upon explicit user invocation.
- **`offscreen`:** Required in Manifest V3 to host the isolated local Web Worker that runs ONNX Runtime Web inference without blocking YouTube or the extension popup.
- **`storage`:** Stores your local extension settings and starred biases inside Chrome.

---

## 6. Children's Privacy

Because BiasCheck collects no personal information whatsoever, it does not knowingly collect personal data from children under 13 (or the applicable age of digital consent in your jurisdiction).

---

## 7. Changes to This Policy & Contact

If future versions of BiasCheck change how data is processed (for example, introducing optional opt-in remote gallery updates), this Privacy Policy will be updated prior to release and any new capabilities will remain clearly disclosed.

For privacy questions or issues, please open an issue in the BiasCheck project repository or contact the developer via the Chrome Web Store support link.
