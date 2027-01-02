# BiasCheck — 開發進度與實驗紀錄 (PROGRESS)

> **目前階段：** Phase 1.9 完成 — **51 隊（350 名偶像）v1 滿編 ＋ YouTube Shorts 原生支援 ＋ 跨團 Cha 自動辨識與名牌防重疊**，準備進入 Phase 2（CWS 商店上架與社群引流）
> **最後更新：** 2027-01-02
> **目前支援團體（51 隊，共 350 名偶像）：**
> - 女團／混聲（31 隊）：`ILLIT`、`TUIDE`、`IVE`、`ALLDAY PROJECT`、`aespa`、`LE SSERAFIM`、`NewJeans`、`NMIXX`、`i-dle`、`BABYMONSTER`、`Hearts2Hearts`、`MEOVV`、`KiiiKiii`、`KISS OF LIFE`、`KATSEYE`、`TWICE`、`BLACKPINK`、`ITZY`、`Red Velvet`、`STAYC`、`izna`、`XG`、`FIFTY FIFTY`、`fromis_9`、`Kep1er`、`UNIS`、`NiziU`、`QWER`、`RESCENE`、`SAY MY NAME`、`tripleS`（24 人）
> - 男團（20 隊）：`Stray Kids`、`ENHYPEN`、`TXT`、`SEVENTEEN`、`BTS`、`ZEROBASEONE`、`RIIZE`、`BOYNEXTDOOR`、`TWS`、`NCT WISH`、`CORTIS`、`KickFlip`、`&TEAM`、`ATEEZ`、`TREASURE`、`THE BOYZ`、`P1Harmony`、`NCT DREAM`、`NCT 127`、`EXO`

---

## 1. 總覽進度表

| 階段 | 目標 | 狀態 | 核心產出 / 驗證結果 |
| --- | --- | --- | --- |
| **Phase 0** | 演算法跨時期準確率驗證（ILLIT） | ✅ 完成 | 零洩漏跨時期測試（150 單人幀 + 24 多人幀）；`det_10g + w600k_r50` + 自清庫 `centroid` 可辨臉準確率達 **~93–94%** |
| **Phase 0.5** | 模型量化與普通電腦效能評估 | ✅ 完成 | QDQ INT8 體積縮減 **78%**（167.8 MB → **36.3 MB Gzip**），準確率無損且可直接共用 FP32 向量庫 |
| **Phase 1** | Chrome MV3 Extension MVP | ✅ 完成 | TypeScript + Vite + `onnxruntime-web`；Vitest 6/6 數值對拍通過；YouTube 實機實測準確率達標 |
| **Phase 1.5** | CWS 上架清理 ＋ 獨立 Worker 防死鎖重構 | ✅ 完成 | 推論搬進獨立 `inference-worker.js`（標準 JSEP ＋ 循序載入，根治 Asyncify 死鎖與 Popup 凍結）；YouTube 隱藏播放器防呆與黑畫面降級；預設隱藏 `Unknown` 伴舞框；`npm run package` 零 CDN 審計通過（**57.82 MB** ZIP） |
| **Phase 1.8** | 51 隊第一版建庫（30 女 + 混聲 + 20 男） | ✅ 完成 (51/51) | **全部 51 隊、350 名偶像全數建庫完成並通過人工縮圖審核零抓錯**（含 24 人 `tripleS`）；Vitest 擴充至 **13/13 全過**；離線 CWS ZIP 總計僅 **58.48 MB**（125 個實質檔案） |
| **Phase 1.9** | YouTube Shorts 原生支援、跨團 Cha 辨識與名牌防重疊 | ✅ 完成 | Shorts 右側動作列原生 `BiasID` 按鈕 ＋ 滑動換片自動清理；`detectGroupsFromTitle` 多團合併 ＋ Shorts 預設懶載入 51 團全庫補搜（5 臉 `< 0.6 ms`、`700 KB` 快取）；多團同色分組與 `pillLayout.ts` 窄畫面名牌錯開；`/swarm audit` 全數 High/Medium 修復並擴充 Vitest 至 **17/17 全過**；CWS ZIP **58.49 MB** |
| **Phase 2** | 商店上架、Live 訪談模式與社群內容引流 | 🚧 上架送審中 | Repo 已轉 Public（公開 `PRIVACY.md` 就緒）、5 張無版權 CWS 商店圖與 `cws_assets/CWS_LISTING.md` 就緒；待審核通過後啟動 2–4 FPS 綜藝名牌模式與 Screen Time 鏡頭秒數統計 |

---

## 2. 51 隊建庫進度追蹤

### 已完成上線（51 / 51 隊，350 名偶像 — 全數通過人工縮圖審核零抓錯）

| 批次 | 團體 | 人數 | 最高成員間相似度 | 單模型向量大小 |
| --- | --- | --- | --- | --- |
| **MVP** | `ILLIT` | 5 | — | 23.5 KB |
| **試跑** | `TUIDE` | 7 | `0.409` | 32.9 KB |
| | `IVE` | 6 | `0.398` | 28.3 KB |
| **Batch 1** | `ALLDAY PROJECT`（混聲） | 5 | `0.397` | 23.6 KB |
| | `aespa` | 4 | `0.432` | 18.9 KB |
| | `LE SSERAFIM` | 5 | `0.262` | 23.6 KB |
| | `NewJeans` | 5 | `0.446` | 23.5 KB |
| | `NMIXX` | 6 | `0.366` | 28.2 KB |
| | `i-dle` | 5 | `0.420` | 23.5 KB |
| **Batch 2** | `BABYMONSTER` | 7 | `0.421` | 33.0 KB |
| | `Hearts2Hearts` | 8 | `0.472` | 37.6 KB |
| | `MEOVV` | 5 | `0.414` | 23.5 KB |
| | `KiiiKiii` | 5 | `0.467` | 23.5 KB |
| | `KISS OF LIFE` | 4 | `0.323` | 18.8 KB |
| | `KATSEYE` | 6 | `0.231` | 28.3 KB |
| **Batch 3** | `TWICE` | 9 | `0.484` | 42.4 KB |
| | `BLACKPINK` | 4 | `0.251` | 18.9 KB |
| | `ITZY` | 5 | `0.339` | 23.6 KB |
| | `Red Velvet` | 5 | `0.309` | 23.5 KB |
| | `STAYC` | 6 | `0.487` | 28.3 KB |
| | `izna` | 6 | `0.376` | 28.2 KB |
| **Batch 4** | `XG` | 7 | `0.531` | 32.9 KB |
| | `FIFTY FIFTY` | 5 | `0.331` | 23.6 KB |
| | `fromis_9` | 5 | `0.361` | 23.5 KB |
| | `Kep1er` | 6 | `0.430` | 28.3 KB |
| | `UNIS` | 8 | `0.419` | 37.7 KB |
| | `NiziU` | 9 | `0.486` | 42.4 KB |
| **Batch 5（女團收尾）** | `QWER` | 4 | `0.405` | 18.9 KB |
| | `RESCENE` | 5 | `0.512` | 23.5 KB |
| | `SAY MY NAME` | 8 | `0.490` | 37.7 KB |
| | `tripleS`（S1–S24 完整體） | 24 | `0.552` | 112.8 KB |
| **Batch 6（男團頂流）** | `Stray Kids` | 8 | `0.484` | 37.7 KB |
| | `ENHYPEN` | 7 | `0.489` | 33.0 KB |
| | `TXT` | 5 | `0.461` | 23.6 KB |
| | `SEVENTEEN` | 13 | `0.480` | 61.2 KB |
| | `BTS` | 7 | `0.459` | 33.0 KB |
| **Batch 7（五代男團）** | `ZEROBASEONE`（9 人完整體） | 9 | `0.527` | 42.4 KB |
| | `RIIZE` | 6 | `0.494` | 28.3 KB |
| | `BOYNEXTDOOR` | 6 | `0.556` | 28.3 KB |
| | `TWS` | 6 | `0.448` | 28.3 KB |
| | `NCT WISH` | 6 | `0.494` | 28.3 KB |
| | `CORTIS` | 5 | `0.467` | 23.6 KB |
| | `KickFlip` | 7 | `0.602` | 33.0 KB |
| | `&TEAM` | 9 | `0.534` | 42.4 KB |
| **Batch 8（三／四代與分隊）** | `ATEEZ` | 8 | `0.499` | 37.6 KB |
| | `TREASURE` | 10 | `0.591` | 47.1 KB |
| | `THE BOYZ`（9 人現役） | 9 | `0.512` | 42.5 KB |
| | `P1Harmony` | 6 | `0.580` | 28.3 KB |
| | `NCT DREAM`（7DREAM） | 7 | `0.412` | 33.0 KB |
| | `NCT 127`（8 人含 MARK） | 8 | `0.402` | 37.7 KB |
| | `EXO`（9 人完整體） | 9 | `0.293` | 42.3 KB |

> ✅ **v1 滿編達陣**：51 隊（30 女團 ＋ 1 混聲 ＋ 20 男團）共 350 名偶像全數建庫完成！

---

## 3. 核心實測數據摘要

### Phase 0 / 0.5：ILLIT 零洩漏跨時期與量化對比（150 幀 Era B 測試集，自清庫單一質心）

| 模型組合 | 磁碟大小 | Gzip 下載量 | 偵測率 | Top-1 準確率 | 共用 FP32 庫 (`xFP32`) | Margin | 5人同框 多核 / 單核 CPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `det10g + r50` (FP32) | 182.4 MB | 167.8 MB | 150/150 | 89.3% | — | +0.187 | 130 ms / 292 ms |
| **`det10g_int8 + r50_int8`** | **46.1 MB** | **36.3 MB** | 149/150 | **89.3%** | **90.6%** | **+0.183** | **94 ms / 280 ms** |
| `det10g_fp16 + r50_fp16` | 91.3 MB | 81.8 MB | 150/150 | **90.0%** | **90.0%** | +0.187 | 153 ms / 314 ms |
| `sc_mbf` (FP32 Lite) | 15.4 MB | 14.3 MB | 149/150 | 85.9% | — | +0.133 | 20 ms / 36 ms |

### Chrome Web Store 離線打包狀態（`npm --prefix extension run package`）
- **輸出檔**：`extension/release/biascheck-v0.2.0.zip`（**58.49 MB**，**125 個實質檔案**（已過濾目錄項），含本地 ORT JSEP WASM/MJS + `inference-worker.js` + HD & Lite 雙模型 + **51 團 350 人雙向量庫** + `icon{16,32,48,128}.png` + `THIRD_PARTY_NOTICES.txt`）
- **合規與安全稽核**：`manifest.json` 設定 `minimum_chrome_version: "116"`、保留 `activeTab`（`captureVisibleTab` 必需）、收斂 `web_accessible_resources` 僅開放 `galleries/groups.json`；`build.mjs` 掃描全部 `.js`/`.mjs` 清除 jsdelivr 殘留；`package.mjs` 驗證零外部 CDN、所有 manifest 入口檔存在、零自研腳本 `eval()`/`new Function()`（並限制 `onnxruntime-web` JSEP Emscripten embind 白名單上限為 `1/1x`）、`icon32.png` 與 `THIRD_PARTY_NOTICES.txt`；根目錄補齊 `PRIVACY.md` 與 `LICENSE`（明列排除 InsightFace 非商用權重）。
- **實機驗收**：已在真實 YouTube 長影片多人舞台（TUIDE 6/6 成員精準框出、伴舞擋在門檻外）與 YouTube Shorts 3 團合跳 Cha（TUIDE + MEOVV + RESCENE 5/5 成員跨團命中＋同團配色＋防重疊排布）完成實機驗證。

---

## 4. 關鍵架構決策與修正紀錄（Decision Log）

| 項目 | 原始提案 / 問題 | 實測證據 / 發現 | 最終定案 |
| --- | --- | --- | --- |
| 影格擷取方式 | 全面使用 `captureVisibleTab()` | 截進 UI 控制列且 YouTube SPA 首頁預覽會藏著隱藏 `.html5-video-player` | 優先鎖定可見 `#movie_player`／Shorts 直接 `drawImage(<video>)`；黑畫面或 DRM 自動降級 `captureVisibleTab` |
| 成員向量策略 | 多原型（3–5 群或 25 條向量） | 跨時期實測多原型放大負樣本誤判，單一自清庫質心全面勝出 | **自清庫單一質心（`centroid`）**，單團 18.8–112.8 KB（4–24 人） |
| v1 發布策略 | 外置 CDN 下載模型 | CWS ZIP 上限 2 GB，全內建雙模型僅 ~58 MB，可主打 100% 離線 | v1 採 **全離線 ZIP**，同時於 `inference.worker.ts` 保留 `Cache API` 外置介面 |
| ORT 死鎖與凍結 | `onnxruntime-web/webgpu` (`asyncify`) + `Promise.all` 跑在 Offscreen 主執行緒 | Asyncify 並發初始化死鎖導致 `Scanning...` 永久卡住且 Popup 無法開啟 | **獨立 `inference-worker.js`（標準 JSEP ＋ 嚴格循序載入）**；Auto 模式下 INT8 HD 走 WASM SIMD、FP32 Lite 優先 WebGPU；加 20s 超時保護 |
| 伴舞未知標籤 | 預設顯示灰色 `Unknown` 框 | 伴舞多的舞台上灰框略顯干擾 | **預設隱藏 `Unknown` 框**（可於 Popup `Advanced` 手動開啟） |
| 建庫加速 | 1080p 單線循序下載 | 6 隊需 18 分鐘 | **720p ＋ 雙線並行下載 ＋ 解析度自適應人臉門檻**，6 隊縮至 ~7 分鐘 |
| CWS 合規與打包加固 | 缺少 `PRIVACY.md` / `LICENSE` / `THIRD_PARTY_NOTICES.txt`、`icon32.png`、`minimum_chrome_version`；128px 圖示鋸齒；`package.mjs` 檔數含目錄項且未掃描 `eval`/`new Function`；`parity.test.ts` 讀 gitignored 檔 | 上架前全面稽核揭露多項 CWS 退件與可重現性風險；且確認 Chromium `captureVisibleTab` 仍需保留 `activeTab` | 補齊 `PRIVACY.md`、`LICENSE`、`THIRD_PARTY_NOTICES.txt`；8x 超採樣重製 `icon{16,32,48,128}.png`（128px 含 16px 透明留白）；設定 `minimum_chrome_version: "116"` 並保留 `activeTab`、移除未使用 WAR `icons/*.png`；加固 `build.mjs`（全 `.js`/`.mjs` 清 CDN）與 `package.mjs`（實質檔數、`eval`/`new Function` 稽核）；刪除過期 `extension/dist.zip`；`parity.test.ts` 改讀入庫夾具並擴至 13 項測試 |
| 小卡 `ResizeObserver` 閃爍 | 滑鼠移上名牌時 `.bc-card` 只閃出 ~15% 半透明鬼影無法彈出 | `renderFacesOverlay` 每次重建 `ResizeObserver` 觸發首幀回呼，形成 60fps 無限重畫迴圈打斷 140ms 淡入 | 同組 `player`/`video` 只綁定一次 `ResizeObserver` 並比對 `observedSizeKey`；新增點擊名牌釘選小卡、`z-index` 提至 `62`（蓋過 YouTube 控制列） |
| CWS 商店無版權圖文素材 | 真實韓團舞台截圖有肖像與廣播版權風險 | 需符合 CWS `1280×800` 與 `440×280` 無透明層（RGB）規範 | 以原創虛構舞台底圖 ＋ 實測 `det_10g` 精準對框合成 4 張 `1280×800` 截圖與 1 張 `440×280` Promo Tile，連同複製貼上文案存於 `cws_assets/`；Repo 轉 Public 提供公開 `PRIVACY.md` URL |
| YouTube Shorts 原生支援 | Shorts 無 `#movie_player .ytp-right-controls`、`#player-container` 有 `overflow: hidden` 且標題常僅有 emoji／Hashtag／原聲標籤 | Overlay 掛在 `.html5-video-player` 內會被 `ytd-reel-player-overlay-renderer` 攔截點擊與裁切；滾動換片複用 `<video>` 易殘留舊框 | 右側動作列注入圓形 `BiasID` 按鈕（含 FAB 降級）；Overlay 與 Toast 改掛高於 `ytd-reel-player-overlay-renderer` 之 `overlayHost` 並攔截 pointer 事件；監聽 `emptied`/`loadedmetadata` 與節流 `MutationObserver` 即時清框；補抓 Shorts Hashtag、`@handle` 與原聲標籤 |
| 跨團 Cha（2–3+ 團）辨識與全庫補搜 | 單團模式遇 3 團合跳會因標題平手歸零；實測 51 團有 13 組撞名藝名，且客串成員（如 IVE WONYOUNG 對 ILLIT MINJU 達 `0.452`）會搶佔主場空位；NCT `HAECHAN` 跨分隊相似度僅 `0.550` | 5 臉比對全庫 350 人僅 `0.55 ms`、`700 KB` Float32 記憶體；分隊家族 `canonicalId` 可準確區分 `nct_*` 同人與 `nmixx`/`triples` 同名 `JIWOO` | `detectGroupsFromTitle()` 自動合併 2–4 團；`MultiGroupMatcher` 採 `(groupId, member)` 複合鍵 ＋ `canonicalId` 同人保護 ＋ Top-K Hungarian 剪枝；Shorts 預設開啟懶載入 51 團補搜（高門檻 `0.42`/`0.50` ＋ Margin `>= 0.05` ＋ `+0.12` 壓倒性覆寫與主場空位回收）；下拉選單新增 `All 51 Groups (Cross-Group / Cha)` |
| 多團配色與窄畫面名牌防重疊 | 跨團時每人各自代表色會在不同團之間撞色；9:16 窄畫面 5 人並排時名牌互相壓疊，且小卡繼承 `white-space: nowrap` 溢出 | 實機 3 團 5 人 Shorts 截圖驗證同團同色與上下錯開可大幅提升可讀性 | 畫面命中 2+ 團時改套 `MULTI_GROUP_PALETTE` 同團同色（含 `.bc-group-tag` 著色）；新增 `pillLayout.ts` 自動水平收邊、優先翻至臉框另一側、超密集隊形分層抬高並附 `--bc-stem-x` 細引導線；小卡改為自動換行並依最終座標獨立調整展開方向 |

---

## 5. 常用開發指令速查

```bash
# 1. 批次新增團體（先建立 groups_config/<id>.json）
.venv/bin/python scripts/add_group.py --fetch groups_config/qwer.json groups_config/rescene.json
.venv/bin/python scripts/add_group.py --build --cleanup groups_config/qwer.json groups_config/rescene.json
# 目視檢查 data_groups/<id>/review_<id>.jpg 確認無抓錯人（加 --cleanup 會自動清除暫存影片）

# 2. 型別檢查 + Python 對拍單元測試 + CWS 審計打包 ZIP
npm --prefix extension run typecheck && npm --prefix extension run test && npm --prefix extension run package
```
