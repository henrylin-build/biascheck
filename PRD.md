# BiasCheck — Product Requirements Document (PRD)

> **版本：** v0.4（與 Phase 1.8 51 隊滿編、Phase 1.9 YouTube Shorts 原生支援與跨團 Cha 辨識現況同步定稿）
> **最後更新：** 2027-01-02
> **產品形態：** YouTube 原生 Chrome Extension（Manifest V3）＋ 全自動多團建庫管線
> **⚠️ 單一真實來源規則：** 實作細節與架構定案若有衝突，**一律以 [PROGRESS.md](PROGRESS.md) 的 Decision Log 為準**；後續微調僅需維護 `PROGRESS.md`。

---

## 1. 背景與痛點

K-Pop 團體（特別是四、五代男女團）高度統一的妝造（臥蠶、水光唇、強柔光濾鏡）、頻繁更換髮色與瀏海，加上打歌舞台與 MV 常見的 0.5 秒高頻切鏡，導致路人、新粉甚至老粉在回歸期頻繁「臉盲」。

現有方案的結構性缺陷：
- **跨裝置掃描 App（如 Idol Vision）**：看電腦 YouTube 時還要掏手機掃螢幕或截圖匯入，操作摩擦極大；且採千人大庫檢索，濃妝下誤判率高。
- **純歌詞覆蓋插件（如 Tintpop）**：依賴社群人工標記，無法解決「畫面上這張臉是誰」的視覺辨識需求。
- **通用 VLM / 雲端抓片服務**：未提供參考圖時 VLM 對韓式妝容辨識度極差；後端跑 `yt-dlp`＋GPU 推論不僅面臨 IP 封鎖，流量爆紅時算力賬單會直接失控。

---

## 2. 產品定位與核心價值主張

**BiasCheck** 是一款掛載在 YouTube 播放器上的 **「暫停即認（Pause-to-ID）」零伺服器 AI 擴充套件**：

1. **零切換體驗**：在 YouTube 看片當下按快捷鍵（`Alt + I`）或點擊播放器按鈕，自動暫停並在 1 秒內於畫面上直接標出每位成員名字。
2. **封閉集合高精度**：自動讀取影片標題鎖定單團，把辨識題從「千人海撈針」降維成「5–9 選 1」，再以匈牙利演算法強制同畫面不重複配對。
3. **100% 端側推論、零伺服器算力費**：模型與推論完全在用戶瀏覽器本機（WebGPU / WASM）執行，不上傳任何截圖，隱私安全且爆紅也不產生雲端算力成本。
4. **破除「兩天卸載」留存死穴（長期定位）**：認人插件本身作為免費口碑鉤子，搭配同套辨識引擎延伸「MV / 舞台鏡頭秒數統計（Screen Time）」社群內容產出與「綜藝低頻 Live 名牌模式」拉高傳播與回訪。

---

## 3. 目標用戶與核心使用情境

### 目標用戶
- 剛入坑某團或剛刷到新出道團體（例如 7 人新人團 TUIDE）的 K-Pop 路人與新粉。
- 關注多團回歸、常在換髮色／換妝造後一時認不出來的一般 K-Pop 觀眾。
- K-Pop 內容創作者／剪輯師（未來延伸至 Screen Time 統計與 Reaction 影片）。

### 核心用戶旅程（Core User Flow）
1. **觸發認人**：用戶在 YouTube 觀看 MV、打歌舞台、直拍、訪談或 **YouTube Shorts**，點選播放器控制列按鈕（Shorts 為右側動作列 `BiasID` 圓形按鈕）或按 `Alt + I`。
2. **自動暫停與鎖團**：影片自動暫停；系統依影片標題、頻道 `@handle`、Shorts Hashtags 與原聲標籤自動偵測團名（單團鎖定，或跨團 Dance Challenge 自動合併 2–4 團；Shorts 另預設開啟 51 團全庫跨團補搜）。
3. **原畫質辨識與呈現**：優先鎖定可見 `#movie_player` / Shorts `<video>` 直接抽取原畫質純淨影格（避開隱藏預覽與迷你播放器，黑畫面或 DRM 自動降級 `captureVisibleTab`），在畫面上框出人臉與浮動名牌（單團顯示個人代表色、多團自動以同團同色呈現並附團名標籤；擁擠或 9:16 窄畫面自動錯開防重疊）：
   - **三段式誠實信心 UI**：高信心（`≥ 0.40`）顯示 `NAME` 實線框；中信心（`0.30–0.40`）顯示 `NAME?` 虛線框；低信心（`< 0.30`）**預設隱藏不顯示**（避免伴舞／主持人干擾畫面；僅於 Popup 的 `Advanced` → `Show Unmatched Faces` 手動開啟灰色 `Unknown` 除錯框）。
4. **成員小卡與互動**：滑鼠移至或點擊釘選名牌顯示成員小卡（藝名、韓文名、出生年、國籍、信心度、Top-2 候選），並支援依各自所屬團體一鍵 **`★ Set as Bias`** 收藏。
5. **快速修正與退出**：狀態條提供 **1-click 切團下拉選單（含 `All 51 Groups (Cross-Group / Cha)` 全庫模式）**；按下播放、拖曳進度條、滾動切換 Shorts 或按 `Esc` 立即清除覆蓋層，完全不干擾觀影。

---

## 4. 功能需求規劃

### Phase 1 / 1.5 / 1.8 / 1.9（MVP、防死鎖重構、51 隊滿編、Shorts 與跨團 Cha — 已完成）
- [x] **YouTube 播放器整合**：注入控制列按鈕、監聽 `Alt + I` / `Esc`、相容 YouTube SPA 切頁，並預設隱藏 `Unknown` 伴舞框。
- [x] **原畫質影格擷取與座標對齊**：優先鎖定可見 `#movie_player` / Shorts `<video>` 直接 `drawImage`（上限 1280px），黑畫面或 DRM 內容自動降級 `chrome.tabs.captureVisibleTab()`；完整支援 21:9 黑邊、直拍、劇院模式與全螢幕自適應重算座標。
- [x] **獨立 Web Worker 推論引擎（防死鎖架構）**：Offscreen Document 僅作輕量轉發代理，所有推論與 `OffscreenCanvas` 影像對齊全數跑在獨立 **`inference-worker.js`**，使用標準 **`onnxruntime-web`（JSEP，本地 `ort/` 無外部 CDN）** 搭配**嚴格循序模型載入**與 20 秒超時保護（嚴禁改回 `onnxruntime-web/webgpu` Asyncify 或在 Offscreen 主執行緒 `Promise.all` 並發載入，避免 Emscripten 死鎖與 Popup 凍結）。
  - **Auto 模式引擎分流**：INT8 量化 HD 模型走 **WASM SIMD**（避開 WebGPU QDQ 編譯卡頓）；FP32 Lite 模型優先 **WebGPU** 並自動降級 WASM。
  - **記憶體自動歸零**：閒置 3 分鐘自動釋放模型與關閉 Offscreen Document（回復 0 MB RAM）。
- [x] **對外友善 Popup 控制面板**：
  - **HD (Best Accuracy)**：`det_10g_int8_qdq` + `w600k_r50_int8_qdq`（~46 MB 磁碟 / 36.3 MB Gzip，跨回歸期最高準確率）。
  - **Lite (Ultra Fast)**：`det_500m` + `w600k_mbf`（~15.4 MB，低配純 WASM 筆電極速備援）。
  - **Reaction Video Mode**：允許同畫面重複配對同一成員（支援雙分割畫面 Reaction 影片）。
  - **Advanced 折疊選單**：Acceleration（Auto / WebGPU / WASM）、Show Unmatched Faces（預設關閉）、最近一次推論耗時與引擎遙測顯示。
- [x] **v1 全離線 Chrome Web Store 打包策略（已定案）**：Chrome Web Store ZIP 上限為 2 GB，v1 明確採 **100% 離線全內建 ZIP**（內建本地 ORT JSEP WASM/MJS ＋ HD/Lite 雙模型 ＋ 51 團雙向量庫 ＋ `icon{16,32,48,128}.png` ＋ `THIRD_PARTY_NOTICES.txt`，總體積僅 **58.49 MB**、125 個實質檔案），`npm run package` 靜態稽核確保零外部 CDN 連結、manifest 入口檔完整、零自研腳本 `eval()`/`new Function()` 與 `minimum_chrome_version: "116"`，徹底避開 CWS「Remotely Hosted Code」自動退件地雷，並可直接主打「100% 離線、零資料上傳」。
- [x] **51 隊主力團庫建置與自動化管線**：`scripts/add_group.py`（720p 雙線並行抓取 ＋ 解析度自適應人臉門檻 ＋ 短名/子字串詞邊界防誤擋）已完成第一版全數 **51 隊（30 女團 ＋ 1 混聲 `ALLDAY PROJECT` ＋ 20 男團，共 350 名偶像，含 24 人 `tripleS`）** 建庫並逐一通過人工縮圖審核零抓錯。
- [x] **YouTube Shorts 原生支援與跨團 Cha（2–3+ 團）辨識（Phase 1.9）**：
  - Shorts 右側動作列原生注入 `BiasID` 圓形按鈕（含浮動 FAB 降級）、防裁切高層級 `overlayHost`、滑動換片自動清理，並抓取 Hashtags、`@handle` 與原聲音樂歸屬提升自動鎖團命中率。
  - `detectGroupsFromTitle()` 支援多團標題自動合併（上限 4 團）；`MultiGroupMatcher` 以 `(groupId, member)` 複合鍵與分隊家族 `canonicalId` 解決跨團同名與跨分隊同人（`MARK` / `HAECHAN`）衝突；Shorts 預設開啟懶載入 51 團全庫跨團補搜（具高門檻、Margin 護欄、壓倒性覆寫與主場空位回收），並於 Toast / Popup 提供 `All 51 Groups (Cross-Group / Cha)` 模式。
  - 多團畫面改採同團同色分組（含團名標籤著色），並以 `pillLayout.ts` 自動錯開 9:16 窄畫面或多人舞台重疊名牌（優先翻至臉框另一側，超密集隊形分層抬高並繪製引導線）。

### Phase 2（商店上架、留存升級與未來選配 — 規劃中）
- [ ] **Chrome Web Store v1 正式上架**：使用已通過零 CDN 與 `eval`/`new Function` 稽核的全離線 ZIP（58.49 MB，125 個實質檔案）送審上架（Repo 已轉 Public，[PRIVACY.md](PRIVACY.md)、[LICENSE](LICENSE)、`THIRD_PARTY_NOTICES.txt` 與 `cws_assets/` 5 張無版權圖文素材均已就緒）。
- [ ] **新團／回歸擴充**：持續新增 51 隊以外的新出道／回歸團。
- [ ] **低頻 Live 名牌模式（Beta，2–4 FPS）**：專為團體訪談／綜藝設計，採「輕量追蹤＋每秒辨識＋多幀投票＋超時自動熔斷降頻」，確保 8GB 普通筆電絕不卡死。
- [ ] **社群內容引流引擎（Screen Time 統計）**：離線 CLI 批次跑新歌 MV / 打歌舞台的精準鏡頭秒數分配圖，用於 Threads / X / Reels 自然導流。
- [ ] **（未來選配 — Optional Slim Build）遠端團庫與按需模型下載**：v1 維持全離線 ZIP 不拆檔；僅當未來擴充至數百團或引入更大模型時，才視需要啟用 `inference.worker.ts` 預留的 `VITE_MODEL_CDN_BASE` + `Cache API` 按需下載與遠端 `groups.json` 同步（且不得遠端載入任何 `.js` / `.wasm` 程式碼）。

---

## 5. 技術架構與演算法規格

### 5.1 MV3 四層隔離架構（含獨立推論 Worker）
```
YouTube 頁面 (Content Script, IIFE)
  ├─ 暫停影片、鎖定可見 #movie_player / Shorts 抽幀（黑畫面/DRM 降級 visibleTab）
  ├─ 疊加黑邊感知覆蓋層、同團配色與防重疊名牌（pillLayout.ts）、Hover 小卡、1-click 切團／全庫條
  ↓ chrome.runtime.sendMessage（附 20 秒超時保護）
調度中樞 (Background Service Worker, ESM)
  ├─ 管理 Offscreen Document 生命週期（懶建立 + 閒置 3 分鐘關閉）
  ├─ 處理 Alt+I 快捷鍵、captureVisibleTab 備援、儲存遙測
  ↓ chrome.runtime.sendMessage
輕量轉發層 (Offscreen Document, offscreen.ts)
  ├─ 解析 chrome.runtime.getURL 本地模型/WASM/向量路徑，轉送給獨立 Worker
  ↓ Worker.postMessage（不阻塞擴充主執行緒與 Popup UI）
推論引擎 (Dedicated Web Worker: inference-worker.js, 標準 onnxruntime-web JSEP)
  ├─ 嚴格循序初始化 det → rec Session + 序列任務佇列（防 Asyncify 死鎖）
  ├─ Auto 引擎分流：INT8 HD 走 WASM SIMD；FP32 Lite 優先 WebGPU（自動降級 WASM）
  ├─ SCRFD (640×640) 人臉偵測與 5 點關鍵點解碼 + NMS
  ├─ 5 點 Umeyama 仿射變換（OffscreenCanvas 硬體加速對齊至 112×112）
  └─ ArcFace 512 維 L2 提取 + 多團複合鍵比對器 + Dummy 欄位匈牙利 1-to-1 配對（Shorts 支援懶載入 51 團全庫補搜）
```

### 5.2 關鍵演算法定案（經 Phase 0 實證）
- **自清庫單一質心（Self-Cleaned Centroid）取代多原型（Multi-prototype）**：經 150 幀跨時期實測，剔除離群幀後將 20–30 張多角度向量做 L2 平均，準確率與 Margin 全面勝過 `kmeans_3/5` 與 `all_max`，且單團向量體積僅 **18.8–112.8 KB**（視 4–24 人數而定）。
- **靜態 QDQ INT8 量化（Opset 13 per-channel）**：`det_10g + w600k_r50` 從 182.4 MB 壓至 46.1 MB（Gzip **36.3 MB**），跨時期準確率 **無損（89.3% / 共用 FP32 庫達 90.6%）**，且與 FP32 向量庫直接相容（餘弦保真度 `0.9837`），全平台只需維護一套 FP32 建庫向量。
- **Dummy 欄位匈牙利去重**：在 `N × M` 相似度矩陣右側補 `N` 個數值為 `threshold` 的虛擬未知欄，確保低於門檻的伴舞或模糊臉絕不會搶佔成員名額或扭曲其他人的配對。

---

## 6. 非功能性需求、隱私與合規邊界

- **普通電腦友善度（以 8GB RAM 內顯筆電為基準）**：
  - 推論目標：WebGPU `< 500 ms`；純 WASM 降級時 Lite 模式 `< 350 ms`。
  - 記憶體控制：HD INT8 運作峰值控制在 `~150–250 MB`，閒置 3 分鐘自動釋放回 `0 MB`。
  - 嚴格不做 30fps 全程即時推論，避免拖垮一般筆電與造成畫面掉幀。
- **隱私與權限最小化**：
  - 鎖定 Chrome 116+（`minimum_chrome_version: "116"`），僅申請 `activeTab`（`captureVisibleTab` 降級截圖必需）、`offscreen`、`storage` 與 `https://www.youtube.com/*`（不申請 `<all_urls>`），`web_accessible_resources` 僅開放 `galleries/groups.json`。
  - 所有影像均在用戶本機暫態處理，不回傳伺服器、不收集任何用戶生物特徵；套件僅儲存不可逆的 512 維公開藝人數學質心向量，不儲存也不分發任何藝人版權照片（詳見 [PRIVACY.md](PRIVACY.md)）。
- **法務與開源授權提醒**：
  - 專案原始碼採 MIT 授權（見 [LICENSE](LICENSE)）；隨包提供 [THIRD_PARTY_NOTICES.txt](extension/public/THIRD_PARTY_NOTICES.txt) 完整標示 `onnxruntime-web`（MIT）與預訓練權重條款。
  - 目前使用之 InsightFace / WebFace600K 官方預訓練權重（`det_10g` / `w600k_r50` / `det_500m` / `w600k_mbf`）標註為 **Non-Commercial（非商業用途）**，明確排除於 MIT 授權之外。免費開源／個人工具／驗證階段無虞；若未來啟動商業收費模式，須替換為可商用授權之開源人臉權重或自訓模型。
