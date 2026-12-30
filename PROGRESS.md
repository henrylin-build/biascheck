# BiasCheck — 開發進度與實驗紀錄 (PROGRESS)

> **目前階段：** Phase 1 MVP ＋ 多團自動建庫管線完成（已通過 Chrome + YouTube 實機驗證）
> **最後更新：** 2026-12-30
> **目前支援團體：** `ILLIT`（5 人）、`TUIDE`（7 人）、`IVE`（6 人）

---

## 1. 總覽進度表

| 階段 | 目標 | 狀態 | 核心產出 / 驗證結果 |
| --- | --- | --- | --- |
| **Phase 0** | 演算法跨時期準確率驗證（ILLIT） | ✅ 完成 | 零洩漏跨時期測試（150 單人幀 + 24 多人幀）；驗證 `det_10g + w600k_r50` + 自清庫 `centroid` 可辨臉準確率達 **~93–94%** |
| **Phase 0.5** | 模型量化與普通電腦效能評估 | ✅ 完成 | QDQ INT8 體積縮減 **78%**（167.8 MB → **36.3 MB Gzip**），準確率無損且可直接共用 FP32 向量庫 |
| **Phase 1** | Chrome MV3 Extension MVP | ✅ 完成 | TypeScript + Vite + `onnxruntime-web/webgpu`；Vitest 6/6 數值對拍通過；**YouTube 實機實測準確率達標** |
| **Phase 1.5** | 全自動多團建庫 CLI ＋ 首批多團擴充 | ✅ 完成 | `scripts/add_group.py` 上線；完成 **TUIDE (7人)** 與 **IVE (6人)** 建庫與人工審核圖驗證；加入防誤判鎖團與播放器內 1-click 切團 |
| **Phase 2** | 遠端 CDN 載入、主力 15 團擴充、Live 訪談模式與商店上架 | ⬜ 待開始 | 模型外置按需快取、遠端 `groups.json` 同步、2–4 FPS 綜藝名牌模式、Screen Time 內容引流工具 |

---

## 2. 已完成階段詳情與實測數據

### Phase 0：ILLIT 零洩漏跨時期基準測試（2026-12-30）
- **測試設計**：以 2024 春季出道期（`Magnetic` + `Lucky Girl Syndrome` 個人直拍，共 125 幀）建立向量庫，直接評測 7 個月後秋季回歸（`Cherish (My Love)` 個人直拍 150 幀＋4 支多人同框影片 24 幀，涵蓋白紗黑長直與 Iroha 黑髮染亮粉紅髮）。
- **關鍵實驗結果**（詳見 `phase0/outputs/benchmark_report.json` 與 `phase0/outputs/report.html`）：
  - `det_10g + w600k_r50`（自清庫 `centroid`）：偵測率 **100% (150/150)**、原始 Top-1 **89.3%**（排查 16 張誤判圖後，其中 3 張為他團員走進鏡頭前方且模型認對、2 張為非人臉／手臂全遮擋，實質可辨臉約 **93–94%**）、Margin **`+0.187`**；門檻 `≥ 0.30` 精準度 **95.1%**，`≥ 0.40` 達 **98.9%**。
  - **重大發現**：單一自清庫質心（`centroid`）在所有模型上全面勝過多原型（`kmeans_3/5`、`all_max`），同時讓單團 JSON 從 ~1.7 MB 驟降至 **~23 KB**。

### Phase 0.5：FP16 / Static QDQ INT8 量化驗證（2026-12-30）
- 針對 `w600k_r50.onnx`（原 opset 11）升級 opset 13 並以真實 ILLIT 參考臉校準 per-channel Static QDQ INT8（腳本 `phase0/quantize_and_bench.py`，結果 `phase0/outputs/quantization_benchmark.json`）：

| 模型組合 | 磁碟大小 | Gzip 下載量 | 偵測率 | Top-1 準確率 | 共用 FP32 庫 (`xFP32`) | Margin | 5人同框 多核 / 單核 CPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `det10g + r50` (FP32) | 182.4 MB | 167.8 MB | 150/150 | 89.3% | — | +0.187 | 130 ms / 292 ms |
| **`det10g_int8 + r50_int8`** | **46.1 MB** | **36.3 MB** | 149/150 | **89.3%** | **90.6%** | **+0.183** | **94 ms / 280 ms** |
| `det10g_fp16 + r50_fp16` | 91.3 MB | 81.8 MB | 150/150 | 90.0% | 90.0% | +0.187 | 153 ms / 314 ms |
| `sc_mbf` (FP32 Lite) | 15.4 MB | 14.3 MB | 149/150 | 85.9% | — | +0.133 | 20 ms / 36 ms |

### Phase 1：Chrome MV3 Extension MVP（2026-12-30）
- 完整建立 `extension/` 專案（TypeScript + Vite 自訂多入口建置 `extension/scripts/build.mjs`）：
  - **數值對拍測試（`extension/tests/parity.test.ts`）**：`6/6 PASS`（TS 版 Umeyama 5 點仿射與 Python SVD 誤差 `< 1e-4`、匈牙利與 `scipy` 完全一致、SCRFD 解碼與多團詞邊界比對通過）。
  - **ORT-Web Smoke Test**：全部 4 個 ONNX 模型於 `onnxruntime-web` WASM 實測零錯誤通過；修正 `onnxruntime-web/webgpu` 對應 `ort-wasm-simd-threaded.asyncify.{wasm,mjs}` 產物，並移除重複 WASM 檔案。
  - **實機驗收**：載入 `extension/dist` 至 Chrome 實測 YouTube 影片，用戶確認辨識準確率已達可用水準。

### Phase 1.5：自動化加團管線 + TUIDE & IVE 擴充（2026-12-30）
- 建立可複用 CLI：`scripts/add_group.py`（`--fetch` 與 `--build` 分離，內建兩兩成員相似度 `< 0.55` 健檢門檻與人工審核縮圖）。
- **TUIDE（7 人）**：自動抓取 14 支 KBS/SBS/M2/Studio Choom 4K 直拍，7/7 通過健檢（最高成員間相似度 `0.409`），產出 `tuide_r50.json` / `tuide_mbf.json`（各 32.9 KB），審核圖 `data_groups/tuide/review_tuide.jpg` 全數精準。
- **IVE（6 人）**：自動抓取 12 支官方 4K 直拍，最高成員間相似度 `0.398`，產出 `ive_r50.json` / `ive_mbf.json`（各 28.3 KB），審核圖 `data_groups/ive/review_ive.jpg` 全數精準。
- **多團 UX 強化**：`groups.ts` 加入短英文詞邊界保護（防 `IVE` 誤判 `live/five`）＋ `content.ts` 播放器狀態條新增 1-click 切團下拉選單。

---

## 3. 關鍵架構決策與修正紀錄（Decision Log）

| 項目 | 原始提案 | 實測證據 / 發現 | 最終定案 |
| --- | --- | --- | --- |
| 影格擷取方式 | 全面使用 `captureVisibleTab()` | `captureVisibleTab` 會截進控制列／字幕、受視窗解析度限制且按鈕觸發無 `activeTab` 權限 | 優先 `<video>` 直接 `drawImage` 取純淨原畫質；僅 DRM 錯誤時降級 `captureVisibleTab` |
| 成員向量策略 | 保留多原型（3–5 群或 25 條向量） | 跨時期實測多原型放大負樣本誤判，單一自清庫質心準確率與 Margin 全面勝出 | **自清庫單一質心（`centroid`）**，單團僅 23–33 KB |
| 主力辨識模型 | 僅用 `buffalo_sc`（15 MB） | 染髮／側臉／切邊時 `mbf` 明顯掉分；QDQ INT8 壓縮 `r50` 後僅 36.3 MB Gzip 且無損精度 | 預設 **HD（`det_10g_int8 + r50_int8`）**＋提供 **Lite（`sc_mbf`）** 雙檔切換 |
| 記憶體保護 | 常駐 Offscreen 記憶體 | 8GB 普通筆電長期常駐推論頁易觸發 Swap 或 OOM | **閒置 3 分鐘自動 `session.release()` 並關閉 Offscreen Document（0 MB）** |
| 即時追蹤 | 討論是否做 30fps 全程畫框 | 普通筆電純 WASM 必卡爆，且快切 MV 方框飄移感差 | Phase 1 專注 **Pause-to-ID**；Phase 2 僅針對訪談／綜藝評估 **2–4 FPS 追蹤＋自動熔斷** |

---

## 4. 常用開發指令速查

```bash
# 1. 新增一個新團（先建立 groups_config/<id>.json）
.venv/bin/python scripts/add_group.py --fetch groups_config/<id>.json
.venv/bin/python scripts/add_group.py --build groups_config/<id>.json
# 檢查 data_groups/<id>/review_<id>.jpg 確認無抓錯人

# 2. 檢查型別、跑 Python 對拍單元測試並重編 Chrome 插件
npm --prefix extension run typecheck && npm --prefix extension run test && npm --prefix extension run build

# 3. Chrome 載入測試
# 開啟 chrome://extensions/ -> 開發人員模式 -> 載入未封裝項目 -> 選取 extension/dist
```

---

## 5. 下一步待辦（Phase 2 Backlog）

- [ ] **實測 TUIDE & IVE 真實 YouTube 團體舞台／MV**，驗證多團自動辨識與 1-click 切團體感。
- [ ] **擴充核心 10–15 團**：`aespa`、`LE SSERAFIM`、`NewJeans`、`BABYMONSTER`、`NMIXX`、`KISS OF LIFE`、`MEOVV`、`KATSEYE`、`RIIZE`、`TWS`、`ZEROBASEONE`、`BOYNEXTDOOR`。
- [ ] **模型外置與遠端團單同步（上架 Chrome Web Store 前置）**：將 ONNX 模型改由 Cloudflare R2 / GitHub Releases 按需下載至 `Cache API / IndexedDB`，安裝包瘦身至 `< 2 MB`；`groups.json` 改遠端每日更新。
- [ ] **跨團合作舞台合併比對**：標題命中多個團體時自動合併向量查詢。
- [ ] **（可選）訪談用 2–4 FPS Live 名牌模式**：加入輕量追蹤、多幀投票與效能熔斷開關。
- [ ] **（可選）Screen Time 鏡頭秒數統計腳本**：用於社群短影音／圖表自然導流。
