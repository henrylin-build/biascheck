# BiasCheck — 開發進度與實驗紀錄 (PROGRESS)

> **目前階段：** Phase 1.8 — 上架前清理打包完成 ＋ 21 / 51 隊建庫上線（頭 20 女團 ＋ ALLDAY PROJECT 全部完成）
> **最後更新：** 2026-12-30
> **目前支援團體（21 隊）：** `ILLIT`、`TUIDE`、`IVE`、`ALLDAY PROJECT`、`aespa`、`LE SSERAFIM`、`NewJeans`、`NMIXX`、`i-dle`、`BABYMONSTER`、`Hearts2Hearts`、`MEOVV`、`KiiiKiii`、`KISS OF LIFE`、`KATSEYE`、`TWICE`、`BLACKPINK`、`ITZY`、`Red Velvet`、`STAYC`、`izna`

---

## 1. 總覽進度表

| 階段 | 目標 | 狀態 | 核心產出 / 驗證結果 |
| --- | --- | --- | --- |
| **Phase 0** | 演算法跨時期準確率驗證（ILLIT） | ✅ 完成 | 零洩漏跨時期測試（150 單人幀 + 24 多人幀）；`det_10g + w600k_r50` + 自清庫 `centroid` 可辨臉準確率達 **~93–94%** |
| **Phase 0.5** | 模型量化與普通電腦效能評估 | ✅ 完成 | QDQ INT8 體積縮減 **78%**（167.8 MB → **36.3 MB Gzip**），準確率無損且可直接共用 FP32 向量庫 |
| **Phase 1** | Chrome MV3 Extension MVP | ✅ 完成 | TypeScript + Vite + `onnxruntime-web/webgpu`；Vitest 6/6 數值對拍通過；YouTube 實機實測準確率達標 |
| **Phase 1.5** | 全自動多團建庫 CLI ＋ CWS 上架打包清理 | ✅ 完成 | `scripts/add_group.py`（720p 加速＋解析度自適應人臉門檻）；UI 洗掉工程黑話；`npm run package` 零外部 CDN 審計＋根目錄 ZIP（**57.83 MB**） |
| **Phase 1.8** | 51 隊第一版建庫（30 女 + 混聲 + 20 男） | 🚧 進行中 (21/51) | **Batch 1–3 完成（21 隊全過健檢＋目視審核圖確認零抓錯）**；Batch 4（6 女團）設定檔已就緒 |
| **Phase 2** | 商店上架、Live 訪談模式與社群內容引流 | ⬜ 待開始 | Chrome Web Store 上架、2–4 FPS 綜藝名牌模式、Screen Time 鏡頭秒數統計腳本 |

---

## 2. 51 隊建庫進度追蹤

### 已完成上線（21 / 51 隊 — 全數通過健檢與人工縮圖審核）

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

### 待建庫清單（30 隊）
- **Batch 4（加碼女團 6 隊 — `groups_config/*.json` 已就緒）**：`XG`、`FIFTY FIFTY`、`fromis_9`、`Kep1er`、`UNIS`、`NiziU`
- **Batch 5（加碼女團 4 隊）**：`QWER`、`RESCENE`、`SAY MY NAME`、`tripleS`（24 人特輯）
- **Batch 6–8（男團 Top 20）**：
  - 頂流 5 隊：`Stray Kids`、`ENHYPEN`、`TXT`、`SEVENTEEN`、`BTS`
  - 五代大勢 8 隊：`ZEROBASEONE`、`RIIZE`、`BOYNEXTDOOR`、`TWS`、`NCT WISH`、`CORTIS`、`KickFlip`、`&TEAM`
  - 三／四代與分隊 7 隊：`ATEEZ`、`TREASURE`、`THE BOYZ`、`P1Harmony`、`NCT DREAM`、`NCT 127`、`EXO`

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
- **輸出檔**：`extension/release/biascheck-v0.1.0.zip`（**57.83 MB**，67 個檔案，含本地 ORT WASM/MJS + HD & Lite 雙模型 + 21 團雙向量庫）
- **自動審計項目**：`manifest.json` 位於壓縮檔根目錄、權限最小化（`activeTab`、`offscreen`、`storage`＋`https://www.youtube.com/*`）、全目錄零外部 CDN URL、零 `.DS_Store`/`.map`、Vitest 6/6 PASS。

---

## 4. 關鍵架構決策與修正紀錄（Decision Log）

| 項目 | 原始提案 | 實測證據 / 發現 | 最終定案 |
| --- | --- | --- | --- |
| 影格擷取方式 | 全面使用 `captureVisibleTab()` | 會截進控制列／字幕、受視窗解析度限制且按鈕無 `activeTab` 權限 | 優先 `<video>` 直接 `drawImage` 取原畫質；僅 DRM 錯誤時降級 `captureVisibleTab` |
| 成員向量策略 | 多原型（3–5 群或 25 條向量） | 跨時期實測多原型放大負樣本誤判，單一自清庫質心全面勝出 | **自清庫單一質心（`centroid`）**，單團 18–42 KB |
| v1 發布策略 | 外置 CDN 下載模型 | CWS ZIP 上限 2 GB，全內建雙模型僅 ~58 MB，可主打 100% 離線零外部請求 | v1 採 **全離線 ZIP**，同時於 `modelLoader.ts` 保留 `Cache API` 外置介面 |
| ORT 審核合規 | 預設載入路徑易殘留 jsDelivr CDN | MV3 嚴禁 Remotely Hosted Code（`.wasm`/`.mjs`） | 鎖死本地 `ort/` 路徑＋`proxy = false`＋`package.mjs` 全文掃描零 CDN |
| 建庫加速 | 1080p 單線循序下載 | YouTube 限速＋1080p 體積大，6 隊需 18 分鐘 | 改 **720p ＋ 雙線並行下載 ＋ 解析度自適應人臉門檻**，6 隊縮至 ~7 分鐘 |
| 對外 UI 文案 | 選單印 `det_10g + r50 INT8` 等縮寫 | 一般粉絲看不懂模型型號與推論遙測 | 對外僅留 `HD (Best Accuracy)` / `Lite (Ultra Fast)`，引擎與耗時收入 `Advanced` 折疊區 |

---

## 5. 常用開發指令速查

```bash
# 1. 批次新增團體（先建立 groups_config/<id>.json）
.venv/bin/python scripts/add_group.py --fetch groups_config/xg.json groups_config/fifty_fifty.json
.venv/bin/python scripts/add_group.py --build groups_config/xg.json groups_config/fifty_fifty.json
# 目視檢查 data_groups/<id>/review_<id>.jpg 確認無抓錯人，再清理暫存影片：
rm -rf data_groups/*/videos

# 2. 型別檢查 + Python 對拍單元測試 + CWS 審計打包 ZIP
npm --prefix extension run typecheck && npm --prefix extension run test && npm --prefix extension run package
```
