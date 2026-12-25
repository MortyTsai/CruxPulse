# CruxPulse — 台東多良車站人流與火車紀錄分析

本專案為**資料科學導論期末報告**專題。因為許多網站會擋爬蟲，且多良車站是沒有售票閘門的開放空間，我們改以**公開 YouTube 直播畫面 + 免費氣象 API（Open-Meteo）**自行採集資料，整理成可分析的 SQLite 資料庫，探討：

1. **火車經過時**，觀景平台的人數與靠海欄杆前排的比例會不會增加？
2. **週末與下雨**時，平台人數與平日、晴天差多少？
3. **一天之中什麼時候人最多**？跟火車班次最多的時間一樣嗎？

> **前提說明**：人群重疊遮擋時，影像辨識模型一定會少算，因此本專案統計的是「**畫面中看得到的人數**」。由於 18 天都使用同一支鏡頭、同一套模型與門檻，跨時間比較平日／假日與晴天／雨天依然具有一致基準。

---

## 1. 系統怎麼運作？

```text
[YouTube 直播畫面] ──(設定每秒抓 2 張)──► [YOLO26 偵測人與火車]
                                                │
           ┌────────────────────────────────────┴────────────────────────────────────┐
           ▼                                                                         ▼
  [鐵道區 rail_roi]                                               [平台區 platform_roi / 欄杆區 rail_edge_roi]
  • 只框人與大型載具（火車候選）                                     • 用「腳底點」判斷人是否站在平台與欄杆前排
  • 用「框中心點」確認在鐵軌且不在平台內                              • 統計每分鐘人數中位數、最高值與欄杆占比
  • 比對前後畫面有在動，擋掉靜止欄杆                                 • 每 15 分鐘累計 20×20 站位熱力圖
           │                                                                         │
           └────────────────────────────────────┬────────────────────────────────────┘
                                                ▼
[Open-Meteo 氣象 API] ──(每 15 分鐘)──► [SQLite 資料庫] ──► [統計分析 / 靜態圖表 / 互動網頁 / 簡報]
```

* **遠處小目標補強**：針對畫面右上角距離較遠的平台，會額外局部放大再偵測一次（**只找人**，避免放大後的遠處欄杆被誤認成火車）。
* **硬體自動切換**：有 NVIDIA 顯卡時自動使用 `yolo26l.pt`（CUDA）；無獨顯筆電可切換為 `yolo26n_openvino_model`（OpenVINO）。
* **雙軌留證截圖**：系統會自動存下**火車事件截圖**（`data/train_snapshots/`）與**每分鐘縮圖**（`data/minute_snapshots/`），方便事後人工檢查誤判、假雨與異常時段。

---

## 2. 觀測規模與主要發現（2026-12-07 ～ 2026-12-25）

* **採集規模**：有效觀測 **18 天**（每天 `07:45–17:15`，已剔除 `12/09` 台電施工公告日）、共 **9,784 分鐘**（平均每天約 `9.1` 小時）、**401 班火車事件**（類別 100% 為 `train`，平均每天 `22.3` 班、經過均 `20.4` 秒／中位數 `13.4` 秒）、有效降雨 **924 分鐘**（`9.4%`，門檻 `≥ 0.1 mm`）。
* **人數分布**：每分鐘中位數平均 `10.87` 人、中位數 `10.0` 人（中位數最高 `34` 人），單幀最高偵測到 `47` 人。
* **尖峰時段不同**：人最多在 **`14:00`**（均 `16.46` 人），火車最多在 **`16:00`**（`73` 班，但人已降至 `10.82` 人）。註：`07:00` 與 `17:00` 僅各採集約 15 分鐘。
* **火車出現時的變化**：
  * 有火車分鐘 vs. 一般分鐘：人數中位數 `14.0` vs. `10.0`（多 `40.0%`，`p = 1.04e-11`）；欄杆前排占比中位數 `60.9%` vs. `50.9%`（多 `10.0` 個百分點，`p = 4.40e-30`）。
  * 前後 10 分鐘對齊到 `t=0`：進站當下平均人數 `14.31`、欄杆占比 `58.9%`，皆高於進站前平均（`12.44` 人 / `53.1%`）。
* **週末與下雨的影響**（Mann-Whitney U 檢定）：
  * 平日 vs. 週末：中位數 `10.0` vs. `12.8` 人（多 `27.5%`，均 `10.32` vs. `12.67`，`p = 1.00e-30`）。
  * 沒雨 vs. 下雨（`≥ 0.1 mm`）：中位數 `11.0` vs. `5.0` 人（少 `54.5%`，均 `11.27` vs. `7.02`，`p = 1.11e-57`）。
* **機器學習探索**（特徵：`平台人數`、`欄杆占比`、`單分鐘人數波動 = max - median`；已拿掉亮度避免傍晚天黑干擾）：
  * **K-Means（4 群）**：離峰無人 `1,635` 分（16.7%）、少人靠欄杆 `1,827` 分（18.7%）、平常人潮 `3,391` 分（34.7%）、高人流尖峰 `2,931` 分（30.0%）。
  * **Isolation Forest（前 2%）**：找出 `196` 個特別時段；人工看截圖發現團客靠太近會互相擋住，反而在開始散場拉開距離時（如第 2 名 `12/12 11:28`）一次被偵測到最高 `47` 人。

---

## 3. 快速上手（照步驟順序執行）

### 步驟 1：建立環境並安裝套件

```powershell
# 1. 建立並啟動虛擬環境（Windows PowerShell）
python -m venv .venv
.venv\Scripts\Activate.ps1

# macOS / Linux 請改用：source .venv/bin/activate

# 2. 安裝所需套件
pip install -e ".[dev]"
```

*(若沒有 NVIDIA 獨顯、需要改用筆電 CPU 推論，再執行 `python scripts/export_model.py` 匯出 OpenVINO 模型。)*

### 步驟 2：執行統計分析並產生所有圖表

```powershell
python scripts/run_analysis.py
```

會自動讀取 `data/crux_pulse.db`，並在 `data/report_outputs/` 輸出：
* **13 張靜態圖表**：包含全時段／分日／跨日疊圖、每小時人數與火車次數、前後 10 分鐘事件研究、欄杆聚集率、晴雨對比，以及 5 張熱力圖（含「有火車佔比 − 無火車佔比」差值圖）。
* **3 份數據檔**：`stats_summary.json`、`event_study_10m.csv`、`ml_scored_metrics.csv`。

*(沒有正式資料庫時，可先跑 `python scripts/seed_mock_data.py` 產生測試資料，再跑 `python scripts/run_analysis.py --mock`。)*

### 步驟 3：啟動互動式網頁儀表板

```powershell
streamlit run app/dashboard.py
```

可在左側欄切換資料庫、篩選星期幾或指定日期、調整有效降雨門檻與異常偵測比例，也可直接點開離群時段的縮圖做人工查驗。

### 步驟 4（選用）：實際重新採集直播資料

```powershell
# 先測試 120 秒（寫入獨立測試庫，不會動到正式資料）
python scripts/run_pipeline.py --once --duration-sec 120 --debug-vis --db data/test_debug.db

# 正式白天排程採集（每日 07:45–17:15，按 Ctrl+C 安全結束並存檔）
python scripts/run_pipeline.py
```

*(若要更換攝影機鏡頭，可先跑 `python scripts/calibrate_roi.py` 重新框選三個區域，座標會自動存回 `configs/duoliang.yaml`。)*
---

## 4. 資料庫設計（SQLite，共 4 張表）

開啟 SQLite **WAL 模式**，讓採集程式一邊寫入、網頁一邊查詢時不會卡住；並依資料更新頻率拆成 4 張表，避免重複儲存：

| 資料表名稱 | 寫入頻率 | 主要欄位 | 用途 |
| --- | --- | --- | --- |
| `platform_metrics_1m` | 每 1 分鐘 | `timestamp` (PK), `person_median`, `person_max`, `rail_edge_ratio`, `avg_conf`, `brightness`, `sharpness`, `is_train_present`, `sample_count` | 人流、欄杆占比、畫面品質與火車狀態主表 |
| `train_events` | 抓到火車時 | `id` (PK), `event_id` (UNIQUE), `start_time`*, `end_time`, `duration_sec`, `detected_class`, `peak_conf`, `snapshot_path` | 記錄每班火車經過時間、秒數與截圖路徑 |
| `weather_logs` | 每 15 分鐘 | `timestamp` (PK), `temp_c`, `precipitation_mm`, `wind_speed_kmh`, `weather_code` | Open-Meteo 氣溫、雨量、風速與天氣代碼 |
| `heatmap_bins_15m` | 每 15 分鐘 | `id` (PK), `timestamp`*, `grid_x`, `grid_y`, `hit_count`, `train_state` (`0`/`1`)* | 觀景平台 20×20 網格站位統計 |

*\* 已建立查詢索引：`idx_train_events_start_time`、`idx_heatmap_bins_ts_state(timestamp, train_state)`。*

> **資料庫演進備註**：早期正式 DB 的四張表皆有 `id` 流水號欄位，曾因同分鐘重啟造成 8 筆重複紀錄；目前已去重清理完成（`9,792` → `9,784` 筆），並在現行 `storage.py` 中將 `platform_metrics_1m` 與 `weather_logs` 改以 `timestamp` 作為主鍵防止重複寫入。

---

## 5. 資料清理與防誤判紀錄

| 遇到的問題 | 實際狀況 | 處理方式 |
| --- | --- | --- |
| **直播掛公告圖** | `12/09` 台電施工，整天畫面都是靜態公告 | 直接刪除該日資料，避免被當成「0 個遊客」 |
| **電腦自動重啟** | `12/10` 早上漏抓約 2 小時（`07:45–09:45`） | 保留其餘白天資料，不在缺口隨便補假數字 |
| **同分鐘重複寫入** | 早期 DB 未以 `timestamp` 當主鍵，重啟產生 8 組重複列 | 每組保留抽幀數（`sample_count`）較多的一筆，並改進 `storage.py` 主鍵 |
| **欄杆誤認火車** | 靜止欄杆反覆被誤判成火車 | 加入移動檢查＋人工看截圖清理（`review_rail_snapshots.py`） |
| **氣象 API 假雨** | 預報顯示 `0.2–0.4 mm`，但看截圖遊客沒撐傘 | 設 `≥ 0.1 mm` 門檻＋人工將假雨歸零（`review_rain_snapshots.py`，已改用 `rowid` 相容新舊 DB） |
| **跨夜斜線與雙紅點** | 夜間沒抓資料易連成直線；火車跨整分鐘會畫兩顆點 | 間隔超過 5 分鐘斷線；每班火車只在開始時間畫 1 顆紅點 |

* **防手殘保護**：兩支人工審查腳本在**啟動與修改前**都會自動備份資料庫到 `data/backups/`，並要求手動輸入大寫 `DELETE` 或 `FIX` 才會寫入。
* **現行火車偵測參數**（位於 `configs/duoliang.yaml`）：進場信心度 `0.45`、維持信心度 `0.25`、畫面移動門檻 `3.0`、確認秒數 `0.4s`（容許漏看 `2` 幀、間隔不超過 `1.8s`）、離開判定 `8.0s`。
* **降雨比對防偏差**：靜態圖表與網頁預設啟用**同小時對照**，只拿曾有下過雨的小時來比較晴天與雨天，避免清晨／傍晚沒人拉低無降雨平均。

---

## 6. 目前限制與未來改進

* **人多互相遮擋會少算**：數據僅代表畫面中看得到的下界。
* **一定有漏抓的火車**：直播串流實際每秒只有 `0.5–0.6` 張圖，加上偶有遮擋，確定會漏抓；且沒觸發就不會存截圖，目前無法證明漏掉哪幾班。
* **只收白天時段**：排程為 `07:45–17:15`，所以每天 `22.3` 班少於全天總班次。
* **氣象資料非現場量測**：Open-Meteo 為區域測站估值，不一定與多良現場完全相同。
* **未來可補做**：對每分鐘縮圖隨機抽樣人工數人頭估算誤差、對照台鐵金崙—太麻里時刻表估算火車抓到幾成、將 `detector.py` 裡寫死的遠景裁切座標搬進 YAML 設定檔。
---

## 7. 專案檔案結構

```text
CruxPulse/
├── app/
│   └── dashboard.py                 # Streamlit 互動式儀表板
├── configs/
│   └── duoliang.yaml                # 網址、排程、模型參數與三個區域座標
├── data/
│   ├── crux_pulse.db                # 正式 SQLite 資料庫
│   ├── roi_preview.jpg              # 三個 ROI 區域標定預覽圖
│   ├── report_outputs/              # run_analysis.py 輸出的圖表、JSON 與 CSV
│   ├── train_snapshots/             # 火車事件截圖留證
│   └── minute_snapshots/            # 每分鐘低畫質縮圖留證
├── scripts/
│   ├── calibrate_roi.py             # 互動式重新框選三個 ROI 區域
│   ├── export_model.py              # 匯出 OpenVINO 模型（無獨顯筆電用）
│   ├── review_rail_snapshots.py     # 火車截圖人工審查與刪除工具
│   ├── review_rain_snapshots.py     # 降雨縮圖人工審查與假雨歸零工具
│   ├── run_analysis.py              # 統計檢定、機器學習與靜態出圖
│   ├── run_pipeline.py              # 即時影像與氣象採集主程式
│   └── seed_mock_data.py            # 產生測試用假資料庫
├── src/
│   └── crux_pulse/
│       ├── __init__.py              # 套件版本定義
│       ├── analyzer.py              # 雙 ROI 判斷、火車事件狀態機與時間窗聚合
│       ├── config.py                # YAML 設定檔載入與欄位驗證
│       ├── debug_vis.py             # 偵測框、腳底點與 ROI 除錯視覺化
│       ├── detector.py              # YOLO26 推論封裝（CUDA / OpenVINO）與遠景放大
│       ├── snapshots.py             # 火車事件快照與每分鐘縮圖儲存與清理
│       ├── storage.py               # SQLite（WAL 模式）資料表建置與寫入管理
│       ├── stream.py                # YouTube 直播解析、抽幀與斷線重連
│       └── weather.py               # Open-Meteo 氣象擷取與斷網快取容錯
├── .gitignore                       # Git 忽略規則（排除暫存、模型權重與 cookies）
├── pyproject.toml                   # 套件依賴與專案設定
└── README.md                        # 專案說明文件
```

---

## 8. 附錄：常見排錯與進階指令

<details>
<summary>點擊展開：YouTube 直播擋連線（Bot 驗證 / No video formats found）</summary>

1. 用瀏覽器登入 YouTube 並確認可正常觀看直播，匯出 Netscape 格式的 `cookies.txt` 放至 `configs/cookies.txt`（記得加入 `.gitignore`，避免帳號資訊外流）。
2. 確認本機有安裝 Node.js（終端機輸入 `node -v` 可看到版本號）。
3. 更新套件：`pip install -U "yt-dlp[default]"`。
4. 先跑單次測試確認連線正常：
   ```powershell
   python scripts/run_pipeline.py --once --duration-sec 30 --db data/test_debug.db
   ```
5. 正式採集期間請避免頻繁重啟程式，以免觸發 YouTube 驗證失效。

</details>

<details>
<summary>點擊展開：run_analysis.py 進階篩選範例</summary>

```powershell
# 只重出指定兩天的對比圖（不覆蓋全量 stats_summary.json）
python scripts/run_analysis.py --dates 2026-12-07 2026-12-10 --plots compare

# 調整有效降雨門檻（例如設為 0.20 mm）
python scripts/run_analysis.py --rain-threshold 0.20

# 指定另存到其他資料夾，避免覆蓋既有報表
python scripts/run_analysis.py --dates 2026-12-07 2026-12-08 --out-dir data/compare_two

# 只重畫熱力圖與事件研究圖
python scripts/run_analysis.py --plots heatmap event_study
```

</details>