# HokusaiPress

[日本語](README.md) | [English](README.en.md) | 繁體中文 | [简体中文](README.zh-CN.md) | [한국어](README.ko.md)

這是一款將掃描 PDF 自動轉換為 **排版美觀、檔案輕量且可全文搜尋** 的電子書 PDF 批次處理應用程式。透過非破壞性處理流程，一次完成傾斜校正、邊距與版面統一、鮮明文字二值化與照片／圖版階調保留（MRC），以及高精度 OCR 透明文字層嵌入（必要時亦可針對個別頁面微調並重新產生）。

## 設計理念（繼承自 ScanTailor）

**絕不修改原始輸入檔。** 解析時的陰影消除等處理僅套用於記憶體中的工作影像，真正持久化儲存的是 *參數*（傾斜角度、邊距框、區域類別、人工判斷）。最終算繪器每次都會從原始輸入檔重新產生輸出，因此不會累積多次中間影像的重新壓縮與重複加工。在審核 UI 中的修正本質上也是「參數覆寫」，可隨時從同一份原始檔重新產生。

- 中間產物不是影像，而是 [`PageParams`](src/hokusai_press/model.py)（傾斜角、邊距、區域、頁面類型、信心度、標記）
- OCR 與幾何解析使用工作影像（已知 DPI 時最高 300 dpi，DPI 未知時長邊最長 3000 px）。最終影像則由原始影像（若為單一影像的掃描 PDF，則透過 pypdfium2 擷取內嵌影像）計算產生
- 將傾斜校正（deskew）＋裁切＋統一解析度合成為單一仿射變換，對原始影像僅執行一次變形取樣（warp）

## 處理流程（Pipeline）

```
輸入 (PDF / 影像)
  source.py     擷取原始影像 + 建立 OCR 用工作影像（記錄縮放倍率）
  geometry/     傾斜校正 deskew（附信心度）/ 內容框與頁碼（ノンブル）基準邊距
  content.py    所選 OCR 的文字行辨識 + 版面偵測 → 依殘差影像將文字/插圖/照片精確區分
  pipeline.py   確定參數 + 標記低信心度頁面 → 儲存至 SQLite
  render.py     自原始影像單次 warp → 可搜尋 PDF（G4/JBIG2 + 透明文字層）
  webui/        僅審核已標記頁面 → 覆寫參數 → 記錄判斷日誌 → 重新產生
```

## 安裝

```bash
# 基本功能 + Yomitoku / NDL-OCR / Hybrid + Web 審核 UI
pip install -e .[ocr,web]

# Apple Silicon：包含 Yomitoku 的 MPS 加速設定
pip install -e ".[mac-ocr,web]"

# PaddleOCR-VL-1.6
pip install -e ".[paddle-vl,web]"

# Apple Silicon：以 MLX/Metal 加速 PaddleOCR-VL 辨識
pip install -e ".[mlx-vl,web]"
```

`pyjbig2` 會在一般安裝過程中自動安裝，不需要額外的系統指令。

`ndlocr-lite>=2.0.0` 會從 PyPI 安裝，並在首次執行時自動下載並快取 v2 ONNX 模型（`*-261124.onnx`）。此外，在 Python 3.14 的 macOS 等環境中，若尚未提供 `onnxruntime==1.23.2` 的 wheel 套件，請改用 `pip install --no-deps ndlocr-lite>=2.0.0`（並另行安裝相容版本的 `onnxruntime`）。

### 選用：Rust 加速核心（`rust/hokusai_core`）

```bash
cd rust/hokusai_core && cargo build --release
```

建置完成後，HokusaiPress 會透過零複製 `ctypes`（釋放 GIL、`rayon` 平行處理）自動載入，將 600 DPI 的 8 鄰域黑點去除加速約 20～28 倍，並將 CCITT G4 位元封裝加速約 3 倍。若未建置，則會自動回退至純 Python / OpenCV 實作。

## OCR 引擎

| 參數指定 | 偵測器 | 辨識器 | 主要用途 |
|---|---|---|---|
| `--ocr-engine ndlocr` | NDLOCR-Lite v2.0.0 DEIMv2 | NDL PARSeq 串聯模型 | **預設**。CPU 上速度最快，預設支援直書橫排（縱中橫，`enable_tcy=True`）、`--workers` 下的延遲平行 DEIM 池、略過空白頁、17 類版面分類，採用 CC BY 4.0 授權 |
| `--ocr-engine hybrid` | Yomitoku 系列 DBNet | NDL 系列辨識器 | 可透過 Intel NPU 加速文字偵測（`--device npu`）。輸出受非商業授權限制（CC BY-NC-SA） |
| `--ocr-engine yomitoku` | Yomitoku DBNet | Yomitoku PARSeq | Apple Silicon 的 MPS 加速處理 |
| `--ocr-engine paddle-vl-1.6` | PP-DocLayoutV3 | PaddleOCR-VL-1.6 | 包含文件結構解析的 VLM 模型 |

預設值已於 2026-11-22 從 `hybrid` 變更為 `ndlocr`，因為在評估資料集（`bench/ocr_bench.py`）上兩者的辨識準確度相當，且 `ndlocr` 在 CPU 上的速度約快 4 倍。

Yomitoku 與 NDL-OCR 各自使用自己的偵測器與辨識器。`hybrid` 則結合 Yomitoku 系列的文字偵測與 NDL 系列的文字辨識，同時也會執行 Yomitoku 的圖版版面偵測。

```bash
# 預設：NDL-OCR Lite
hokusai-press run scan.pdf --out book.pdf

# Hybrid（Intel NPU）
hokusai-press run scan.pdf --out hybrid.pdf --ocr-engine hybrid --device npu

# 各原生 OCR 引擎
hokusai-press run scan.pdf --out yomitoku.pdf --ocr-engine yomitoku --device mps
hokusai-press run scan.pdf --out ndlocr.pdf --ocr-engine ndlocr --device cpu

# 在本機 CPU 上執行 PaddleOCR-VL-1.6
hokusai-press run scan.pdf --out paddle-vl.pdf \
  --ocr-engine paddle-vl-1.6 --runtime paddle --device cpu

# Apple Silicon：PP-DocLayoutV3 使用 CPU，PaddleOCR-VL 辨識使用 MLX/Metal
python -m mlx_vlm.server \
  --model huggingfinger0/PaddleOCR-VL-1.6-8bit --port 8111
hokusai-press run scan.pdf --out book.pdf \
  --ocr-engine paddle-vl-1.6 \
  --runtime mlx --device cpu \
  --mlx-model huggingfinger0/PaddleOCR-VL-1.6-8bit

# 較小容量的初代 4bit 模型（PaddleOCR-VL v1，並非 1.6）
python -m mlx_vlm.server \
  --model mlx-community/PaddleOCR-VL-4bit --port 8111
hokusai-press run scan.pdf --out book-v1.pdf \
  --ocr-engine paddle-vl-1.6 \
  --runtime mlx --device cpu \
  --mlx-model mlx-community/PaddleOCR-VL-4bit
```

若要分別指定版面偵測與文字辨識引擎，請使用 `--layout-engine` 與 `--text-engine`。

```bash
hokusai-press run scan.pdf --out book.pdf --device npu      # 批次解析+產生 (Intel NPU)
hokusai-press run scan.pdf --out book.pdf --layout-engine none --text-engine ppocr-v6 --runtime onnxruntime --device npu
```

## 書籍掃描的批次處理（分階段輸出）

一次處理整個原始資料夾，同時輸出帶有文字層的 PDF 以及影像完全相同但移除文字層的 PDF。整個指令執行期間模型只會載入一次，因此請將多本書一併交由單一指令處理。

```bash
hokusai-press run "元データ/*.pdf" --out "補正済み/OCR済/" --image-only-out "補正済み/00_倉庫/本文二値化/" \
  --suffix _HP --db hokusai.db --workers 2 --skip-existing
```

- `--suffix _HP`：在輸出檔名加上標記（例：`img20261121_0001_HP.pdf`），方便日後辨識是由哪個工具產生的。
- `--image-only-out`：移除文字層版本的輸出目錄。其中的影像與含文字層版本在位元組層級完全相同。
- `--skip-existing`：略過已完成輸出的書籍，適合在中斷的批次作業中續跑。

### 對已校正 PDF 進行二值化（`run --corrected-input`）

對已經過 ScanTailor 等工具裁切、傾斜校正與邊距調整的 PDF，套用內文二值化以及照片、圖版的階調處理。每頁會繪製於原始 PDF 的顯示範圍內，因此會保留原始頁面尺寸與內容位置。

```powershell
hokusai-press run "補正済み/書籍.pdf" --out "出力/" --suffix _HP --db corrected.db --corrected-input --no-ocr --keep-text-layer
```

上例會繼承原始 PDF 中用於搜尋的文字層。若要建立全新的文字層，請移除 `--no-ocr --keep-text-layer` 後再執行。OCR 預設為啟用；若要關閉 OCR，請明確加上 `--no-ocr`。

| 選項 | 效果 |
| --- | --- |
| `--corrected-input` | 略過紙張裁切、方向與傾斜校正、去陰影、邊距／版面／頁碼（ノンブル）處理，以及空白頁插入與填白。保留原始 PDF 各頁的尺寸與顯示範圍 |
| `--no-paper-crop` | 略過從掃描器平台背景裁切出紙張的處理 |
| `--keep-orientation` | 略過將頁面旋轉至正確閱讀方向的處理 |
| `--no-deskew` | 略過傾斜校正與透過雙面配對進行的傾斜重新校正 |
| `--no-shadow-removal` | 略過幾何解析、OCR 前處理與繪製階段的去陰影 |
| `--no-margin-normalize` | 略過邊距、版面、頁碼對齊以及邊距填白處理 |
| `--no-nombre-align` | 略過以頁碼（ノンブル）為基準的額外對齊，改為依版面基準進行調整 |
| `--split-spreads {auto,always,never}` | 將掃描的跨頁拆分為單頁。預設 `auto` 會依據橫長比例、掃描平台與書溝陰影判定整本書 |
| `--split-order {auto,rtl,ltr}` | 雙面頁面的排列順序。預設 `auto` 在直排時由右至左、橫排時由左至右排列 |
| `--keep-color-chart` | 拆分跨頁時，一併輸出位於封面旁的色卡 |
| `--gutter-overlap-mm FLOAT` | 拆分跨頁時，跨過書溝（のど）包含對側頁面的重疊寬度。預設為 `0.0` mm |
| `--no-folio-reader` | 略過專用的頁碼（ノンブル）辨識，但仍可使用內文 OCR 取得的頁碼資訊 |
| `--no-blank-insert` | 略過雙面掃描時遺漏之空白頁的自動補插 |
| `--no-blank-cleanup` | 略過根據 OCR 結果將既有空白頁全面填白的處理 |
| `--no-binarize` | 略過二值化，將整頁輸出為彩色影像 |
| `--no-tone-restore` | 略過透過 `tone_restore` 進行的自動階調還原。已偵測到的照片圖層仍會輸出 |
| `--no-tone-overlays` | 略過二值化頁面上的照片與圖版階調圖層 |
| `--no-despeckle` | 略過二值化影像中的微小黑點去除 |
| `--no-ocr` | 略過內文 OCR。若要一併略過專用的頁碼辨識，請搭配 `--no-folio-reader` |
| `--no-text-layer` | 將 OCR 結果僅用於解析，但省略輸出 PDF 中的可搜尋文字層 |
| `--keep-text-layer` | 沿用原始 PDF 的文字與座標。必須同時指定 `--corrected-input --no-ocr` |

拆分跨頁時，`run --pages` 同樣是以原始 PDF 的影格編號（頁碼）來指定。拆分後的左右分配、順序與裁切位置會儲存在資料庫中，並在 `rebuild` 時重複使用。

`--keep-text-layer` 與 `--no-text-layer` 互為排斥。階調圖層與微小黑點去除僅套用於二值化頁面。若略過邊距正規化，將無法取得雙面配對重新校正傾斜所需的版面座標。空白頁補插僅在處理全書所有頁面，且可從頁碼（ノンブル）或版面確認缺頁時才會執行。

`rebuild` 會沿用儲存在資料庫中的解析結果與繪製選項。若要變更解析階段的設定，請重新執行 `run`。

### 不做邊距處理直接重建（`rebuild --margin-mode none`）

不進行邊距裁切、填白與邊緣陰影消除，完整保留掃描紙面並重新建置 PDF（僅執行傾斜校正與二值化）。由於每頁的參數與 OCR 結果都已保留在資料庫中，不會重新執行 OCR。

```bash
hokusai-press rebuild "元データ/img20261121_0001.pdf" --doc img20261121_0001.pdf --db hokusai.db   --margin-mode none --out "OCR済/" --image-only-out "本文二値化/" --suffix _HP --workers 4
```

## 僅替換文字層（`ocr`）

不更動已校正 PDF（如 ScanTailor 的輸出檔或先前已做過 OCR 的 PDF）中的影像，僅以新版 OCR 重新建立文字層。舊文字層會被移除（若加上 `--keep-existing-text` 則會保留）。每頁會以 300 dpi 算繪後進行 OCR。

```bash
hokusai-press ocr "本文二値化/*.pdf" --out "OCR済/" --suffix "（OCR済）" --text
```

文字層字型方面，只有內建的 Noto Sans JP 缺少的字元才會由系統字型（如 Meiryo／メイリオ、Yu Gothic／游ゴシック等）補齊。相容漢字（如 U+F900 區段等）會正規化摺疊回一般漢字，因此使用一般字元即可正常搜尋。

## 依書名重新命名（`identify` → `rename`）

從已做 OCR 的 PDF 文字層中搜尋版權頁（奥付）的 ISBN，透過 NDL Search 查詢書目資料，並建議命名格式為 `『本題ー副題ー』（著者 著、訳者 訳）.pdf` 的檔案名稱。即使封底廣告印有多本其他書籍的 ISBN，系統也會選擇書名與封面、書名頁（扉頁）文字最相符的一筆。傳送至 NDL 的資料僅有 ISBN。

```bash
hokusai-press identify "OCR済/*_HP（OCR済）.pdf" --csv 改名候補.csv --keep-suffix-after _HP
# 確認 改名候補.csv 中的 new_name，如有需要請先手動修正
hokusai-press rename --csv 改名候補.csv --dry-run
hokusai-press rename --csv 改名候補.csv
```

`identify` 不會執行任何實際改名動作。若 `note` 欄位出現「要確認」，表示查得的書名與封面文字未能吻合。

## 審核與重新產生

```bash
hokusai-press queue                                          # 列出待審核頁面
hokusai-press review                                         # 啟動審核 Web UI
hokusai-press rebuild scan.pdf --doc scan.pdf --out book.pdf  # 修正後重新產生
hokusai-press learn --out model.json                        # 從判斷日誌進行學習
hokusai-press run scan.pdf --out book.pdf --learned-model model.json

# 重複使用已儲存的 OCR 區域，僅重新計算去陰影與邊距並重新產生
hokusai-press remargin scan.pdf --out remargin.pdf --db hokusai.db

# 以 PDF 頁碼（從 1 起算）指定頁面進行預覽處理，並顯示各階段耗時
hokusai-press run scan.pdf --out preview.pdf --pages 21-40 --profile
```

加上 `--no-ocr` 即可略過 OCR，僅執行幾何處理與啟發式區域分離。OCR 與版面偵測可透過 `--layout-engine` 與 `--text-engine` 分別選用。預設為 `ndlocr`（已於 2026-11-22 自 `hybrid` 變更）。在 Paddle 系列中，版面偵測可選擇 `pp-structurev3` / `paddle-vl`，文字 OCR 可選擇 `ppocr-v6`。舊版的 `--ocr-engine` 則保留作為批次指定的相容選項。已在 Intel NPU 實機驗證的 Paddle 路徑為 `--text-engine ppocr-v6 --runtime onnxruntime --device npu`。由於 `pp-structurev3` 與 `paddle-vl` 在各環境下的後端限制較大，因此將其額外相依套件依用途分開管理。

審核 UI 只會顯示帶有標記的頁面，並將每頁的「解析疊加圖（傾斜校正後＋內容框＋區域分類＋頁碼）」與「輸出預覽」並排顯示。除了可覆寫頁面類型（bw/gray/color）之外，還可透過拖曳新增或編輯照片區域、內容框與頁碼框，並刪除區域。所有判斷都會連同特徵一併寫入日誌，再由 `rebuild` 依據修正後的參數與原始輸入檔重新產生 PDF。

### 類型分為兩個維度 —「bw 頁面中的灰階影像」

處理類型分為兩個維度，切勿混淆：

- **page kind**（`bw`/`gray`/`color`）＝ 整頁基底層的編碼格式。`gray`/`color` 是當「整頁都是照片或圖版」「紙張底色整體褪色」等需要**保留整頁色階**時使用的**回退方案（fallback）**。
- **region kind**（`text`/`figure`/`photo`）＝ **個別區域**的色階處理（主要做法）。`text` 與 `figure`（線條圖）會二值化（清晰銳利），`photo`（連續色調）則僅在該矩形區域上方疊加灰階／彩色 JPEG 圖層（MRC）。

因此，**對於 bw 頁面中的灰階照片，請讓 page kind 維持 `bw`，並將該範圍新增為 `photo` 區域**。如此一來，同一頁內就能同時兼顧「文字經二值化清晰銳利、照片以灰階呈現且檔案輕量」。`photo` 區域預設會依該區域的彩度自動判定要使用灰階或彩色，也可透過審核 UI 中的 **tone**（`auto`/`gray`/`color`）手動固定（`Region.tone`，將反映在 MRC 的疊加層編碼中）。

## 合併 NDL 拆分 PDF（`ndl-join`）

日本國立國會圖書館數位典藏（NDL Digital Collections）的 PDF 會以每 100 影格為單位拆分下載。`hokusai-press ndl-join` 會從指定的檔案、資料夾或 glob 樣式中依 PID 分組收集 NDL PDF，並按瀏覽器下載連號順序（無編號、` (1)`、` (2)`…）在不重新壓縮內嵌影像的情況下，合併為單一未加密 PDF（會檢查邊界影格是否重複、中途是否少於 100 影格，以及 PID／書名是否不一致；發現異常時會停止。可加 `--force` 強制繼續、`--dry-run` 僅做檢查、`--name-by-title` 依書名命名）。接著即可將合併後的 PDF 交由 `hokusai-press run` 處理。

```bash
hokusai-press ndl-join ~/Downloads/digidepo_*.pdf --out joined/ --name-by-title
hokusai-press run joined/digidepo_12155404.pdf --out out/ --scan-layout auto
```

## 授權條款

- 本儲存庫程式碼：**GPL-3.0-or-later**。由於精密傾斜校正與頁碼（ノンブル）基準邊距演算法移植自 [ScanTailorAdvancedTATEGAKI](https://github.com/science-education/ScanTailorAdvancedTATEGAKI)（GPLv3），因此繼承採用 GPLv3 授權。
- OCR 引擎 [hybrid-ocr](https://github.com/science-education/Yomitoku_NDL-OCR-Lite) 的 YomiToku DBNet 模型採用 CC BY-NC-SA 4.0 授權。關於使用與產出物的條件，請確認上游模型的授權條款。OCR 與版面偵測均採可抽換架構。
- [NDL-OCR Lite](https://github.com/ndl-lab/ndlocr-lite) 由日本國立國會圖書館以 CC BY 4.0 授權公開。使用各 OCR 模型時，也請一併確認個別模型的授權條款。
- JBIG2 編碼器 [pyjbig2](https://github.com/science-education/pyjbig2) 採用 Apache-2.0 授權。此為源自 `jbig2enc 0.32` 的無損通用區域（lossless generic-region）方式，不使用符號字典，因此不會出現失真 JBIG2 可能導致的文字置換風險。

## 目前狀態

已實作並通過驗證（632 項測試，支援 OpenCV 4 與 5（`opencv-python>=4,<6`），CI：Ubuntu/Windows/macOS）：
- 非破壞性參數模型 + JSON/SQLite 持久化儲存
- deskew 傾斜校正（附信心度，同時支援直排與橫排）
- 頁碼（ノンブル）基準邊距正規化（依奇偶頁處理、統一頁面尺寸、無裁切、頁碼垂直錨點）
- 單次算繪器 + 物理頁面尺寸（已於實書驗證統一為 4.70×7.27 inch）
- 多層 MRC（二值文字層 G4/JBIG2 + 照片層 JPEG，文字清晰、照片輕量）
- 文字／插圖／照片精確區分：OCR 文字行辨識、Yomitoku/PP-DocLayoutV3/NDL-OCR 圖版區域、殘差油墨照片啟發式判定
- 可切換 Yomitoku、NDLOCR-Lite v2.0.0、Hybrid、PP-OCRv6、PaddleOCR-VL-1.6
- 在 Apple Silicon 上支援 Yomitoku MPS 與 PaddleOCR-VL MLX 伺服器
- 批次處理 → 僅審核低信心度頁面（解析疊加圖＋輸出預覽、類型與區域編輯）→ 判斷日誌 → `rebuild`（自原始輸入檔重新產生，不累積重複加工）
- 拖曳編輯照片區域、內容框與頁碼框、刪除區域，以及不重新執行 OCR 的邊距重新計算
- 可搜尋文字層
- **串流省記憶體執行與加速**：取消同時保留全頁原始影像，峰值記憶體減少約 61%（128 頁從約 3.5 GB 降至 1.36 GB），處理時間亦加速約 2.1 倍
- **選用 Rust 核心（`rust/hokusai_core`）**：以 `rayon` 平行加速 8 鄰域黑點去除與 G4 位元封裝（未建置時自動回退）
- **跟進 NDLOCR-Lite v2.0.0 與平行最佳化**：自動取得 v2 模型、預設支援直書橫排（縱中橫）、延遲平行 DEIM 池、略過空白頁
- **演算法翻新**：`uint8` 兩階段金字塔傾斜校正、以 1D 分段常數 Viterbi 動態規劃（DP）進行頁碼排列與 `/PageLabels` 產生、256 bin 1D 最佳量化、`learn.py` 的 L2 正規化多項邏輯迴歸（相容舊版質心模型）
- **共享記憶體 IPC（`deim_worker`）**、SQLite WAL 模式與批次儲存、WebUI LRU 快取

下一階段：將頁碼（ノンブル）基準邊距中支援裝訂方向的處理（spine 對齊）完整從 C++ 移植。
