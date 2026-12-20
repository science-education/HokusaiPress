# HokusaiPress

日本語 | [English](README.en.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [한국어](README.ko.md)

スキャン PDF を **美しく整い・データは軽く・全文検索できる** 電子書籍 PDF に自動変換する
バッチ処理アプリ。傾き・余白・版面の統一から、本文の鮮明な二値化と写真・図版の階調保持
（MRC）、高精度 OCR による透明テキスト層付与までを非破壊パイプラインで一括処理します
（必要に応じて個別ページの微調整や再生成も可能）。

## 設計思想（ScanTailor から継承）

**入力原本は書き換えない。** 解析時の影除去などはメモリ上の作業画像にだけ適用し、
永続化するのは *パラメータ*（傾き角・余白枠・領域クラス・判断）です。最終レンダラは
毎回入力原本から出力を生成するため、中間画像の再圧縮・再加工が累積しません。
レビュー UI での修正も「パラメータの上書き」であり、同じ原本から再生成できます。

- 中間生成物は画像でなく [`PageParams`](src/hokusai_press/model.py)（傾き・余白・
  領域・ページ種別・確信度・フラグ）
- OCR/幾何解析には作業画像を使用（既知DPIでは最大300dpi、DPI不明では長辺最大
  3000px）。最終画像は元画像（単一画像のスキャンPDFなら埋め込み画像を
  pypdfium2で抽出）から計算
- deskew + 切り抜き + 解像度統一を1つのアフィン変換に合成し、元画像を一度だけワープ

## パイプライン

```
入力(PDF/画像)
  source.py     原画像抽出 + OCR用作業画像（倍率を記録）
  geometry/     deskew（確信度つき）/ 内容ボックス・ノンブル基準マージン
  content.py    選択OCRの行認識 + レイアウト検出 → 残差写真から字/図/写真を峻別
  pipeline.py   パラメータ確定 + 低確信ページにフラグ → SQLite 保存
  render.py     元画像から1パスでワープ → 検索可能PDF（G4/JBIG2 + 透明文字層）
  webui/        フラグ付きページのみレビュー → 上書き → 判断ログ → 再生成
```

## インストール

```bash
# 基本機能 + Yomitoku / NDL-OCR / Hybrid + WebレビューUI
pip install -e .[ocr,web]

# Apple Silicon: YomitokuのMPS高速化を含む構成
pip install -e ".[mac-ocr,web]"

# PaddleOCR-VL-1.6
pip install -e ".[paddle-vl,web]"

# Apple Silicon: PaddleOCR-VL認識をMLX/Metalで高速化
pip install -e ".[mlx-vl,web]"
```

`pyjbig2` は通常インストールで自動導入されます。追加のシステムコマンドは不要です。

`ndlocr-lite>=2.0.0` は PyPI からインストールされ、初回実行時に v2 ONNX モデル（`*-261124.onnx`）を自動ダウンロードしてキャッシュします。なお、Python 3.14 の macOS 環境などで `onnxruntime==1.23.2` のホイールが提供されていない場合は、`pip install --no-deps ndlocr-lite>=2.0.0` を利用してください（互換 `onnxruntime` を別途導入）。

### オプション: Rust 高速化コア（`rust/hokusai_core`）

```bash
cd rust/hokusai_core && cargo build --release
```

ビルドしておくと、HokusaiPress はゼロコピー `ctypes`（GIL 非保持・`rayon` 並列）で自動的に読み込み、600 DPI の 8 近傍黒点除去（約 20〜28 倍）と CCITT G4 ビットパック（約 3 倍）を高速化します。未ビルド時は純 Python / OpenCV 実装へ自動的にフォールバックします。

## OCRエンジン

| 指定 | 検出器 | 認識器 | 主な用途 |
|---|---|---|---|
| `--ocr-engine ndlocr` | NDLOCR-Lite v2.0.0 DEIMv2 | NDL PARSeqカスケード | **既定**。CPUで最速、縦中横既定対応（`enable_tcy=True`）・`--workers`時の遅延並列DEIMプール・白紙スキップ、レイアウト17分類、CC BY 4.0 |
| `--ocr-engine hybrid` | Yomitoku系DBNet | NDL系認識器 | Intel NPUで検出を高速化（`--device npu`）。出力は非商用（CC BY-NC-SA） |
| `--ocr-engine yomitoku` | Yomitoku DBNet | Yomitoku PARSeq | Apple SiliconのMPS処理 |
| `--ocr-engine paddle-vl-1.6` | PP-DocLayoutV3 | PaddleOCR-VL-1.6 | 文書構造を含むVLM解析 |

既定は 2026-11-22 に hybrid から ndlocr に変えました。評価セット（`bench/ocr_bench.py`）では認識精度が同等で、CPUでは約4倍速いためです。

YomitokuとNDL-OCRは、それぞれ自身の検出器と認識器を使用します。`hybrid` は
Yomitoku系の文字検出とNDL系の文字認識を組み合わせ、Yomitokuの図版レイアウト検出も
実行します。

```bash
# 既定: NDL-OCR Lite
hokusai-press run scan.pdf --out book.pdf

# Hybrid（Intel NPU）
hokusai-press run scan.pdf --out hybrid.pdf --ocr-engine hybrid --device npu

# 各ネイティブOCR
hokusai-press run scan.pdf --out yomitoku.pdf --ocr-engine yomitoku --device mps
hokusai-press run scan.pdf --out ndlocr.pdf --ocr-engine ndlocr --device cpu

# PaddleOCR-VL-1.6をローカルCPUで実行
hokusai-press run scan.pdf --out paddle-vl.pdf \
  --ocr-engine paddle-vl-1.6 --runtime paddle --device cpu

# Apple Silicon: PP-DocLayoutV3はCPU、PaddleOCR-VL認識はMLX/Metal
python -m mlx_vlm.server \
  --model huggingfinger0/PaddleOCR-VL-1.6-8bit --port 8111
hokusai-press run scan.pdf --out book.pdf \
  --ocr-engine paddle-vl-1.6 \
  --runtime mlx --device cpu \
  --mlx-model huggingfinger0/PaddleOCR-VL-1.6-8bit

# 小容量の初代4bitモデル（PaddleOCR-VL v1。1.6ではありません）
python -m mlx_vlm.server \
  --model mlx-community/PaddleOCR-VL-4bit --port 8111
hokusai-press run scan.pdf --out book-v1.pdf \
  --ocr-engine paddle-vl-1.6 \
  --runtime mlx --device cpu \
  --mlx-model mlx-community/PaddleOCR-VL-4bit
```

レイアウトと文字認識を個別に指定する場合は、`--layout-engine` と
`--text-engine` を使用します。

```bash
hokusai-press run scan.pdf --out book.pdf --device npu      # バッチ解析+生成 (Intel NPU)
hokusai-press run scan.pdf --out book.pdf --layout-engine none --text-engine ppocr-v6 --runtime onnxruntime --device npu
```

## 書籍スキャンの一括処理（段階別の出力）

元データのフォルダをまとめて処理し、文字層つきのPDFと、同じ画像で文字層を外したPDFを一度に出します。
モデルの読み込みはコマンド全体で1回だけなので、複数の本は1つのコマンドに渡してください。

```bash
hokusai-press run "元データ/*.pdf" --out "補正済み/OCR済/" --image-only-out "補正済み/00_倉庫/本文二値化/" \
  --suffix _HP --db hokusai.db --workers 2 --skip-existing
```

- `--suffix _HP`: 出力名に印を付けます（例 `img20261121_0001_HP.pdf`）。どのツールで作ったかを後から見分けるためです。
- `--image-only-out`: 文字層を取り除いた版の出力先です。画像は文字層つきの版とバイト単位で同じです。
- `--skip-existing`: 出力済みの本を飛ばします。途中で止まったバッチを再開するときに使います。

### 補正済み PDF を二値化する（`run --corrected-input`）

ScanTailor などで切り抜き・傾き・余白を補正した PDF に、本文の二値化と
写真・図版の階調処理を適用します。各頁を元 PDF の表示範囲に描画するので、
元の頁寸法と内容位置を使います。

```powershell
hokusai-press run "補正済み/書籍.pdf" --out "出力/" --suffix _HP --db corrected.db --corrected-input --no-ocr --keep-text-layer
```

上の例では元 PDF の検索用文字層を引き継ぎます。新しい文字層を作る場合は
`--no-ocr --keep-text-layer` を外して実行します。OCR は既定で有効です。
OCR の切り替えは `--no-ocr` で明示します。

| オプション | 効果 |
| --- | --- |
| `--corrected-input` | 用紙切り抜き、向き・傾き補正、影除去、余白・版面・ノンブルの処理、白紙の挿入・白塗りを省略。PDF の各頁の寸法と表示範囲を保持 |
| `--no-paper-crop` | スキャナ台から用紙を切り抜く処理を省略 |
| `--keep-orientation` | 本の向きに揃える回転を省略 |
| `--no-deskew` | 傾き補正と両面ペアによる傾きの再補正を省略 |
| `--no-shadow-removal` | 幾何解析・OCR 前処理・描画時の影除去を省略 |
| `--no-margin-normalize` | 余白・版面・ノンブルの整列と余白の白塗りを省略 |
| `--no-nombre-align` | ノンブル基準の追加整列を省略し、版面基準の調整を行う |
| `--split-spreads {auto,always,never}` | スキャンした見開きを単ページへ展開する。既定の `auto` は横長比率・スキャナ台・のどの影から冊子全体を判定する |
| `--split-order {auto,rtl,ltr}` | 両面の順序。既定の `auto` は縦書きなら右から、横書きなら左から並べる |
| `--keep-color-chart` | 見開き分割時に表紙の隣のカラーチャートも出力する |
| `--gutter-overlap-mm FLOAT` | 分割時にのどを越えて相手ページ側を含める幅。既定は `0.0` mm |
| `--no-folio-reader` | ノンブル専用の認識を省略。本文 OCR のノンブル情報は使用可能 |
| `--no-blank-insert` | 両面スキャンで欠落した白紙の補いを省略 |
| `--no-blank-cleanup` | OCR 結果に基づく既存白紙の全面白塗りを省略 |
| `--no-binarize` | 二値化を省略し、ページ全体をカラー画像として出力 |
| `--no-tone-restore` | `tone_restore` による自動階調復元を省略。検出済みの写真レイヤーは出力 |
| `--no-tone-overlays` | 二値ページ上の写真・図版の階調レイヤーを省略 |
| `--no-despeckle` | 二値画像の微小な黒点の除去を省略 |
| `--no-ocr` | 本文 OCR を省略。ノンブル専用の認識も省くには `--no-folio-reader` を併用 |
| `--no-text-layer` | OCR の結果を解析に使い、出力 PDF の検索用文字層を省略 |
| `--keep-text-layer` | 元 PDF の文字・座標を使う。`--corrected-input --no-ocr` が必要 |

見開きを分割するときも `run --pages` は原本PDFのコマ番号で指定します。
分割後の左右・順序・切り抜き位置を DB に保存し、`rebuild` で再利用します。

`--keep-text-layer` と `--no-text-layer` は排他です。階調レイヤーと微小黒点除去は
二値ページに適用されます。余白正規化を省略すると、両面ペアによる傾きの再補正に
必要な版面座標が得られません。白紙補いは、全頁を処理し、ノンブルや版面から
欠落を確認できた場合に行います。

`rebuild` は DB に保存した解析結果と描画オプションを使います。
解析段階の設定を変えるときは `run` を実行してください。

### 余白処理をせずに作り直す（`rebuild --margin-mode none`）

余白の切り抜き・白塗り・縁の影の除去をせず、スキャンした紙面全体を残して作り直します（傾きの補正と二値化だけ行います）。
各頁のパラメータとOCR結果はDBに残っているので、OCRはやり直しません。

```bash
hokusai-press rebuild "元データ/img20261121_0001.pdf" --doc img20261121_0001.pdf --db hokusai.db   --margin-mode none --out "OCR済/" --image-only-out "本文二値化/" --suffix _HP --workers 4
```

## 文字層だけを付け替える（`ocr`）

補正済みのPDF（ScanTailor の出力や、以前のOCR済みPDF）の画像には手を付けず、文字層だけを新しいOCRで作り直します。
古い文字層は取り除きます（`--keep-existing-text` で残す）。各頁を300dpiで描画してOCRします。

```bash
hokusai-press ocr "本文二値化/*.pdf" --out "OCR済/" --suffix "（OCR済）" --text
```

文字層のフォントは、同梱の Noto Sans JP に無い字だけをシステムのフォント（メイリオ・游ゴシックなど）で補います。
互換漢字（U+F900台など）は通常の字に畳むので、ふつうの字で検索できます。

## 書名への改名（`identify` → `rename`）

OCR済みPDFの文字層から奥付のISBNを探し、NDLサーチで書誌を引いて、`『本題ー副題ー』（著者 著、訳者 訳）.pdf` の形の名前を提案します。
裏表紙の広告に他の本のISBNが並んでいても、表紙・扉の文字と書名が最もよく合うものを選びます。NDLに送るのはISBNだけです。

```bash
hokusai-press identify "OCR済/*_HP（OCR済）.pdf" --csv 改名候補.csv --keep-suffix-after _HP
# 改名候補.csv の new_name を確かめ、必要なら直してから
hokusai-press rename --csv 改名候補.csv --dry-run
hokusai-press rename --csv 改名候補.csv
```

`identify` は何も改名しません。`note` に「要確認」とある行は、書名が表紙の文字と合わなかったものです。

## レビューと再生成

```bash
hokusai-press queue                                          # 要レビュー一覧
hokusai-press review                                         # レビューWeb UI
hokusai-press rebuild scan.pdf --doc scan.pdf --out book.pdf  # 修正後に再生成
hokusai-press learn --out model.json                        # 判断ログから学習
hokusai-press run scan.pdf --out book.pdf --learned-model model.json

# 保存済みOCR領域を再利用し、影除去・余白だけを再計算して再生成
hokusai-press remargin scan.pdf --out remargin.pdf --db hokusai.db

# PDFの頁番号（1始まり）で頁を指定してプレビュー処理、段階別時間も表示
hokusai-press run scan.pdf --out preview.pdf --pages 21-40 --profile
```

`--no-ocr` で OCR を省略し幾何処理＋ヒューリスティック分離のみでも動作します。
OCR/レイアウトは `--layout-engine` と `--text-engine` で別々に選択できます。
既定は `ndlocr`（2026-11-22 に `hybrid` から変更）です。Paddle 系では
`pp-structurev3` / `paddle-vl` をレイアウトに、`ppocr-v6` を文字OCRに選択できます。
旧 `--ocr-engine` はまとめ指定の互換オプションとして残しています。
Intel NPU で実機確認済みの Paddle 経路は `--text-engine ppocr-v6 --runtime onnxruntime
--device npu` です。`pp-structurev3` と `paddle-vl` は環境ごとのbackend制約が
大きいため、追加依存を用途別に分けています。

レビュー UI はフラグ付きページのみを表示し、各ページの「解析オーバーレイ
（傾き補正後＋内容枠＋領域分類＋ノンブル）」と「出力プレビュー」を並べて表示。
ページ種別（bw/gray/color）の上書きに加え、写真領域・内容枠・ノンブル枠をドラッグで
追加・編集し、領域を削除できます。判断は特徴量つきでログされ、`rebuild` が修正済み
パラメータと入力原本からPDFを再生成します。

### 種別は2軸 — 「bw ページの中のグレー画像」

処理は2軸で、混同しないことが重要です。

- **page kind**（`bw`/`gray`/`color`）= ページ**全体**のベース層コーデック。
  `gray`/`color` は「全面が写真・図版」「地紙ごと退色」など**全面トーン維持**が
  要るときの**フォールバック**。
- **region kind**（`text`/`figure`/`photo`）= **領域ごと**のトーン処理（本命）。
  `text`・`figure`(線画) は二値（くっきり）、`photo`(連続調) はその矩形だけ
  グレー/カラー JPEG として上に重ねます（MRC）。

したがって **bw ページ内のグレー写真は、page kind を bw のままにし、その範囲を
`photo` 領域として追加**します。文字は二値で鮮明・写真だけグレーで軽い、が同一
ページ内で両立します。`photo` 領域のグレー/カラーは既定で領域の彩度から自動判定
しますが、レビュー UI の **tone**（`auto`/`gray`/`color`）で固定もできます
（`Region.tone`、MRC のオーバーレイ符号化に反映）。

## NDL 分割 PDF の結合（`ndl-join`）

国立国会図書館デジタルコレクションの PDF は 100 コマ単位で分割ダウンロードされます。`hokusai-press ndl-join` は指定したファイル・フォルダ・glob から NDL PDF を PID ごとにまとめ、ブラウザの連番（無印・` (1)`・` (2)`…）順に埋め込み画像を再圧縮せず 1 冊の非暗号化 PDF へ結合します（境界コマ重複・途中 100 コマ未満・PID/書名不一致を検査し、異常時は停止します。`--force` で続行、`--dry-run` で確認のみ、`--name-by-title` で書名ベース命名）。結合した PDF を `hokusai-press run` に渡して処理します。

```bash
hokusai-press ndl-join ~/Downloads/digidepo_*.pdf --out joined/ --name-by-title
hokusai-press run joined/digidepo_12155404.pdf --out out/ --scan-layout auto
```

## ライセンス

- 本リポジトリのコード: **GPL-3.0-or-later**。精密傾き補正・ノンブル基準マージンは
  [ScanTailorAdvancedTATEGAKI](https://github.com/science-education/ScanTailorAdvancedTATEGAKI)
  （GPLv3）由来のロジックを移植するため、継承して GPLv3 とします。
- OCR エンジン [hybrid-ocr](https://github.com/science-education/Yomitoku_NDL-OCR-Lite)
  のYomiToku DBNetモデルはCC BY-NC-SA 4.0です。利用・成果物の条件は上流モデルの
  ライセンスを確認してください。OCR/レイアウトは差し替え可能な構成です。
- [NDL-OCR Lite](https://github.com/ndl-lab/ndlocr-lite) は国立国会図書館が
  CC BY 4.0で公開しています。各OCRモデルを利用する場合は、モデルごとのライセンスも
  確認してください。
- JBIG2エンコーダ [pyjbig2](https://github.com/science-education/pyjbig2)
  はApache-2.0です。`jbig2enc 0.32`由来のlossless generic-region方式で、
  シンボル辞書を使わないため文字置換リスクのある非可逆JBIG2ではありません。

## 状態

実装済み・検証済み（632 テスト、OpenCV 4 & 5 対応（`opencv-python>=4,<6`）、CI: Ubuntu/Windows/macOS）:
- 非破壊パラメータモデル + JSON/SQLite 永続化
- deskew（確信度つき、縦横書き両対応）
- ノンブル基準マージン正規化（パリティ別・均一判型・クリップなし・ノンブル縦アンカー）
- 1パスレンダラ + 物理ページサイズ（実書籍で 4.70×7.27 inch 均一を確認）
- 多層 MRC（二値テキスト層 G4/JBIG2 + 写真層 JPEG、字は鮮明・写真は軽量）
- 字/図/写真の峻別: OCR行認識、Yomitoku/PP-DocLayoutV3/NDL-OCRの図版領域、
  残差インク写真ヒューリスティック
- Yomitoku、NDLOCR-Lite v2.0.0、Hybrid、PP-OCRv6、PaddleOCR-VL-1.6を切り替え可能
- Apple SiliconではYomitoku MPSとPaddleOCR-VL MLXサーバーに対応
- バッチ → 低確信ページのみレビュー（解析オーバーレイ+出力プレビュー、種別/領域編集）
  → 判断ログ → rebuild（入力原本から再加工の累積なしで再生成）
- 写真領域・内容枠・ノンブル枠のドラッグ編集、領域削除、OCRなしの余白再計算
- 検索可能テキスト層
- **ストリーミング省メモリ実行 & 高速化**：全頁原画像の同時保持を廃止しピークメモリを約 61% 削減（128 頁で約 3.5 GB → 1.36 GB）、処理時間も約 2.1 倍高速化
- **オプション Rust コア（`rust/hokusai_core`）**：8 近傍黒点除去・G4 ビットパックを `rayon` 並列で高速化（未ビルド時は自動フォールバック）
- **NDLOCR-Lite v2.0.0 追従 & 並列最適化**：v2 モデル自動取得・縦中横既定対応・遅延並列 DEIM プール・白紙スキップ
- **アルゴリズム刷新**：`uint8` 2段階ピラミッド傾き補正、1D 区分定数 Viterbi DP によるノンブル配列・`/PageLabels` 生成、256 ビン 1D 最適量子化、`learn.py` の L2 正則化多項ロジスティック回帰（旧重心モデル互換）
- **共有メモリ IPC（`deim_worker`）**・SQLite WAL モード＆バッチ保存・WebUI LRU キャッシュ

次段: ノンブル基準マージンの綴じ方向対応（spine 整列）の本格 C++ 移植。
