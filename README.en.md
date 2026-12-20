# HokusaiPress

[日本語](README.md) | English | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | [한국어](README.ko.md)

A batch-processing application that automatically converts scanned PDFs into **cleanly formatted, lightweight, full-text searchable** e-book PDFs. It runs a non-destructive end-to-end pipeline covering deskew, margin and layout normalization, crisp text binarization with preserved photo/figure tones (MRC), and high-accuracy OCR searchable text layers (with optional per-page fine-tuning and re-rendering when needed).

## Design Philosophy (Inherited from ScanTailor)

**Never modify the original input.** Operations such as shadow removal during analysis are applied only to in-memory working images, and only *parameters* (skew angle, margin boxes, region classes, review decisions) are persisted. Because the final renderer always regenerates output directly from the original input, recompression and repeated processing artifacts never accumulate across intermediate images. Corrections made in the review UI are likewise parameter overrides and can be re-rendered from the same originals.

- Intermediate artifacts are not images, but [`PageParams`](src/hokusai_press/model.py) (skew, margins, regions, page kind, confidence, flags)
- OCR and geometric analysis run on working images (up to 300 dpi when DPI is known; up to 3000 px on the long edge when DPI is unknown). Final output is computed from the source image (for single-image scanned PDFs, the embedded image is extracted directly via pypdfium2)
- Deskew + crop + resolution normalization are combined into a single affine transform so the source image is warped only once

## Pipeline

```
Input (PDF / images)
  source.py     Source image extraction + working image for OCR (scale factor recorded)
  geometry/     Deskew (with confidence) / content box & folio-based margins
  content.py    Line recognition via selected OCR + layout detection → separate text/figure/photo from residual ink
  pipeline.py   Finalize parameters + flag low-confidence pages → persist to SQLite
  render.py     Single-pass warp from source image → searchable PDF (G4/JBIG2 + invisible text layer)
  webui/        Review flagged pages only → override → decision log → rebuild
```

## Installation

```bash
# Core features + Yomitoku / NDL-OCR / Hybrid + Web review UI
pip install -e .[ocr,web]

# Apple Silicon: includes MPS acceleration for Yomitoku
pip install -e ".[mac-ocr,web]"

# PaddleOCR-VL-1.6
pip install -e ".[paddle-vl,web]"

# Apple Silicon: accelerate PaddleOCR-VL recognition with MLX/Metal
pip install -e ".[mlx-vl,web]"
```

`pyjbig2` is installed automatically with the standard installation. No extra system commands are required.

`ndlocr-lite>=2.0.0` is installed from PyPI and automatically downloads and caches the v2 ONNX models (`*-261124.onnx`) on first run. On environments where an `onnxruntime==1.23.2` wheel is unavailable (such as Python 3.14 on macOS), use `pip install --no-deps ndlocr-lite>=2.0.0` and install a compatible `onnxruntime` separately.

### Optional: Rust Acceleration Core (`rust/hokusai_core`)

```bash
cd rust/hokusai_core && cargo build --release
```

When built, HokusaiPress automatically loads it via zero-copy `ctypes` (GIL-released, `rayon`-parallelized) to accelerate 600 DPI 8-neighbor despeckling (~20–28× faster) and CCITT G4 bit packing (~3× faster). When not built, it falls back automatically to the pure Python / OpenCV implementation.

## OCR Engines

| Flag | Detector | Recognizer | Primary Use Case |
|---|---|---|---|
| `--ocr-engine ndlocr` | NDLOCR-Lite v2.0.0 DEIMv2 | NDL PARSeq cascade | **Default.** Fastest on CPU; *tate-chu-yoko* (horizontal-in-vertical) enabled by default (`enable_tcy=True`), lazy parallel DEIM pool with `--workers`, blank-page skip, 17 layout classes, CC BY 4.0 |
| `--ocr-engine hybrid` | Yomitoku-based DBNet | NDL-based recognizer | Accelerates detection on Intel NPU (`--device npu`). Output is non-commercial (CC BY-NC-SA) |
| `--ocr-engine yomitoku` | Yomitoku DBNet | Yomitoku PARSeq | MPS processing on Apple Silicon |
| `--ocr-engine paddle-vl-1.6` | PP-DocLayoutV3 | PaddleOCR-VL-1.6 | VLM analysis including document structure |

The default was changed from `hybrid` to `ndlocr` on 2026-11-22. On the evaluation set (`bench/ocr_bench.py`), recognition accuracy is comparable while CPU throughput is roughly 4× faster.

Yomitoku and NDL-OCR each use their own detector and recognizer. `hybrid` combines Yomitoku-based text detection with NDL-based text recognition and also runs Yomitoku's figure/layout detection.

```bash
# Default: NDL-OCR Lite
hokusai-press run scan.pdf --out book.pdf

# Hybrid (Intel NPU)
hokusai-press run scan.pdf --out hybrid.pdf --ocr-engine hybrid --device npu

# Native OCR engines
hokusai-press run scan.pdf --out yomitoku.pdf --ocr-engine yomitoku --device mps
hokusai-press run scan.pdf --out ndlocr.pdf --ocr-engine ndlocr --device cpu

# Run PaddleOCR-VL-1.6 locally on CPU
hokusai-press run scan.pdf --out paddle-vl.pdf \
  --ocr-engine paddle-vl-1.6 --runtime paddle --device cpu

# Apple Silicon: PP-DocLayoutV3 on CPU, PaddleOCR-VL recognition on MLX/Metal
python -m mlx_vlm.server \
  --model huggingfinger0/PaddleOCR-VL-1.6-8bit --port 8111
hokusai-press run scan.pdf --out book.pdf \
  --ocr-engine paddle-vl-1.6 \
  --runtime mlx --device cpu \
  --mlx-model huggingfinger0/PaddleOCR-VL-1.6-8bit

# Compact first-generation 4-bit model (PaddleOCR-VL v1, not 1.6)
python -m mlx_vlm.server \
  --model mlx-community/PaddleOCR-VL-4bit --port 8111
hokusai-press run scan.pdf --out book-v1.pdf \
  --ocr-engine paddle-vl-1.6 \
  --runtime mlx --device cpu \
  --mlx-model mlx-community/PaddleOCR-VL-4bit
```

To specify layout detection and text recognition separately, use `--layout-engine` and `--text-engine`.

```bash
hokusai-press run scan.pdf --out book.pdf --device npu      # Batch analysis + generation (Intel NPU)
hokusai-press run scan.pdf --out book.pdf --layout-engine none --text-engine ppocr-v6 --runtime onnxruntime --device npu
```

## Batch Processing Book Scans (Staged Outputs)

Process a folder of raw scans in one go, producing both a PDF with a text layer and a PDF with the exact same images and no text layer. Models are loaded only once per command, so pass multiple books in a single invocation.

```bash
hokusai-press run "元データ/*.pdf" --out "補正済み/OCR済/" --image-only-out "補正済み/00_倉庫/本文二値化/" \
  --suffix _HP --db hokusai.db --workers 2 --skip-existing
```

- `--suffix _HP`: Appends a marker to output filenames (e.g., `img20261121_0001_HP.pdf`) so you can tell later which tool produced each file.
- `--image-only-out`: Destination for the version without a text layer. Images are byte-for-byte identical to the searchable version.
- `--skip-existing`: Skips books whose output already exists. Useful for resuming an interrupted batch.

### Binarizing Pre-Corrected PDFs (`run --corrected-input`)

Applies body text binarization and continuous-tone handling for photos/figures to PDFs whose cropping, skew, and margins were already corrected in ScanTailor or a similar tool. Each page is drawn within the original PDF's crop/display box, preserving original page dimensions and content placement.

```powershell
hokusai-press run "補正済み/書籍.pdf" --out "出力/" --suffix _HP --db corrected.db --corrected-input --no-ocr --keep-text-layer
```

The example above carries over the searchable text layer from the input PDF. To generate a new text layer instead, remove `--no-ocr --keep-text-layer`. OCR is enabled by default; disable it explicitly with `--no-ocr`.

| Option | Effect |
| --- | --- |
| `--corrected-input` | Skips paper cropping, orientation/deskew correction, shadow removal, margin/type-area/folio processing, and blank-page insertion/clearing. Preserves each PDF page's dimensions and display box |
| `--no-paper-crop` | Skips cropping the sheet from the scanner bed |
| `--keep-orientation` | Skips rotating pages to match book orientation |
| `--no-deskew` | Skips deskew correction and paired-page skew refinement |
| `--no-shadow-removal` | Skips shadow removal during geometric analysis, OCR preprocessing, and rendering |
| `--no-margin-normalize` | Skips aligning margins, text area, and folios, as well as whitening margins |
| `--no-nombre-align` | Skips additional folio-based alignment and aligns by text area instead |
| `--split-spreads {auto,always,never}` | Splits scanned two-page spreads into single pages. The default `auto` decides per booklet from landscape aspect ratio, scanner bed, and gutter shadow |
| `--split-order {auto,rtl,ltr}` | Ordering of the two halves. The default `auto` orders right-to-left for vertical writing and left-to-right for horizontal writing |
| `--keep-color-chart` | When splitting spreads, also outputs the color chart next to the cover |
| `--gutter-overlap-mm FLOAT` | Width extending past the gutter into the opposite page when splitting. Default is `0.0` mm |
| `--no-folio-reader` | Skips dedicated folio (page number) recognition. Folio data from body OCR can still be used |
| `--no-blank-insert` | Skips inserting blank pages missing from duplex scans |
| `--no-blank-cleanup` | Skips whitening existing blank pages based on OCR results |
| `--no-binarize` | Skips binarization and outputs entire pages as color images |
| `--no-tone-restore` | Skips automatic tonal restoration via `tone_restore`. Already-detected photo layers are still output |
| `--no-tone-overlays` | Omits continuous-tone overlays for photos/figures on binary pages |
| `--no-despeckle` | Skips removing tiny black specks from binary images |
| `--no-ocr` | Skips body OCR. Combine with `--no-folio-reader` to also skip dedicated folio recognition |
| `--no-text-layer` | Uses OCR results for analysis, but omits the searchable text layer from the output PDF |
| `--keep-text-layer` | Reuses text and coordinates from the source PDF. Requires `--corrected-input --no-ocr` |

Even when splitting spreads, `run --pages` takes frame numbers from the original source PDF. Left/right split side, order, and crop rectangles are stored in the DB and reused by `rebuild`.

`--keep-text-layer` and `--no-text-layer` are mutually exclusive. Tone overlays and despeckling apply to binary pages. Skipping margin normalization omits the text-area coordinates required for paired-page skew refinement. Blank-page insertion runs only when all pages are processed and missing pages can be confirmed from folios or text areas.

`rebuild` reuses the analysis results and rendering options stored in the DB. Re-run `run` whenever you change analysis-stage settings.

### Rebuilding Without Margin Processing (`rebuild --margin-mode none`)

Rebuilds PDFs while preserving the full scanned sheet without cropping margins, whitening borders, or removing edge shadows (only deskew and binarization are applied). Because each page's parameters and OCR results remain in the DB, OCR is not re-run.

```bash
hokusai-press rebuild "元データ/img20261121_0001.pdf" --doc img20261121_0001.pdf --db hokusai.db   --margin-mode none --out "OCR済/" --image-only-out "本文二値化/" --suffix _HP --workers 4
```

## Replacing Only the Text Layer (`ocr`)

Leaves the images of pre-corrected PDFs (such as ScanTailor outputs or previously OCR'd PDFs) untouched and rebuilds only the text layer using fresh OCR. Any existing text layer is stripped (pass `--keep-existing-text` to retain it). Each page is rendered at 300 dpi for OCR.

```bash
hokusai-press ocr "本文二値化/*.pdf" --out "OCR済/" --suffix "（OCR済）" --text
```

For the text layer font, only glyphs missing from the bundled Noto Sans JP are supplemented from system fonts (such as Meiryo or Yu Gothic). CJK compatibility ideographs (e.g., U+F900 block) are folded to standard code points so they remain searchable with ordinary characters.

## Renaming to Bibliographic Titles (`identify` → `rename`)

Searches the colophon ISBN inside the text layer of OCR'd PDFs, queries NDL Search for bibliographic records, and proposes filenames in the format `『本題ー副題ー』（著者 著、訳者 訳）.pdf` (i.e. `『Main Title — Subtitle —』(Author, Translator).pdf`). Even when back-cover advertisements list ISBNs for other books, it selects the record whose title best matches the cover and title-page text. Only the ISBN is sent to NDL.

```bash
hokusai-press identify "OCR済/*_HP（OCR済）.pdf" --csv 改名候補.csv --keep-suffix-after _HP
# Review new_name entries in 改名候補.csv (rename candidates) and edit if needed, then:
hokusai-press rename --csv 改名候補.csv --dry-run
hokusai-press rename --csv 改名候補.csv
```

`identify` does not rename any files. Rows marked `要確認` ("needs review") in the `note` column indicate titles that did not match the cover text.

## Review and Rebuild

```bash
hokusai-press queue                                          # List pages needing review
hokusai-press review                                         # Launch review web UI
hokusai-press rebuild scan.pdf --doc scan.pdf --out book.pdf  # Rebuild after edits
hokusai-press learn --out model.json                        # Train from decision log
hokusai-press run scan.pdf --out book.pdf --learned-model model.json

# Reuse saved OCR regions and recompute only shadow removal & margins
hokusai-press remargin scan.pdf --out remargin.pdf --db hokusai.db

# Preview specific 1-based PDF pages and print per-stage timings
hokusai-press run scan.pdf --out preview.pdf --pages 21-40 --profile
```

With `--no-ocr`, the pipeline also runs using only geometry processing plus heuristic separation. OCR and layout can be selected independently with `--layout-engine` and `--text-engine`. The default is `ndlocr` (changed from `hybrid` on 2026-11-22). In the Paddle family, you can select `pp-structurev3` or `paddle-vl` for layout and `ppocr-v6` for text OCR. The legacy `--ocr-engine` flag remains available as a combined shorthand. The Paddle path verified on real Intel NPU hardware is `--text-engine ppocr-v6 --runtime onnxruntime --device npu`. Because `pp-structurev3` and `paddle-vl` have substantial per-environment backend constraints, their optional dependencies are split by use case.

The review UI displays only flagged pages, showing each page's analysis overlay (deskewed image + content box + region classes + folio) side by side with the output preview. In addition to overriding the page kind (`bw`/`gray`/`color`), you can drag to add or edit photo regions, content boxes, and folio boxes, and delete regions. Decisions are logged with feature vectors, and `rebuild` regenerates the PDF from the updated parameters and original input.

### Two Independent Axes — "Grayscale Photos Inside a `bw` Page"

Classification uses two distinct axes, and it is important not to conflate them:

- **page kind** (`bw`/`gray`/`color`) = the base-layer codec for the **entire page**. `gray`/`color` is a **fallback** for cases requiring **full-page tone preservation**, such as full-bleed photos/plates or yellowed/faded paper.
- **region kind** (`text`/`figure`/`photo`) = **per-region** tone handling (the preferred approach). `text` and `figure` (line art) stay crisp binary, while `photo` (continuous tone) is overlaid solely inside its bounding rectangle as a gray/color JPEG (MRC).

Accordingly, **for a grayscale photo inside a `bw` page, keep the page kind as `bw` and add that rectangle as a `photo` region.** This keeps text razor-sharp and binary while storing only the photo as lightweight grayscale on the same page. Whether a `photo` region is encoded as grayscale or color is determined automatically by default from region saturation, and can also be pinned via **tone** (`auto`/`gray`/`color`) in the review UI (stored in `Region.tone` and reflected in MRC overlay encoding).

## Joining Split NDL PDFs (`ndl-join`)

PDFs from the National Diet Library Digital Collections are downloaded in chunks of 100 frames. `hokusai-press ndl-join` groups NDL PDFs from the specified files, folders, or globs by PID, orders them by browser duplicate suffix (none, ` (1)`, ` (2)`, …), and merges them into a single unencrypted PDF without recompressing embedded images. It checks for duplicate boundary frames, mid-sequence chunks shorter than 100 frames, and PID/title mismatches, stopping on anomalies (`--force` to continue, `--dry-run` to inspect only, `--name-by-title` for title-based filenames). Pass the resulting PDF to `hokusai-press run` for processing.

```bash
hokusai-press ndl-join ~/Downloads/digidepo_*.pdf --out joined/ --name-by-title
hokusai-press run joined/digidepo_12155404.pdf --out out/ --scan-layout auto
```

## License

- Code in this repository: **GPL-3.0-or-later**. Because precision deskew and folio-based margin logic are ported from [ScanTailorAdvancedTATEGAKI](https://github.com/science-education/ScanTailorAdvancedTATEGAKI) (GPLv3), this repository inherits GPLv3.
- The YomiToku DBNet model used by the OCR engine [hybrid-ocr](https://github.com/science-education/Yomitoku_NDL-OCR-Lite) is licensed under CC BY-NC-SA 4.0. Please check upstream model licenses for usage and output restrictions. OCR and layout backends are pluggable.
- [NDL-OCR Lite](https://github.com/ndl-lab/ndlocr-lite) is published by the National Diet Library under CC BY 4.0. Check each individual OCR model's license when using it.
- The JBIG2 encoder [pyjbig2](https://github.com/science-education/pyjbig2) is Apache-2.0. It uses the lossless generic-region mode derived from `jbig2enc 0.32` without a symbol dictionary, avoiding lossy JBIG2 character-substitution risks.

## Status

Implemented and verified (632 tests, OpenCV 4 & 5 compatible (`opencv-python>=4,<6`), CI: Ubuntu/Windows/macOS):
- Non-destructive parameter model + JSON/SQLite persistence
- Deskew (with confidence, supporting both vertical and horizontal text)
- Folio-based margin normalization (per-parity, uniform page size, no clipping, vertical folio anchor)
- Single-pass renderer + physical page dimensions (verified uniform 4.70×7.27 in on real books)
- Multi-layer MRC (binary text layer in G4/JBIG2 + JPEG photo layer: crisp text, lightweight photos)
- Text/figure/photo separation: OCR line recognition, figure regions from Yomitoku / PP-DocLayoutV3 / NDL-OCR, residual-ink photo heuristic
- Switchable Yomitoku, NDLOCR-Lite v2.0.0, Hybrid, PP-OCRv6, and PaddleOCR-VL-1.6 backends
- Yomitoku MPS and PaddleOCR-VL MLX server support on Apple Silicon
- Batch processing → review only low-confidence pages (analysis overlay + output preview, page-kind/region editing) → decision log → rebuild (re-rendered from original inputs with no cumulative degradation)
- Drag-to-edit photo regions, content boxes, and folio boxes; region deletion; margin recomputation without re-running OCR
- Searchable text layer
- **Streaming low-memory execution & speedup**: eliminated holding all full-page source images in memory simultaneously, reducing peak memory by ~61% (~3.5 GB → 1.36 GB on 128 pages) and speeding up total processing by ~2.1×
- **Optional Rust core (`rust/hokusai_core`)**: `rayon`-parallelized 8-neighbor despeckling and G4 bit packing (automatic fallback when unbuilt)
- **NDLOCR-Lite v2.0.0 support & parallel optimization**: automatic v2 model download, *tate-chu-yoko* enabled by default, lazy parallel DEIM pool, blank-page skip
- **Algorithm upgrades**: `uint8` two-stage pyramid deskew, 1D piecewise-constant Viterbi DP for folio sequencing and `/PageLabels` generation, 256-bin 1D optimal quantization, L2-regularized multinomial logistic regression in `learn.py` (backward compatible with legacy centroid models)
- **Shared-memory IPC (`deim_worker`)**, SQLite WAL mode & batched saves, WebUI LRU cache

Next step: full C++ port of binding-direction-aware (spine-aligned) folio-based margins.
