# HokusaiPress

[日本語](README.md) | [English](README.en.md) | [繁體中文](README.zh-TW.md) | 简体中文 | [한국어](README.ko.md)

这是一款将扫描版 PDF 自动转换为 **版面整洁、体积轻量、支持全文检索** 的电子书 PDF 批处理应用。通过非破坏性流水线，一键完成纠偏、页边距与版面统一、清晰的文字二值化与照片/图版阶调保留（MRC），以及高精度 OCR 透明文字层嵌入（需要时也可对个别页面进行微调并重新生成）。

## 设计理念（继承自 ScanTailor）

**绝不修改原始输入文件。** 分析阶段的去阴影等操作仅作用于内存中的工作图像，持久化保存的只是*参数*（倾斜角度、页边距框、区域类别、审核判定）。最终渲染器每次都直接从原始输入生成输出，因此不会累积中间图像的重复压缩与二次处理损耗。审核 UI 中的修改同样是“参数覆写”，可基于同一份原件随时重新生成。

- 中间产物不是图像，而是 [`PageParams`](src/hokusai_press/model.py)（倾斜角、页边距、区域、页面类型、置信度、标记）
- OCR / 几何分析使用工作图像（已知 DPI 时最高 300 dpi，DPI 未知时长边最高 3000 px）。最终图像基于原图计算（对于单图扫描 PDF，通过 pypdfium2 提取嵌入图像）
- 将纠偏（deskew）+ 裁剪 + 分辨率统一合并为单个仿射变换，对原图仅执行一次重采样（warp）

## 处理流程

```
输入(PDF/图像)
  source.py     原图提取 + OCR 工作图像（记录缩放倍率）
  geometry/     deskew（带置信度）/ 内容框与以页码为基准的页边距
  content.py    所选 OCR 的文本行识别 + 版面检测 → 从残差图像中区分文字/图形/照片
  pipeline.py   确定参数 + 标记低置信度页面 → 写入 SQLite
  render.py     从原图单次变换生成 → 可搜索 PDF（G4/JBIG2 + 透明文字层）
  webui/        仅审核被标记的页面 → 覆写参数 → 记录判定日志 → 重新生成
```

## 安装

```bash
# 基础功能 + Yomitoku / NDL-OCR / Hybrid + Web 审核 UI
pip install -e .[ocr,web]

# Apple Silicon：包含 Yomitoku 的 MPS 加速支持
pip install -e ".[mac-ocr,web]"

# PaddleOCR-VL-1.6
pip install -e ".[paddle-vl,web]"

# Apple Silicon：通过 MLX/Metal 加速 PaddleOCR-VL 识别
pip install -e ".[mlx-vl,web]"
```

常规安装会自动引入 `pyjbig2`，无需安装额外的系统命令行工具。

`ndlocr-lite>=2.0.0` 会从 PyPI 安装，并在首次运行时自动下载并缓存 v2 ONNX 模型（`*-261124.onnx`）。此外，在 Python 3.14 的 macOS 等环境中若暂无 `onnxruntime==1.23.2` 的预编译 wheel，请使用 `pip install --no-deps ndlocr-lite>=2.0.0`（并另行安装兼容的 `onnxruntime`）。

### 可选：Rust 加速核心（`rust/hokusai_core`）

```bash
cd rust/hokusai_core && cargo build --release
```

编译完成后，HokusaiPress 会通过零拷贝 `ctypes`（释放 GIL、`rayon` 并行）自动加载该核心，加速 600 DPI 下的 8 邻域黑点去除（约 20～28 倍）以及 CCITT G4 位打包（约 3 倍）。未编译时将自动回退至纯 Python / OpenCV 实现。

## OCR 引擎

| 参数值 | 检测器 | 识别器 | 主要用途 |
|---|---|---|---|
| `--ocr-engine ndlocr` | NDLOCR-Lite v2.0.0 DEIMv2 | NDL PARSeq 级联 | **默认**。CPU 上速度最快，默认支持纵中横（`enable_tcy=True`）、`--workers` 下的延迟并行 DEIM 池与空白页跳过，支持 17 类版面分类，CC BY 4.0 |
| `--ocr-engine hybrid` | Yomitoku 系 DBNet | NDL 系识别器 | 使用 Intel NPU 加速文本检测（`--device npu`）。输出结果限非商用（CC BY-NC-SA） |
| `--ocr-engine yomitoku` | Yomitoku DBNet | Yomitoku PARSeq | Apple Silicon 的 MPS 加速处理 |
| `--ocr-engine paddle-vl-1.6` | PP-DocLayoutV3 | PaddleOCR-VL-1.6 | 包含文档结构的 VLM 解析 |

默认引擎已于 2026-11-22 从 `hybrid` 切换为 `ndlocr`。在评估集（`bench/ocr_bench.py`）上，两者识别准确率相当，而 `ndlocr` 在 CPU 上快约 4 倍。

Yomitoku 和 NDL-OCR 各自使用自身的检测器与识别器。`hybrid` 将 Yomitoku 系文本检测与 NDL 系文本识别结合，同时运行 Yomitoku 的插图版面检测。

```bash
# 默认：NDL-OCR Lite
hokusai-press run scan.pdf --out book.pdf

# Hybrid（Intel NPU）
hokusai-press run scan.pdf --out hybrid.pdf --ocr-engine hybrid --device npu

# 各原生 OCR 引擎
hokusai-press run scan.pdf --out yomitoku.pdf --ocr-engine yomitoku --device mps
hokusai-press run scan.pdf --out ndlocr.pdf --ocr-engine ndlocr --device cpu

# 在本地 CPU 上运行 PaddleOCR-VL-1.6
hokusai-press run scan.pdf --out paddle-vl.pdf \
  --ocr-engine paddle-vl-1.6 --runtime paddle --device cpu

# Apple Silicon：PP-DocLayoutV3 运行在 CPU，PaddleOCR-VL 识别运行在 MLX/Metal
python -m mlx_vlm.server \
  --model huggingfinger0/PaddleOCR-VL-1.6-8bit --port 8111
hokusai-press run scan.pdf --out book.pdf \
  --ocr-engine paddle-vl-1.6 \
  --runtime mlx --device cpu \
  --mlx-model huggingfinger0/PaddleOCR-VL-1.6-8bit

# 轻量级初代 4bit 模型（PaddleOCR-VL v1，非 1.6）
python -m mlx_vlm.server \
  --model mlx-community/PaddleOCR-VL-4bit --port 8111
hokusai-press run scan.pdf --out book-v1.pdf \
  --ocr-engine paddle-vl-1.6 \
  --runtime mlx --device cpu \
  --mlx-model mlx-community/PaddleOCR-VL-4bit
```

如需分别指定版面分析与文字识别引擎，请使用 `--layout-engine` 和 `--text-engine`。

```bash
hokusai-press run scan.pdf --out book.pdf --device npu      # 批量解析并生成 (Intel NPU)
hokusai-press run scan.pdf --out book.pdf --layout-engine none --text-engine ppocr-v6 --runtime onnxruntime --device npu
```

## 书籍扫描批量处理（分阶段输出）

批量处理原始文件目录，一次性输出带文字层的 PDF，以及图像完全相同但不含文字层的 PDF。整个命令只加载一次模型，因此建议将多本书籍传给同一条命令处理。

```bash
hokusai-press run "元データ/*.pdf" --out "補正済み/OCR済/" --image-only-out "補正済み/00_倉庫/本文二値化/" \
  --suffix _HP --db hokusai.db --workers 2 --skip-existing
```

- `--suffix _HP`：在输出文件名末尾添加标记（例如 `img20261121_0001_HP.pdf`），方便日后区分是由哪个工具生成的。
- `--image-only-out`：去除文字层版本的输出目录。其中的图像与带文字层版本在字节层面完全一致。
- `--skip-existing`：跳过已输出的书籍，用于在批处理中断后继续执行。

### 对已校正 PDF 执行二值化（`run --corrected-input`）

对已经过 ScanTailor 等工具完成裁剪、纠偏和页边距校正的 PDF，应用正文二值化以及照片/插图的灰阶处理。每页都按原 PDF 的显示范围渲染，完整保留原有的页面尺寸与内容位置。

```powershell
hokusai-press run "補正済み/書籍.pdf" --out "出力/" --suffix _HP --db corrected.db --corrected-input --no-ocr --keep-text-layer
```

上例会保留原 PDF 的可搜索文字层。若需重新生成文字层，请去掉 `--no-ocr --keep-text-layer`。OCR 默认启用，需通过 `--no-ocr` 显式关闭。

| 选项 | 作用 |
| --- | --- |
| `--corrected-input` | 跳过纸张裁剪、方向与倾斜校正、去阴影、页边距/版面/页码对齐以及空白页插入与涂白；保留原 PDF 各页的尺寸与显示范围 |
| `--no-paper-crop` | 跳过从扫描仪底板裁剪纸张的处理 |
| `--keep-orientation` | 跳过将页面旋转至书籍正向的处理 |
| `--no-deskew` | 跳过倾斜校正及基于双页配对的二次倾斜校正 |
| `--no-shadow-removal` | 跳过几何分析、OCR 预处理及渲染阶段的去阴影处理 |
| `--no-margin-normalize` | 跳过页边距、版面、页码的对齐以及页边距涂白 |
| `--no-nombre-align` | 跳过以页码为基准的附加对齐，仅按版面进行调整 |
| `--split-spreads {auto,always,never}` | 将扫描的双页跨页拆分为单页。默认 `auto` 会根据宽高比、扫描仪底板及书脊阴影判断整册书 |
| `--split-order {auto,rtl,ltr}` | 双页排列顺序。默认 `auto` 对竖排书籍按从右到左排列，对横排书籍按从左到右排列 |
| `--keep-color-chart` | 拆分跨页时同时输出封面旁的色卡 |
| `--gutter-overlap-mm FLOAT` | 拆分时跨过书脊保留对侧页面内容的宽度，默认为 `0.0` mm |
| `--no-folio-reader` | 跳过专用的页码识别；仍可使用正文 OCR 获取的页码信息 |
| `--no-blank-insert` | 跳过双面扫描中缺失空白页的自动补齐 |
| `--no-blank-cleanup` | 跳过根据 OCR 结果对已有空白页进行的整页涂白 |
| `--no-binarize` | 跳过二值化，整页以彩色图像输出 |
| `--no-tone-restore` | 跳过 `tone_restore` 自动灰阶/色调恢复；已检测到的照片图层仍会输出 |
| `--no-tone-overlays` | 跳过二值页面上的照片/插图灰阶图层 |
| `--no-despeckle` | 跳过二值图像上的微小黑点去除 |
| `--no-ocr` | 跳过正文 OCR；若需同时跳过专用页码识别，请配合 `--no-folio-reader` |
| `--no-text-layer` | 将 OCR 结果仅用于分析，不在输出 PDF 中写入可搜索文字层 |
| `--keep-text-layer` | 直接复用原 PDF 的文字与坐标，需同时指定 `--corrected-input --no-ocr` |

拆分双页跨页时，`run --pages` 同样按原始 PDF 的页序（画面编号）指定。拆分后的左右关系、顺序与裁剪位置会保存在数据库中，供 `rebuild` 复用。

`--keep-text-layer` 与 `--no-text-layer` 互斥。灰阶图层与微小黑点去除仅适用于二值页面。如果跳过页边距规范化，将无法获得双页配对二次纠偏所需的版面坐标。空白页补齐仅在处理全书所有页面、且通过页码或版面确认存在缺页时执行。

`rebuild` 会复用数据库中保存的分析结果与渲染选项。如需修改分析阶段的参数，请重新运行 `run`。

### 不做页边距处理直接重新生成（`rebuild --margin-mode none`）

不执行页边距裁剪、涂白及边缘阴影去除，完整保留扫描纸面重新生成（仅执行纠偏与二值化）。由于各页的参数与 OCR 结果仍保存在数据库中，不会重新运行 OCR。

```bash
hokusai-press rebuild "元データ/img20261121_0001.pdf" --doc img20261121_0001.pdf --db hokusai.db   --margin-mode none --out "OCR済/" --image-only-out "本文二値化/" --suffix _HP --workers 4
```

## 仅替换文字层（`ocr`）

不改动已校正 PDF（ScanTailor 输出或旧版 OCR PDF）的图像，仅用新版 OCR 重新生成文字层。默认会移除原有文字层（使用 `--keep-existing-text` 可保留）。每页会按 300 dpi 渲染后执行 OCR。

```bash
hokusai-press ocr "本文二値化/*.pdf" --out "OCR済/" --suffix "（OCR済）" --text
```

文字层字体仅在内置的 Noto Sans JP 缺少字形时，才使用系统字体（如メイリオ、游ゴシック等）补全。兼容汉字（U+F900 区段等）会被折叠为标准汉字，以便用常规字形检索。

## 按书名重命名（`identify` → `rename`）

从 OCR 后 PDF 的文字层中查找版权页的 ISBN，通过 NDL Search 查询书目信息，并生成形如 `『本題ー副題ー』（著者 著、訳者 訳）.pdf` 的建议文件名。即使封底广告中包含其他书籍的 ISBN，也会优先选择与封面、扉页文字最匹配的那一项。发送到 NDL 的信息仅限 ISBN。

```bash
hokusai-press identify "OCR済/*_HP（OCR済）.pdf" --csv 改名候補.csv --keep-suffix-after _HP
# 检查 改名候補.csv 中的 new_name，如有需要请先手动修正
hokusai-press rename --csv 改名候補.csv --dry-run
hokusai-press rename --csv 改名候補.csv
```

`identify` 不会直接修改任何文件名。`note` 列标有「要確認」的行，表示书名与封面文字未能匹配。

## 审核与重新生成

```bash
hokusai-press queue                                          # 查看待审核列表
hokusai-press review                                         # 启动审核 Web UI
hokusai-press rebuild scan.pdf --doc scan.pdf --out book.pdf  # 修正后重新生成
hokusai-press learn --out model.json                        # 从判定日志学习
hokusai-press run scan.pdf --out book.pdf --learned-model model.json

# 复用已保存的 OCR 区域，仅重算去阴影与页边距并重新生成
hokusai-press remargin scan.pdf --out remargin.pdf --db hokusai.db

# 按 PDF 页码（从 1 开始）指定页面进行预览处理，并输出各阶段耗时
hokusai-press run scan.pdf --out preview.pdf --pages 21-40 --profile
```

指定 `--no-ocr` 可跳过 OCR，仅执行几何处理与启发式区域分离。OCR 与版面分析可通过 `--layout-engine` 和 `--text-engine` 分别指定；默认引擎为 `ndlocr`（2026-11-22 起由 `hybrid` 切换）。Paddle 系中可选用 `pp-structurev3` / `paddle-vl` 进行版面分析、`ppocr-v6` 进行文字 OCR。旧参数 `--ocr-engine` 作为统一指定的兼容选项予以保留。已在 Intel NPU 真机上验证的 Paddle 路径为 `--text-engine ppocr-v6 --runtime onnxruntime --device npu`。由于 `pp-structurev3` 与 `paddle-vl` 在不同环境下的后端约束差异较大，相关可选依赖已按用途拆分。

审核 UI 仅展示被标记的页面，并排显示每页的“分析叠加图（纠偏后 + 内容框 + 区域分类 + 页码）”与“输出预览”。除了覆写页面类型（`bw`/`gray`/`color`）外，还可通过拖拽新增或编辑照片区域、内容框及页码框，或删除区域。所有判定都会连同特征一起记录到日志中，`rebuild` 将基于修正后的参数和原始输入重新生成 PDF。

### 类型分为两个维度——“bw 页面中的灰度照片”

处理逻辑分为两个维度，切勿混淆：

- **page kind**（`bw`/`gray`/`color`）= **整页**基础层的编码方式。`gray`/`color` 仅作为“整页均为照片/图版”“底纸整体褪色”等需要**全页保留灰阶/色彩**时的**回退方案**。
- **region kind**（`text`/`figure`/`photo`）= **单个区域**的色调处理（主力方式）。`text`、`figure`（线稿）以二值方式编码（边缘锐利）；`photo`（连续调）仅将该矩形区域作为灰度/彩色 JPEG 叠加在上方（MRC）。

因此，**bw 页面内的灰度照片应保持 page kind 为 `bw`，并将该区域添加为 `photo` 区域**。这样即可在同一页面内兼顾“文字二值锐利、照片灰度轻量”。`photo` 区域的灰度/彩色模式默认根据区域饱和度自动判定，也可在审核 UI 中通过 **tone**（`auto`/`gray`/`color`）手动固定（对应 `Region.tone`，作用于 MRC 叠加层编码）。

## 合并 NDL 分卷 PDF（`ndl-join`）

日本国立国会图书馆数字馆藏的 PDF 会按每 100 页分卷下载。`hokusai-press ndl-join` 会从指定的文件、目录或 glob 中按 PID 对 NDL PDF 分组，按浏览器下载序号（无后缀、` (1)`、` (2)`……）顺序合并为单个未加密 PDF，且不对嵌入图像进行二次压缩（会自动检查边界页重复、中间分卷不足 100 页、PID/书名不一致等异常并停止；可配合 `--force` 强制继续、`--dry-run` 仅做检查、`--name-by-title` 按书名命名）。合并后的 PDF 可直接交给 `hokusai-press run` 处理。

```bash
hokusai-press ndl-join ~/Downloads/digidepo_*.pdf --out joined/ --name-by-title
hokusai-press run joined/digidepo_12155404.pdf --out out/ --scan-layout auto
```

## 许可证

- 本仓库代码：**GPL-3.0-or-later**。由于精密倾斜校正与以页码为基准的页边距逻辑移植自 [ScanTailorAdvancedTATEGAKI](https://github.com/science-education/ScanTailorAdvancedTATEGAKI)（GPLv3），因此本项目继承 GPLv3 协议。
- OCR 引擎 [hybrid-ocr](https://github.com/science-education/Yomitoku_NDL-OCR-Lite) 所使用的 YomiToku DBNet 模型采用 CC BY-NC-SA 4.0 协议。使用与产出物相关条款请查阅上游模型许可证。OCR 与版面分析模块采用可替换架构。
- [NDL-OCR Lite](https://github.com/ndl-lab/ndlocr-lite) 由日本国立国会图书馆以 CC BY 4.0 协议开源发布。使用各 OCR 模型时，请同时确认对应模型的许可证。
- JBIG2 编码器 [pyjbig2](https://github.com/science-education/pyjbig2) 采用 Apache-2.0 协议。其基于 `jbig2enc 0.32` 的无损通用区域（lossless generic-region）模式，不使用符号字典，因此不会出现有损 JBIG2 常见的字符替换风险。

## 当前状态

已实现并验证（632 个测试，兼容 OpenCV 4 & 5（`opencv-python>=4,<6`），CI：Ubuntu/Windows/macOS）：
- 非破坏性参数模型 + JSON/SQLite 持久化
- deskew（带置信度，同时支持竖排与横排）
- 以页码为基准的页边距规范化（区分奇偶页、统一开本尺寸、无裁切、页码纵向锚定）
- 单次变换渲染器 + 物理页面尺寸（实测书籍稳定统一为 4.70×7.27 inch）
- 多层 MRC（二值文字层 G4/JBIG2 + 照片层 JPEG，文字锐利且照片体积轻量）
- 文字/图形/照片区分：OCR 行识别、Yomitoku/PP-DocLayoutV3/NDL-OCR 图版区域检测、残差墨迹照片启发式识别
- 可切换使用 Yomitoku、NDLOCR-Lite v2.0.0、Hybrid、PP-OCRv6、PaddleOCR-VL-1.6
- 在 Apple Silicon 上支持 Yomitoku MPS 与 PaddleOCR-VL MLX 服务
- 批处理 → 仅审核低置信度页面（分析叠加图 + 输出预览、类型/区域编辑）→ 判定日志 → `rebuild`（直接基于原始输入重新生成，无二次加工累积）
- 照片区域、内容框、页码框的拖拽编辑，区域删除，以及跳过 OCR 的页边距重算
- 可搜索文字层
- **流式低内存执行与加速**：不再同时驻留全书原图，峰值内存降低约 61%（128 页从约 3.5 GB 降至 1.36 GB），处理速度提升约 2.1 倍
- **可选 Rust 核心（`rust/hokusai_core`）**：通过 `rayon` 并行加速 8 邻域黑点去除与 G4 位打包（未编译时自动回退）
- **跟进 NDLOCR-Lite v2.0.0 与并行优化**：自动拉取 v2 模型、默认支持纵中横、延迟并行 DEIM 池、跳过空白页
- **算法升级**：`uint8` 两级金字塔倾斜校正、基于 1D 分段常数 Viterbi DP 的页码序列与 `/PageLabels` 生成、256 bin 1D 最优量化、`learn.py` 引入 L2 正则化多项逻辑回归（兼容旧版质心模型）
- **共享内存 IPC（`deim_worker`）**、SQLite WAL 模式与批量写入、WebUI LRU 缓存

下一步：将页码基准页边距的装订方向支持（spine 对齐）完整从 C++ 移植过来。
