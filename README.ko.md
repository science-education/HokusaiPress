# HokusaiPress

[日本語](README.md) | [English](README.en.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | 한국어

스캔 PDF를 **깔끔하게 정돈되고, 용량이 가벼우며, 전문 검색이 가능한** 전자책 PDF로 자동 변환하는
배치 처리 애플리케이션입니다. 기울기·여백·판면 통일부터 선명한 본문 이진화와 사진·도판 계조
유지(MRC), 고정밀 OCR 기반 투명 텍스트 레이어 삽입까지 비파괴 파이프라인으로 일괄 처리합니다
(필요 시 개별 페이지 미세 조정 및 재생성도 지원).

## 설계 철학(ScanTailor에서 계승)

**입력 원본은 절대 덮어쓰지 않습니다.** 분석 시 그림자 제거 등은 메모리상의 작업 이미지에만 적용하고,
영구 저장하는 것은 *파라미터*(기울기 각도, 여백 프레임, 영역 클래스, 판단 기록)입니다. 최종 렌더러는
매번 입력 원본으로부터 출력을 생성하므로 중간 이미지의 재압축·재가공 손실이 누적되지 않습니다.
검수 UI에서의 수정도 '파라미터 재정의'로 처리되며, 동일한 원본에서 다시 생성할 수 있습니다.

- 중간 산출물은 이미지가 아닌 [`PageParams`](src/hokusai_press/model.py)(기울기·여백·
  영역·페이지 유형·신뢰도·플래그)
- OCR/기하 분석에는 작업 이미지 사용(알려진 DPI에서는 최대 300 dpi, DPI 불명 시 긴 변 최대
  3000 px). 최종 이미지는 원본 이미지(단일 이미지 스캔 PDF라면 내장 이미지를
  pypdfium2로 추출)에서 계산
- 기울기 보정(deskew) + 자르기 + 해상도 통일을 하나의 아핀 변환으로 합성해 원본 이미지를 한 번만 워프

## 파이프라인

```
입력(PDF/이미지)
  source.py     원본 이미지 추출 + OCR용 작업 이미지(배율 기록)
  geometry/     deskew(신뢰도 포함) / 내용 박스·논브르 기준 여백
  content.py    선택한 OCR의 행 인식 + 레이아웃 검출 → 잔차 사진 기반 문자/도판/사진 정밀 분류
  pipeline.py   파라미터 확정 + 저신뢰 페이지 플래그 지정 → SQLite 저장
  render.py     원본 이미지에서 1패스 워프 → 검색 가능 PDF(G4/JBIG2 + 투명 텍스트 레이어)
  webui/        플래그된 페이지만 검수 → 재정의 → 판단 로그 → 재생성
```

## 설치

```bash
# 기본 기능 + Yomitoku / NDL-OCR / Hybrid + 웹 검수 UI
pip install -e .[ocr,web]

# Apple Silicon: Yomitoku의 MPS 가속 포함 구성
pip install -e ".[mac-ocr,web]"

# PaddleOCR-VL-1.6
pip install -e ".[paddle-vl,web]"

# Apple Silicon: PaddleOCR-VL 인식을 MLX/Metal로 가속
pip install -e ".[mlx-vl,web]"
```

`pyjbig2`는 일반 설치 시 자동으로 함께 설치됩니다. 추가 시스템 명령어는 필요하지 않습니다.

`ndlocr-lite>=2.0.0`은 PyPI에서 설치되며, 최초 실행 시 v2 ONNX 모델(`*-261124.onnx`)을 자동으로 다운로드하여 캐시합니다. 단, Python 3.14 macOS 환경 등에서 `onnxruntime==1.23.2` 휠이 제공되지 않는 경우에는 `pip install --no-deps ndlocr-lite>=2.0.0`을 사용하세요(호환되는 `onnxruntime`은 별도 설치).

### 선택 사항: Rust 가속 코어(`rust/hokusai_core`)

```bash
cd rust/hokusai_core && cargo build --release
```

빌드해 두면 HokusaiPress가 제로 카피 `ctypes`(GIL 미점유·`rayon` 병렬)로 자동 로드하여 600 DPI 8-이웃 흑점 제거(약 20~28배)와 CCITT G4 비트 팩(약 3배)을 가속합니다. 빌드하지 않은 경우 순수 Python / OpenCV 구현으로 자동 폴백합니다.

## OCR 엔진

| 옵션 | 검출기 | 인식기 | 주요 용도 |
|---|---|---|---|
| `--ocr-engine ndlocr` | NDLOCR-Lite v2.0.0 DEIMv2 | NDL PARSeq 캐스케이드 | **기본값**. CPU에서 가장 빠름, 세로중가로(縦中横) 기본 지원(`enable_tcy=True`), `--workers` 사용 시 지연 병렬 DEIM 풀·빈 페이지 건너뛰기, 레이아웃 17분류, CC BY 4.0 |
| `--ocr-engine hybrid` | Yomitoku 계열 DBNet | NDL 계열 인식기 | Intel NPU로 검출 가속(`--device npu`). 출력물은 비상업적 용도(CC BY-NC-SA) |
| `--ocr-engine yomitoku` | Yomitoku DBNet | Yomitoku PARSeq | Apple Silicon MPS 처리 |
| `--ocr-engine paddle-vl-1.6` | PP-DocLayoutV3 | PaddleOCR-VL-1.6 | 문서 구조를 포함한 VLM 분석 |

기본값은 2026-11-22에 `hybrid`에서 `ndlocr`로 변경되었습니다. 평가 세트(`bench/ocr_bench.py`)에서 인식 정확도가 동등하면서도 CPU 처리 속도가 약 4배 빠르기 때문입니다.

Yomitoku와 NDL-OCR은 각각 자체 검출기와 인식기를 사용합니다. `hybrid`는
Yomitoku 계열의 문자 검출과 NDL 계열의 문자 인식을 결합하고, Yomitoku의 도판 레이아웃 검출도
함께 실행합니다.

```bash
# 기본값: NDL-OCR Lite
hokusai-press run scan.pdf --out book.pdf

# Hybrid(Intel NPU)
hokusai-press run scan.pdf --out hybrid.pdf --ocr-engine hybrid --device npu

# 각 네이티브 OCR
hokusai-press run scan.pdf --out yomitoku.pdf --ocr-engine yomitoku --device mps
hokusai-press run scan.pdf --out ndlocr.pdf --ocr-engine ndlocr --device cpu

# PaddleOCR-VL-1.6을 로컬 CPU에서 실행
hokusai-press run scan.pdf --out paddle-vl.pdf \
  --ocr-engine paddle-vl-1.6 --runtime paddle --device cpu

# Apple Silicon: PP-DocLayoutV3는 CPU, PaddleOCR-VL 인식은 MLX/Metal
python -m mlx_vlm.server \
  --model huggingfinger0/PaddleOCR-VL-1.6-8bit --port 8111
hokusai-press run scan.pdf --out book.pdf \
  --ocr-engine paddle-vl-1.6 \
  --runtime mlx --device cpu \
  --mlx-model huggingfinger0/PaddleOCR-VL-1.6-8bit

# 소용량 초기 4bit 모델(PaddleOCR-VL v1. 1.6이 아님)
python -m mlx_vlm.server \
  --model mlx-community/PaddleOCR-VL-4bit --port 8111
hokusai-press run scan.pdf --out book-v1.pdf \
  --ocr-engine paddle-vl-1.6 \
  --runtime mlx --device cpu \
  --mlx-model mlx-community/PaddleOCR-VL-4bit
```

레이아웃과 문자 인식을 개별적으로 지정하려면 `--layout-engine`과
`--text-engine`을 사용합니다.

```bash
hokusai-press run scan.pdf --out book.pdf --device npu      # 배치 분석+생성 (Intel NPU)
hokusai-press run scan.pdf --out book.pdf --layout-engine none --text-engine ppocr-v6 --runtime onnxruntime --device npu
```

## 도서 스캔 일괄 처리(단계별 출력)

원본 데이터 폴더를 한꺼번에 처리하여, 텍스트 레이어가 포함된 PDF와 동일한 이미지에서 텍스트 레이어만 제거한 PDF를 한 번에 출력합니다.
모델 로드는 명령어 전체에서 1회만 수행되므로 여러 권의 책은 하나의 명령어에 함께 전달하세요.

```bash
hokusai-press run "元データ/*.pdf" --out "補正済み/OCR済/" --image-only-out "補正済み/00_倉庫/本文二値化/" \
  --suffix _HP --db hokusai.db --workers 2 --skip-existing
```

- `--suffix _HP`: 출력 파일명에 식별 표식을 붙입니다(예: `img20261121_0001_HP.pdf`). 나중에 어느 도구로 생성했는지 구분하기 위함입니다.
- `--image-only-out`: 텍스트 레이어를 제거한 버전의 출력 경로입니다. 이미지는 텍스트 레이어 포함 버전과 바이트 단위로 동일합니다.
- `--skip-existing`: 이미 출력된 책은 건너뜁니다. 중간에 중단된 배치 작업을 재개할 때 사용합니다.

### 보정된 PDF 이진화(`run --corrected-input`)

ScanTailor 등으로 자르기·기울기·여백을 이미 보정한 PDF에 본문 이진화와
사진·도판 계조 처리를 적용합니다. 각 페이지를 원본 PDF의 표시 영역에 맞춰 렌더링하므로
원본 페이지 크기와 내용 위치를 그대로 유지합니다.

```powershell
hokusai-press run "補正済み/書籍.pdf" --out "出力/" --suffix _HP --db corrected.db --corrected-input --no-ocr --keep-text-layer
```

위 예시에서는 원본 PDF의 검색용 텍스트 레이어를 그대로 승계합니다. 새 텍스트 레이어를 만들려면
`--no-ocr --keep-text-layer`를 제외하고 실행하세요. OCR은 기본값으로 활성화되어 있으며,
OCR을 끄려면 `--no-ocr`를 명시합니다.

| 옵션 | 효과 |
| --- | --- |
| `--corrected-input` | 용지 자르기, 방향·기울기 보정, 그림자 제거, 여백·판면·논브르 처리, 빈 페이지 삽입·흰색 채우기를 생략. PDF 각 페이지의 크기와 표시 영역 유지 |
| `--no-paper-crop` | 스캐너 베드에서 용지를 잘라내는 처리 생략 |
| `--keep-orientation` | 책 방향에 맞추는 회전 생략 |
| `--no-deskew` | 기울기 보정 및 양면 쌍 기반 기울기 재보정 생략 |
| `--no-shadow-removal` | 기하 분석·OCR 전처리·렌더링 시 그림자 제거 생략 |
| `--no-margin-normalize` | 여백·판면·논브르 정렬 및 여백 흰색 채우기 생략 |
| `--no-nombre-align` | 논브르 기준 추가 정렬을 생략하고 판면 기준으로 조정 |
| `--split-spreads {auto,always,never}` | 스캔한 펼침면을 단면 페이지로 분할. 기본값 `auto`는 가로 비율·스캐너 베드·제본선 그림자를 보고 책 전체 단위로 판정 |
| `--split-order {auto,rtl,ltr}` | 양면 순서. 기본값 `auto`는 세로쓰기면 오른쪽부터, 가로쓰기면 왼쪽부터 배열 |
| `--keep-color-chart` | 펼침면 분할 시 표지 옆의 컬러 차트도 함께 출력 |
| `--gutter-overlap-mm FLOAT` | 분할 시 제본선을 넘어 반대쪽 페이지를 포함할 폭. 기본값 `0.0` mm |
| `--no-folio-reader` | 논브르 전용 인식 생략. 본문 OCR에서 얻은 논브르 정보는 사용 가능 |
| `--no-blank-insert` | 양면 스캔에서 누락된 빈 페이지 보완 생략 |
| `--no-blank-cleanup` | OCR 결과에 따라 기존 빈 페이지를 전체 흰색으로 채우는 처리 생략 |
| `--no-binarize` | 이진화를 생략하고 페이지 전체를 컬러 이미지로 출력 |
| `--no-tone-restore` | `tone_restore`에 의한 자동 계조 복원 생략. 이미 검출된 사진 레이어는 출력 |
| `--no-tone-overlays` | 이진 페이지 위의 사진·도판 계조 레이어 생략 |
| `--no-despeckle` | 이진 이미지의 미세한 흑점 제거 생략 |
| `--no-ocr` | 본문 OCR 생략. 논브르 전용 인식도 끄려면 `--no-folio-reader`와 함께 사용 |
| `--no-text-layer` | OCR 결과를 분석에만 사용하고 출력 PDF의 검색용 텍스트 레이어 생략 |
| `--keep-text-layer` | 원본 PDF의 문자·좌표 사용. `--corrected-input --no-ocr` 필요 |

펼침면을 분할할 때도 `run --pages`는 원본 PDF의 컷 번호로 지정합니다.
분할 후의 좌우·순서·자르기 위치는 DB에 저장되며 `rebuild`에서 재사용됩니다.

`--keep-text-layer`와 `--no-text-layer`는 상호 배타적입니다. 계조 레이어와 미세 흑점 제거는
이진 페이지에 적용됩니다. 여백 정규화를 생략하면 양면 쌍 기반 기울기 재보정에
필요한 판면 좌표를 얻을 수 없습니다. 빈 페이지 보완은 전체 페이지를 처리하고 논브르나 판면에서
누락이 확인된 경우에만 수행됩니다.

`rebuild`는 DB에 저장된 분석 결과와 렌더링 옵션을 사용합니다.
분석 단계의 설정을 변경하려면 `run`을 다시 실행하세요.

### 여백 처리 없이 다시 생성하기(`rebuild --margin-mode none`)

여백 자르기·흰색 채우기·가장자리 그림자 제거를 수행하지 않고 스캔한 지면 전체를 유지한 채 다시 생성합니다(기울기 보정과 이진화만 수행).
각 페이지의 파라미터와 OCR 결과가 DB에 남아 있으므로 OCR을 다시 실행하지 않습니다.

```bash
hokusai-press rebuild "元データ/img20261121_0001.pdf" --doc img20261121_0001.pdf --db hokusai.db   --margin-mode none --out "OCR済/" --image-only-out "本文二値化/" --suffix _HP --workers 4
```

## 텍스트 레이어만 교체하기(`ocr`)

보정된 PDF(ScanTailor 출력물이나 이전에 OCR 처리한 PDF)의 이미지는 건드리지 않고, 텍스트 레이어만 새 OCR로 다시 생성합니다.
기존 텍스트 레이어는 제거됩니다(`--keep-existing-text`로 유지 가능). 각 페이지를 300 dpi로 렌더링해 OCR을 수행합니다.

```bash
hokusai-press ocr "本文二値化/*.pdf" --out "OCR済/" --suffix "（OCR済）" --text
```

텍스트 레이어 폰트는 내장된 Noto Sans JP에 없는 문자만 시스템 폰트(Meiryo, Yu Gothic 등)로 보완합니다.
호환 한자(U+F900 대역 등)는 일반 문자로 정규화하므로 평소 사용하는 문자로 검색할 수 있습니다.

## 서명 기반 파일명 변경(`identify` → `rename`)

OCR된 PDF의 텍스트 레이어에서 판권지의 ISBN을 찾아 NDL Search에서 서지 정보를 조회하고, `『本題ー副題ー』（著者 著、訳者 訳）.pdf` 형식의 이름을 제안합니다.
뒷표지 광고에 다른 책의 ISBN이 나란히 실려 있어도 표지·속표지의 문자와 서명이 가장 잘 일치하는 항목을 선택합니다. NDL로 전송되는 정보는 ISBN뿐입니다.

```bash
hokusai-press identify "OCR済/*_HP（OCR済）.pdf" --csv 改名候補.csv --keep-suffix-after _HP
# 改名候補.csv 의 new_name 을 확인하고 필요 시 수정한 뒤
hokusai-press rename --csv 改名候補.csv --dry-run
hokusai-press rename --csv 改名候補.csv
```

`identify`는 어떤 파일명도 실제로 바꾸지 않습니다. `note`에 「要確認」이 표시된 행은 서명이 표지 문자와 일치하지 않은 항목입니다.

## 검수와 재생성

```bash
hokusai-press queue                                          # 검수 대상 목록
hokusai-press review                                         # 검수 웹 UI
hokusai-press rebuild scan.pdf --doc scan.pdf --out book.pdf  # 수정 후 재생성
hokusai-press learn --out model.json                        # 판단 로그로 학습
hokusai-press run scan.pdf --out book.pdf --learned-model model.json

# 저장된 OCR 영역을 재사용하고 그림자 제거·여백만 다시 계산해 재생성
hokusai-press remargin scan.pdf --out remargin.pdf --db hokusai.db

# PDF 페이지 번호(1부터 시작)로 범위를 지정해 미리보기 처리, 단계별 소요 시간 표시
hokusai-press run scan.pdf --out preview.pdf --pages 21-40 --profile
```

`--no-ocr`로 OCR을 생략하고 기하 처리 + 휴리스틱 분리만으로도 동작합니다.
OCR/레이아웃은 `--layout-engine`과 `--text-engine`으로 각각 선택할 수 있습니다.
기본값은 `ndlocr`(2026-11-22에 `hybrid`에서 변경)입니다. Paddle 계열에서는
`pp-structurev3` / `paddle-vl`을 레이아웃에, `ppocr-v6`을 문자 OCR에 선택할 수 있습니다.
기존 `--ocr-engine`은 통합 지정을 위한 호환 옵션으로 유지됩니다.
Intel NPU에서 실기 검증된 Paddle 경로는 `--text-engine ppocr-v6 --runtime onnxruntime
--device npu`입니다. `pp-structurev3`와 `paddle-vl`은 환경별 백엔드 제약이
크므로 추가 의존성을 용도별로 분리해 두었습니다.

검수 UI는 플래그가 지정된 페이지만 표시하며, 각 페이지의 '분석 오버레이
(기울기 보정 후 + 내용 프레임 + 영역 분류 + 논브르)'와 '출력 미리보기'를 나란히 보여 줍니다.
페이지 유형(bw/gray/color) 재정의뿐만 아니라 사진 영역·내용 프레임·논브르 프레임을 드래그로
추가·편집하고 영역을 삭제할 수 있습니다. 판단은 특징량과 함께 로그에 기록되며, `rebuild`가 수정된
파라미터와 입력 원본으로 PDF를 다시 생성합니다.

### 유형은 두 가지 축 — 'bw 페이지 안의 회색조 이미지'

처리는 두 개의 축으로 나뉘며, 둘을 혼동하지 않는 것이 중요합니다.

- **page kind**(`bw`/`gray`/`color`) = 페이지 **전체**의 기본 레이어 코덱.
  `gray`/`color`는 '전체가 사진·도판', '용지 바탕까지 변색' 등 **전체 톤 유지**가
  필요할 때 사용하는 **폴백**입니다.
- **region kind**(`text`/`figure`/`photo`) = **영역별** 계조 처리(핵심 방식).
  `text`·`figure`(선화)는 이진(선명하게), `photo`(연속 계조)는 해당 사각형 영역만
  회색조/컬러 JPEG로 위에 겹쳐 출력합니다(MRC).

따라서 **bw 페이지 안의 회색조 사진은 page kind를 `bw`로 유지한 채, 해당 범위만
`photo` 영역으로 추가**합니다. 한 페이지 안에서 문자는 이진화로 선명하게, 사진만 회색조로 가볍게
동시에 구현할 수 있습니다. `photo` 영역의 회색조/컬러 여부는 기본값으로 영역의 채도에 따라 자동 판정하지만,
검수 UI의 **tone**(`auto`/`gray`/`color`)으로 고정할 수도 있습니다
(`Region.tone`, MRC 오버레이 인코딩에 반영).

## NDL 분할 PDF 병합(`ndl-join`)

국립국회도서관 디지털 컬렉션의 PDF는 100컷 단위로 분할 다운로드됩니다. `hokusai-press ndl-join`은 지정한 파일·폴더·glob에서 NDL PDF를 PID별로 묶어 브라우저 연번(접미사 없음, ` (1)`, ` (2)`…) 순서대로 내장 이미지를 재압축하지 않고 1권의 비암호화 PDF로 병합합니다(경계 컷 중복, 중간 100컷 미만, PID/서명 불일치를 검사하며 이상이 있으면 중단합니다. `--force`로 계속 진행, `--dry-run`으로 확인만 수행, `--name-by-title`로 서명 기반 파일명 지정). 병합된 PDF를 `hokusai-press run`에 전달해 처리합니다.

```bash
hokusai-press ndl-join ~/Downloads/digidepo_*.pdf --out joined/ --name-by-title
hokusai-press run joined/digidepo_12155404.pdf --out out/ --scan-layout auto
```

## 라이선스

- 본 저장소의 코드: **GPL-3.0-or-later**. 정밀 기울기 보정 및 논브르 기준 여백은
  [ScanTailorAdvancedTATEGAKI](https://github.com/science-education/ScanTailorAdvancedTATEGAKI)
  (GPLv3) 유래 로직을 이식하므로 이를 승계하여 GPLv3로 배포합니다.
- OCR 엔진 [hybrid-ocr](https://github.com/science-education/Yomitoku_NDL-OCR-Lite)의
  YomiToku DBNet 모델은 CC BY-NC-SA 4.0입니다. 이용 및 산출물 조건은 상위 모델의
  라이선스를 확인하세요. OCR/레이아웃은 교체 가능한 구조입니다.
- [NDL-OCR Lite](https://github.com/ndl-lab/ndlocr-lite)는 일본 국립국회도서관이
  CC BY 4.0으로 공개하고 있습니다. 각 OCR 모델을 사용할 때는 모델별 라이선스도
  함께 확인하세요.
- JBIG2 인코더 [pyjbig2](https://github.com/science-education/pyjbig2)는
  Apache-2.0입니다. `jbig2enc 0.32` 유래의 lossless generic-region 방식을 사용하며,
  심볼 사전을 사용하지 않으므로 문자 치환 위험이 있는 손실 JBIG2가 아닙니다.

## 현황

구현 및 검증 완료(632개 테스트, OpenCV 4 & 5 지원(`opencv-python>=4,<6`), CI: Ubuntu/Windows/macOS):
- 비파괴 파라미터 모델 + JSON/SQLite 영구 저장
- deskew(신뢰도 포함, 세로쓰기·가로쓰기 모두 지원)
- 논브르 기준 여백 정규화(홀짝 페이지별·균일 판형·클리핑 없음·논브르 세로 앵커)
- 1패스 렌더러 + 물리 페이지 크기(실제 도서에서 4.70×7.27 inch 균일 출력 확인)
- 다층 MRC(이진 텍스트 레이어 G4/JBIG2 + 사진 레이어 JPEG, 문자는 선명하고 사진은 가볍게)
- 문자/도판/사진 정밀 분류: OCR 행 인식, Yomitoku/PP-DocLayoutV3/NDL-OCR 도판 영역,
  잔차 잉크 사진 휴리스틱
- Yomitoku, NDLOCR-Lite v2.0.0, Hybrid, PP-OCRv6, PaddleOCR-VL-1.6 전환 지원
- Apple Silicon에서 Yomitoku MPS 및 PaddleOCR-VL MLX 서버 지원
- 배치 처리 → 저신뢰 페이지만 검수(분석 오버레이 + 출력 미리보기, 유형/영역 편집)
  → 판단 로그 → rebuild(입력 원본에서 재가공 누적 없이 재생성)
- 사진 영역·내용 프레임·논브르 프레임 드래그 편집, 영역 삭제, OCR 없는 여백 재계산
- 검색 가능한 텍스트 레이어
- **스트리밍 저메모리 실행 & 가속**: 전체 페이지 원본 이미지 동시 유지를 폐지해 피크 메모리를 약 61% 절감(128페이지 기준 약 3.5 GB → 1.36 GB), 처리 시간도 약 2.1배 단축
- **선택 사항 Rust 코어(`rust/hokusai_core`)**: 8-이웃 흑점 제거 및 G4 비트 팩을 `rayon` 병렬로 가속(미빌드 시 자동 폴백)
- **NDLOCR-Lite v2.0.0 대응 & 병렬 최적화**: v2 모델 자동 다운로드·세로중가로 기본 지원·지연 병렬 DEIM 풀·빈 페이지 건너뛰기
- **알고리즘 개편**: `uint8` 2단계 피라미드 기울기 보정, 1D 구간 상수 Viterbi DP 기반 논브르 배열·`/PageLabels` 생성, 256빈 1D 최적 양자화, `learn.py`의 L2 정규화 다항 로지스틱 회귀(기존 중심점 모델과 호환)
- **공유 메모리 IPC(`deim_worker`)**·SQLite WAL 모드 및 배치 저장·WebUI LRU 캐시

다음 단계: 논브르 기준 여백의 제본 방향 대응(spine 정렬) 본격 C++ 이식.
