import logging
import os
from dataclasses import dataclass
from importlib import resources
from typing import Any
import cv2
import numpy as np
from PIL import Image
from io import BytesIO
import zlib

from .exceptions import UnsupportedCodecError, MissingFontError
from .. import _rust_core

logger = logging.getLogger(__name__)

JPEG_QUALITY = 85
AUTO_FIGURE_AREA_RATIO = 0.01
AUTO_FIGURE_FILL_RATIO = 0.2
AUTO_TEXT_DILATE_PX = 5
AUTO_COLOR_CHROMA_STD = 16.0


def is_bilevel(img_bgr: np.ndarray) -> bool:
    """True if the image only contains pure black and pure white pixels."""
    if img_bgr.size == 0:
        return True
    if img_bgr.dtype != np.uint8:
        vals = np.unique(img_bgr)
        return len(vals) <= 2 and bool(np.isin(vals, (0, 255)).all())
    flat = img_bgr.reshape(-1, 1) if img_bgr.ndim == 3 else img_bgr
    return cv2.countNonZero(cv2.inRange(flat, 1, 254)) == 0


def binarize(img_bgr: np.ndarray, *, copy: bool = True) -> np.ndarray:
    """Return a {0,255} uint8 single-channel image (Otsu; bilevel passthrough)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    if is_bilevel(gray):
        return gray.copy() if copy else gray
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def _has_photo(img_bgr: np.ndarray, lines: list) -> bool:
    """True when non-text ink contains a dense blob (photo/halftone)."""
    binary = binarize(img_bgr)
    ink = (binary == 0).astype(np.uint8)

    mask = np.zeros_like(ink)
    for ln in lines:
        poly = np.array(ln["polygon"], dtype=np.int32)
        cv2.fillPoly(mask, [poly], 1)
    if AUTO_TEXT_DILATE_PX > 0:
        kernel = np.ones((AUTO_TEXT_DILATE_PX * 2 + 1,) * 2, np.uint8)
        mask = cv2.dilate(mask, kernel)
    ink[mask > 0] = 0

    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    page_h, page_w = ink.shape
    page_area = page_h * page_w
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if x == 0 or y == 0 or x + w == page_w or y + h == page_h:
            continue  # scan surround / black margin
        if area < AUTO_FIGURE_AREA_RATIO * page_area:
            continue
        if area / float(w * h) >= AUTO_FIGURE_FILL_RATIO:
            return True
    return False


def _is_color(img_bgr: np.ndarray) -> bool:
    """True when the page has real color content, not just paper tint."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    _, std = cv2.meanStdDev(lab)
    chroma_std = float(std[1, 0] + std[2, 0])
    return chroma_std > AUTO_COLOR_CHROMA_STD


def decide_page_mode(img_bgr: np.ndarray, lines: list) -> str:
    """auto mode: 'bw' unless non-text ink suggests photos/figures."""
    if is_bilevel(img_bgr):
        return "bw"
    if _has_photo(img_bgr, lines):
        return "color" if _is_color(img_bgr) else "gray"
    return "bw"


@dataclass(frozen=True, slots=True)
class _EncodedImageStream:
    """Compressed image bytes and PDF Image XObject metadata."""

    data: bytes
    filter_name: str
    width: int
    height: int
    colorspace: str
    bits_per_component: int
    decode_parms: dict[str, Any] | None = None
    smask: "_EncodedImageStream | None" = None
    page_size: tuple[int, int] | None = None


def _build_image_xobject(pdf, spec: _EncodedImageStream):
    """Construct a pikepdf Image XObject Stream directly inside ``pdf``."""
    import pikepdf

    kwargs: dict[str, Any] = {
        "Filter": pikepdf.Name(spec.filter_name),
        "Type": pikepdf.Name("/XObject"),
        "Subtype": pikepdf.Name("/Image"),
        "Width": spec.width,
        "Height": spec.height,
        "ColorSpace": pikepdf.Name(spec.colorspace),
        "BitsPerComponent": spec.bits_per_component,
    }
    if spec.decode_parms is not None:
        kwargs["DecodeParms"] = pikepdf.Dictionary(**spec.decode_parms)
    if spec.smask is not None:
        smask_stream = _build_image_xobject(pdf, spec.smask)
        kwargs["SMask"] = pdf.make_indirect(smask_stream)
    return pikepdf.Stream(pdf, spec.data, **kwargs)


def _append_image_page(pdf, spec: _EncodedImageStream):
    """Append a single image page backed by ``spec`` directly to ``pdf``."""
    import pikepdf

    image = _build_image_xobject(pdf, spec)
    content = pikepdf.Stream(
        pdf, f"q {spec.width} 0 0 {spec.height} 0 0 cm /Im0 Do Q".encode()
    )
    page_size = spec.page_size if spec.page_size is not None else (spec.width, spec.height)
    page = pdf.add_blank_page(page_size=page_size)
    page.obj.Resources = pikepdf.Dictionary(
        XObject=pikepdf.Dictionary(Im0=pdf.make_indirect(image))
    )
    page.obj.Contents = pdf.make_indirect(content)
    return page


def _wrap_stream_as_pdf(spec: _EncodedImageStream) -> bytes:
    """Serialize a single ``_EncodedImageStream`` as a standalone PDF byte string."""
    import pikepdf

    with pikepdf.new() as pdf:
        _append_image_page(pdf, spec)
        out_buf = BytesIO()
        pdf.save(out_buf, deterministic_id=True)
        return out_buf.getvalue()


def _encode_g4_stream(binary: np.ndarray) -> _EncodedImageStream:
    """Encode binary image to raw CCITT G4 stream payload and metadata."""
    if not isinstance(binary, np.ndarray):
        raise TypeError("binary must be a numpy.ndarray")
    if binary.ndim != 2 or binary.dtype != np.uint8:
        raise ValueError("binary must be an HxW uint8 array")

    h, w = binary.shape
    if _rust_core.is_available():
        packed_bytes = _rust_core.pack_bilevel_bits(binary)
    else:
        packed_bytes = np.packbits(binary > 0, axis=1).tobytes()
    pil = Image.frombytes("1", (w, h), packed_bytes)
    buf = BytesIO()
    pil.save(
        buf, format="TIFF", compression="group4",
        tiffinfo={278: h},
    )
    tiff_bytes = buf.getvalue()

    # Extract raw CCITT G4 strip data from TIFF
    buf.seek(0)
    with Image.open(buf) as t:
        offset = t.tag_v2[273][0]
        byte_count = t.tag_v2[279][0]
        g4_data = tiff_bytes[offset:offset+byte_count]

    return _EncodedImageStream(
        data=g4_data,
        filter_name="/CCITTFaxDecode",
        width=w,
        height=h,
        colorspace="/DeviceGray",
        bits_per_component=1,
        decode_parms={
            "K": -1,
            "Columns": w,
            "Rows": h,
            "BlackIs1": True,
        },
    )


def _encode_g4(binary: np.ndarray) -> bytes:
    """Encode binary image to CCITT G4 PDF Stream and return PDF bytes."""
    return _wrap_stream_as_pdf(_encode_g4_stream(binary))


def _encode_jbig2_stream(binary: np.ndarray) -> _EncodedImageStream:
    """Encode binary image (0=black, 255=white) to raw JBIG2 stream payload."""
    try:
        from pyjbig2.api import encode_generic
    except ImportError as e:
        raise UnsupportedCodecError(
            "jbig2 compression requested but 'pyjbig2' package is not available."
        ) from e

    if not isinstance(binary, np.ndarray) or binary.ndim != 2:
        raise ValueError("binary must be a non-empty 2D numpy array")
    h, w = binary.shape
    if h == 0 or w == 0:
        raise ValueError("binary dimensions must be non-zero")

    # Input bitmap: 0 = black, 255 = white (HokusaiPress / OpenCV convention).
    # JBIG2 polarity: 1 = black (foreground), 0 = white (background).
    if binary.dtype == bool:
        binary_map = binary.astype(np.uint8)
    else:
        binary_map = (binary == 0).astype(np.uint8)

    data = encode_generic(binary_map)
    return _EncodedImageStream(
        data=data,
        filter_name="/JBIG2Decode",
        width=w,
        height=h,
        colorspace="/DeviceGray",
        bits_per_component=1,
        page_size=(min(max(3, w), 14400), min(max(3, h), 14400)),
    )


def _encode_jpeg_stream(
    img_bgr: np.ndarray,
    color_mode: str,
    jpeg_quality: int = 85,
) -> _EncodedImageStream:
    """Encode grayscale/color image to raw JPEG stream payload and metadata."""
    if not isinstance(img_bgr, np.ndarray):
        raise TypeError("img_bgr must be a numpy.ndarray")
    if img_bgr.ndim not in (2, 3) or img_bgr.dtype != np.uint8:
        raise ValueError("img_bgr must be an HxW (uint8) or HxWxC (uint8) array")

    h, w = img_bgr.shape[:2]
    if color_mode == "gray":
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
        ok, jpg = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        colorspace = "/DeviceGray"
    elif color_mode == "color":
        if img_bgr.ndim != 3:
            raise UnsupportedCodecError("Color mode requested but image is not 3-channel BGR")
        ok, jpg = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        colorspace = "/DeviceRGB"
    else:
        raise UnsupportedCodecError(f"Unsupported color mode for JPEG: {color_mode}")

    if not ok:
        raise RuntimeError("JPEG encoding failed")

    return _EncodedImageStream(
        data=jpg.tobytes(),
        filter_name="/DCTDecode",
        width=w,
        height=h,
        colorspace=colorspace,
        bits_per_component=8,
    )


def _encode_jpeg(img_bgr: np.ndarray, color_mode: str, jpeg_quality: int = 85) -> bytes:
    """Encode grayscale/color image to JPEG PDF Stream and return PDF bytes."""
    return _wrap_stream_as_pdf(_encode_jpeg_stream(img_bgr, color_mode, jpeg_quality))


def encode_page_stream(
    img_bgr: np.ndarray,
    mode: str,
    compress: str,
    jpeg_quality: int = 85,
) -> _EncodedImageStream:
    """Encode one page image as a raw PDF Image XObject stream specification."""
    if mode not in ("bw", "gray", "color"):
        raise UnsupportedCodecError(f"Unsupported PDF mode: {mode}")

    if mode == "bw":
        binary = binarize(img_bgr, copy=False)
        if compress == "jbig2":
            return _encode_jbig2_stream(binary)
        elif compress == "g4":
            return _encode_g4_stream(binary)
        else:
            raise UnsupportedCodecError(f"Unsupported compression codec for bw mode: {compress}")

    # mode in ("gray", "color")
    return _encode_jpeg_stream(img_bgr, mode, jpeg_quality)


def encode_page_pdf(img_bgr: np.ndarray, mode: str, compress: str, jpeg_quality: int = 85) -> bytes:
    """Encode one page image as a single-page PDF (no text layer) using internal backend."""
    return _wrap_stream_as_pdf(encode_page_stream(img_bgr, mode, compress, jpeg_quality))


def _encode_gray_flate_stream(gray: np.ndarray) -> _EncodedImageStream:
    """Encode an 8-bit DeviceGray image to a raw FlateDecode stream payload."""
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError("gray must be an HxW uint8 array")
    h, w = gray.shape
    return _EncodedImageStream(
        data=zlib.compress(np.ascontiguousarray(gray).tobytes()),
        filter_name="/FlateDecode",
        width=w,
        height=h,
        colorspace="/DeviceGray",
        bits_per_component=8,
    )


def _encode_gray_flate_page_pdf(gray: np.ndarray) -> bytes:
    """Single-page PDF containing an 8-bit DeviceGray FlateDecode image."""
    return _wrap_stream_as_pdf(_encode_gray_flate_stream(gray))


def _encode_masked_image_stream(
    img_bgr: np.ndarray,
    alpha_u8: np.ndarray,
    color_mode: str,
    jpeg_quality: int = 85,
) -> _EncodedImageStream:
    """Encode a JPEG image paired with an 8-bit FlateDecode SMask stream payload."""
    if img_bgr.ndim not in (2, 3) or img_bgr.dtype != np.uint8:
        raise ValueError("img_bgr must be uint8 2D or 3D")
    if alpha_u8.ndim != 2 or alpha_u8.dtype != np.uint8:
        raise ValueError("alpha_u8 must be HxW uint8")
    h, w = img_bgr.shape[:2]
    if alpha_u8.shape != (h, w):
        raise ValueError("alpha_u8 shape must match img_bgr")

    if color_mode not in ("gray", "color"):
        raise UnsupportedCodecError(f"Unsupported color mode for masked JPEG: {color_mode}")

    base = _encode_jpeg_stream(img_bgr, color_mode, jpeg_quality)
    smask = _encode_gray_flate_stream(alpha_u8)
    return _EncodedImageStream(
        data=base.data,
        filter_name=base.filter_name,
        width=base.width,
        height=base.height,
        colorspace=base.colorspace,
        bits_per_component=base.bits_per_component,
        smask=smask,
    )


def encode_masked_image_pdf(
    img_bgr: np.ndarray,
    alpha_u8: np.ndarray,
    color_mode: str,
    jpeg_quality: int = 85,
) -> bytes:
    """Single-page PDF containing a JPEG image with an 8-bit FlateDecode SMask."""
    return _wrap_stream_as_pdf(
        _encode_masked_image_stream(img_bgr, alpha_u8, color_mode, jpeg_quality)
    )


def discover_font(font_path: str | None = None) -> str:
    """Discover a valid Japanese TrueType/OpenType font file."""
    if font_path:
        if os.path.exists(font_path):
            return font_path
        raise MissingFontError(f"Specified font path does not exist: {font_path}")

    # 1. The official, unmodified Google Fonts Noto Sans JP distribution is
    # bundled under SIL OFL 1.1.  Keeping the default inside this package makes
    # searchable Japanese PDFs deterministic and independent of OCR extras or
    # host OS fonts.  See resources/OFL.txt.
    bundled = resources.files(__package__).joinpath(
        "resources", "NotoSansJP[wght].ttf"
    )
    if bundled.is_file():
        return os.fspath(bundled)

    # 2. Compatibility fallback for installations built without package data.
    try:
        import hybrid_ocr
        hybrid_ocr_dir = os.path.dirname(hybrid_ocr.__file__)
        resource_font = os.path.join(hybrid_ocr_dir, "resource", "MPLUS1p-Medium.ttf")
        if os.path.exists(resource_font):
            return resource_font
    except ImportError:
        pass

    # 3. Check System Fonts (Windows, Linux, macOS)
    candidates = []

    # Windows Fonts
    windir = os.environ.get("WINDIR") or "C:\\Windows"
    candidates.extend([
        os.path.join(windir, "Fonts", "msgothic.ttc"),
        os.path.join(windir, "Fonts", "msmincho.ttc"),
        os.path.join(windir, "Fonts", "yugothm.ttc"),
        os.path.join(windir, "Fonts", "meiryo.ttc"),
    ])

    # Linux (Ubuntu / Debian / CentOS etc.) Fonts
    linux_paths = [
        "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
        "/usr/share/fonts/opentype/ipafont-mincho/ipam.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/vlgothic/VL-Gothic-Regular.ttf",
        "/usr/share/fonts/truetype/takao-gothic/TakaoGothic.ttf",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    candidates.extend(linux_paths)

    # macOS Fonts (Japanese first, then CJK fallbacks)
    macos_paths = [
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
        "/System/Library/Fonts/ヒラギノ明朝 ProN W3.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    candidates.extend(macos_paths)

    for fp in candidates:
        if os.path.exists(fp):
            return fp

    # 4. Last fallback: check a few common names in the current directory.
    generic_paths = [
        "MPLUS1p-Medium.ttf",
        "msgothic.ttc",
    ]
    for fp in generic_paths:
        if os.path.exists(fp):
            return fp

    raise MissingFontError(
        "Could not discover any suitable Japanese TrueType/OpenType font. "
        "Please ensure system fonts are accessible or specify a valid font_path."
    )


def build_text_overlay(pages: list, font_path: str | None = None) -> bytes:
    """Invisible-text-only PDF: one page per (width, height, lines) tuple.

    Delegates to hokusai_press.textlayer, which picks a font per character
    (bundled Noto Sans JP, then system fonts) so no character silently drops
    out, and folds CJK compatibility ideographs."""
    from ..textlayer import draw_text_pages

    return draw_text_pages(pages, font_path)
