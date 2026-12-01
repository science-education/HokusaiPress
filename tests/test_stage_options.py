from contextlib import closing

import numpy as np
import pikepdf
import pypdfium2
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from hokusai_press import pipeline, render
from hokusai_press.cli import main
from hokusai_press.model import (
    Box, OutputStages, PageParams, Region, RegionKind, RenderSettings, SourceRef,
)
from hokusai_press.store import Store


def _rotated_scan(path):
    """An inset image and an invisible nested OCR layer on a rotated CropBox."""
    c = canvas.Canvas(str(path), pagesize=(200, 240))
    pixels = np.full((80, 90, 3), 231, np.uint8)
    pixels[10:50, 20:27] = 0
    c.drawImage(ImageReader(Image.fromarray(pixels)), 25, 40, 90, 80)
    c.beginForm("ocr")
    text = c.beginText(48, 65)
    text.setTextRenderMode(3)
    text.textLine("Original text layer")
    c.drawText(text)
    c.endForm()
    c.doForm("ocr")
    c.showPage()
    c.save()
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        pdf.pages[0].obj.CropBox = pikepdf.Array([11.125, 17, 180, 213])
        pdf.pages[0].obj.Rotate = 90
        pdf.save()


def _page_signature(path):
    with closing(pypdfium2.PdfDocument(path)) as doc, closing(doc[0]) as page:
        with closing(page.get_textpage()) as text:
            boxes = [text.get_charbox(i) for i in range(text.count_chars())]
            return page.get_size(), text.get_text_bounded(), boxes


def _ink_bounds(path):
    with closing(pypdfium2.PdfDocument(path)) as doc, closing(doc[0]) as page:
        with closing(page.render(scale=2, grayscale=True)) as bmp:
            ys, xs = np.where(bmp.to_numpy().squeeze() < 80)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()])


def test_corrected_cli_and_rebuild_keep_source_geometry_and_text(tmp_path, monkeypatch):
    source = tmp_path / "補正済み.pdf"
    output = tmp_path / "processed.pdf"
    image_only = tmp_path / "image-only.pdf"
    rebuilt = tmp_path / "rebuilt.pdf"
    db = tmp_path / "run.db"
    _rotated_scan(source)

    def unexpected(*args, **kwargs):
        raise AssertionError("corrected input must bypass geometry and OCR")

    from hokusai_press import ocr, nombre
    monkeypatch.setattr(ocr, "get_ocr_engine", unexpected)
    monkeypatch.setattr(pipeline, "compute_margin", unexpected)
    monkeypatch.setattr(pipeline.deskew_mod, "find_skew", unexpected)
    monkeypatch.setattr(nombre, "resolve", unexpected)
    assert main([
        "run", str(source), "--out", str(output), "--db", str(db),
        "--corrected-input", "--no-ocr", "--keep-text-layer",
        "--image-only-out", str(image_only),
    ]) == 0
    assert _page_signature(output) == _page_signature(source)
    assert _page_signature(output)[1] == "Original text layer"
    assert _page_signature(image_only)[1] == ""
    assert np.max(np.abs(_ink_bounds(output) - _ink_bounds(source))) <= 1

    assert main([
        "rebuild", str(source), "--doc", source.name, "--out", str(rebuilt),
        "--db", str(db),
    ]) == 0
    assert _page_signature(rebuilt) == _page_signature(source)
    np.testing.assert_array_equal(_ink_bounds(output), _ink_bounds(rebuilt))


def test_keep_text_layer_requires_corrected_pdf_without_ocr(tmp_path):
    import pytest

    for flags in ([], ["--corrected-input"], ["--no-ocr"]):
        with pytest.raises(SystemExit, match="2"):
            main(["run", "scan.pdf", "--out", str(tmp_path / "out.pdf"),
                  "--keep-text-layer", *flags])
    with pytest.raises(ValueError, match="PDF"):
        pipeline.run("scan.png", str(tmp_path / "out.pdf"), use_ocr=False,
                     stages=pipeline.StageOptions(
                         output=OutputStages(corrected_input=True, keep_text_layer=True)))


def test_independent_image_stages_and_stored_options(tmp_path, monkeypatch):
    source = tmp_path / "scan.png"
    out = tmp_path / "out.pdf"
    db = tmp_path / "run.db"
    image = np.full((100, 80, 3), 210, np.uint8)
    image[30:65, 30:48] = 70
    Image.fromarray(image).save(source)

    def unexpected(*args, **kwargs):
        raise AssertionError("disabled stage ran")

    from hokusai_press import duplex, nombre_reader, tone_restore
    monkeypatch.setattr(pipeline.deskew_mod, "find_skew", unexpected)
    monkeypatch.setattr(pipeline.margin_mod, "remove_region_shadows", unexpected)
    monkeypatch.setattr(pipeline.margin_mod, "remove_edge_shadows", unexpected)
    monkeypatch.setattr(pipeline.margin_mod, "normalize_margins_pass1", unexpected)
    monkeypatch.setattr(duplex, "detect_blank_insertions", unexpected)
    monkeypatch.setattr(nombre_reader, "read_folio_candidates", unexpected)
    monkeypatch.setattr(tone_restore, "detect_tone_restore", unexpected)

    assert main([
        "run", str(source), "--out", str(out), "--db", str(db), "--no-ocr",
        "--no-paper-crop", "--no-deskew", "--no-margin-normalize",
        "--no-shadow-removal", "--no-blank-insert", "--no-folio-reader",
        "--no-binarize", "--no-text-layer",
    ]) == 0

    store = Store(str(db))
    try:
        params = store.list_pages(source.name)[0].params
    finally:
        store.close()
    assert params.deskew.angle_deg == 0
    assert params.margin.crop is None
    assert params.output_stages == OutputStages(
        normalize_margins=False, remove_shadows=False, binarize=False,
        text_layer=False, insert_blanks=False,
    )
    assert np.array_equal(render.render_output_preview(image, params, RenderSettings()), image)
    with pikepdf.open(out) as pdf:
        assert pdf.pages[0].images["/Im0"].get("/BitsPerComponent") == 8


def test_render_tone_and_text_can_be_switched_independently(monkeypatch):
    from hokusai_press import tone_restore
    from hokusai_press.mrc import MrcPageBuilder

    def unexpected(*args, **kwargs):
        raise AssertionError("automatic tone restoration ran")

    monkeypatch.setattr(tone_restore, "detect_tone_restore", unexpected)
    img = np.full((100, 100, 3), 255, np.uint8)
    img[15:50, 10:50] = 150
    params = PageParams(
        SourceRef("scan.png"),
        regions=[
            Region(RegionKind.PHOTO, Box(10, 15, 50, 50)),
            Region(RegionKind.TEXT, Box(10, 55, 55, 62), ocr_text="sample"),
        ],
        output_stages=OutputStages(restore_tone=False, text_layer=False, despeckle=False),
    )
    encoder = MrcPageBuilder()
    encoded = render._render_and_encode_page((params, img, RenderSettings(), encoder))
    assert encoded["overlays"]
    assert not encoded["lines"]

    params.output_stages = OutputStages(tone_overlays=False)
    encoded = render._render_and_encode_page((params, img, RenderSettings(), encoder))
    assert not encoded["overlays"]
    assert encoded["lines"][0]["text"] == "sample"


def test_corrected_run_keeps_existing_output_if_geometry_fails(tmp_path, monkeypatch):
    import pytest

    source = tmp_path / "input.pdf"
    out = tmp_path / "output.pdf"
    _rotated_scan(source)
    out.write_bytes(b"existing output")

    def fail(*args, **kwargs):
        raise ValueError("geometry failed")

    monkeypatch.setattr(render, "_apply_source_page_geometry", fail)
    with pytest.raises(ValueError, match="geometry failed"):
        pipeline.run(str(source), str(out), db_path=str(tmp_path / "run.db"),
                     use_ocr=False, stages=pipeline.StageOptions(
                         output=OutputStages(corrected_input=True)))
    assert out.read_bytes() == b"existing output"
