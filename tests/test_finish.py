"""Pages taken out of the built PDF and a cover put in front (finish.py)."""

import hashlib
from io import BytesIO

import pytest

from hokusai_press import finish
from hokusai_press.model import Document, PageParams, SourceRef
from hokusai_press.navigation import output_slots
from hokusai_press.review import PageNumbers


def _doc(n, insert=()):
    doc = Document(source_path="x.pdf")
    doc.pages = [PageParams(source=SourceRef(path="x.pdf", page_index=i)) for i in range(n)]
    doc.blank_insert_before = list(insert)
    return doc


def test_page_spec():
    assert finish.parse_page_spec("1-2, 5", 6) == [0, 1, 4]
    for bad, msg in (("0", "start at 1"), ("3-2", "low-high"), ("7", "past the last"),
                     ("x", "not a page"), ("1-6", "every page"), (",", "no pages")):
        with pytest.raises(ValueError, match=msg):
            finish.parse_page_spec(bad, 6)


def test_drops_count_inserted_blanks_and_stay_on_their_pages():
    # PDF as built: p0, blank, p1, p2 -- an NDL colour chart, then a blank
    doc = _doc(3, insert=[1])
    drop = finish.drop_from_spec("1-2", output_slots(doc, dropped=True))
    assert drop == {"spec": "1-2", "pages": [0], "blanks_before": [1]}
    finish.apply_drop(doc, {"drop": drop})
    assert [s.source.page_index for s in output_slots(doc)] == [1, 2]
    assert len(output_slots(doc, dropped=True)) == 4


def test_review_page_numbers_skip_dropped_pages():
    # cover + verso, then pages 1..5 with 0 dropped and a blank before 3
    numbers = PageNumbers(6, leading=2, insert_before=(3,), dropped=(0, 4))
    assert [numbers.to_pdf(i) for i in (1, 2, 3, 5)] == [3, 4, 6, 7]
    assert [numbers.to_index(n) for n in (3, 4, 6, 7)] == [1, 2, 3, 5]
    for special in (1, 2, 5, 8):
        with pytest.raises(ValueError):
            numbers.to_index(special)
    with pytest.raises(ValueError, match="除いて"):
        numbers.to_pdf(4)


def _jpeg(w, h):
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (w, h), (200, 80, 40)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.parametrize("fit, box", [("height", (297.5, 595.0)), ("width", (420.0, 840.0))])
def test_cover_fit_sets_the_side_matched_to_the_body(tmp_path, fit, box):
    import cv2
    import numpy as np
    import pikepdf

    from hokusai_press.cover import insert_cover_pages

    body = tmp_path / "body.pdf"
    pdf = pikepdf.new()
    for _ in range(3):
        pdf.add_blank_page(page_size=(420, 595))
    pdf.save(body)
    cover = cv2.imdecode(np.frombuffer(_jpeg(500, 1000), np.uint8), cv2.IMREAD_COLOR)
    res = insert_cover_pages(str(body), str(tmp_path / "out.pdf"), cover, fit=fit,
                             upscale_mode="none")
    assert res.cover_box_pt == box
    with pikepdf.open(tmp_path / "out.pdf") as out:
        assert len(out.pages) == 5
        assert [float(v) for v in out.pages[0].mediabox][2:] == list(box)


def _pages(path):
    """Fingerprint of each page's images (same page -> same hash)."""
    import pikepdf

    with pikepdf.open(path) as pdf:
        return [hashlib.md5(b"".join(im.read_raw_bytes() for im in p.images.values())).hexdigest()
                for p in pdf.pages]


def test_run_and_rebuild_keep_the_drops_and_cover(tmp_path, capsys):
    pikepdf = pytest.importorskip("pikepdf")
    from test_cli import _make_npage_pdf

    from hokusai_press.cli import main
    from hokusai_press.store import Store

    src = _make_npage_pdf(tmp_path / "scan.pdf", 5)
    db = str(tmp_path / "j.db")
    img = tmp_path / "front.jpg"
    img.write_bytes(_jpeg(400, 600))
    plain, done, again = (str(tmp_path / f"{n}.pdf") for n in ("plain", "done", "again"))

    assert main(["run", src, "--out", plain, "--db", db, "--no-ocr"]) == 0
    body = _pages(plain)
    assert len(body) == 5

    assert main(["run", src, "--out", done, "--db", db, "--no-ocr", "--drop-pages", "1-2",
                 "--cover-image", str(img), "--cover-fit", "width"]) == 0
    assert "[finish] dropped pages 1-2" in capsys.readouterr().out
    got = _pages(done)
    assert len(got) == 2 + 3 and got[2:] == body[2:]
    with pikepdf.open(done) as pdf:  # no folios here, so no page labels
        assert pdf.docinfo["/HokusaiPressCover"] == "local"
        assert float(pdf.pages[0].mediabox[2]) == pytest.approx(float(pdf.pages[2].mediabox[2]))
    store = Store(db)
    try:
        meta = store.get_doc_meta("scan.pdf")
        assert meta["drop"]["pages"] == [0, 1]
        assert meta["cover"]["fit"] == "width" and meta["cover"]["image"] == "front.jpg"
        assert store.get_doc_asset("scan.pdf", "cover") == img.read_bytes()
    finally:
        store.close()

    img.unlink()  # rebuild needs only the DB
    assert main(["rebuild", src, "--doc", "scan.pdf", "--out", again, "--db", db]) == 0
    assert _pages(again) == got

    assert main(["rebuild", src, "--doc", "scan.pdf", "--out", again, "--db", db,
                 "--drop-pages", "none", "--cover-image", "none"]) == 0
    assert _pages(again) == body

    # a full run decides afresh: options not given are not kept
    assert main(["rebuild", src, "--doc", "scan.pdf", "--out", again, "--db", db,
                 "--drop-pages", "5"]) == 0
    assert main(["run", src, "--out", done, "--db", db, "--no-ocr"]) == 0
    assert _pages(done) == body
    store = Store(db)
    try:
        assert "drop" not in store.get_doc_meta("scan.pdf")
    finally:
        store.close()


def test_parallel_run_merges_the_drops_and_cover(tmp_path):
    pytest.importorskip("pikepdf")
    from test_cli import _make_npage_pdf

    from hokusai_press.cli import main
    from hokusai_press.store import Store

    a = _make_npage_pdf(tmp_path / "a.pdf", 3)
    b = _make_npage_pdf(tmp_path / "b.pdf", 3)
    db = str(tmp_path / "j.db")
    out = tmp_path / "out"
    assert main(["run", a, b, "--out", str(out), "--db", db, "--no-ocr",
                 "--workers", "2", "--drop-pages", "1"]) == 0
    assert len(_pages(out / "a.pdf")) == len(_pages(out / "b.pdf")) == 2
    store = Store(db)
    try:
        assert store.get_doc_meta("b.pdf")["drop"]["pages"] == [0]
    finally:
        store.close()


def test_options_that_need_the_whole_book(tmp_path, capsys):
    from test_cli import _make_npage_pdf

    from hokusai_press.cli import main

    src = _make_npage_pdf(tmp_path / "scan.pdf", 3)
    out = str(tmp_path / "o.pdf")
    assert main(["run", src, "--out", out, "--no-ocr", "--pages", "1",
                 "--drop-pages", "1"]) == 1
    assert main(["run", src, "--out", out, "--no-ocr", "--cover-fit", "width"]) == 1
    assert "--cover-image が必要" in capsys.readouterr().out


def test_a_recorded_cover_comes_back_as_it_was(tmp_path):
    """size_pt keeps the page size and the JPEG goes in unchanged."""
    pikepdf = pytest.importorskip("pikepdf")

    body = tmp_path / "body.pdf"
    pdf = pikepdf.new()
    for _ in range(3):
        pdf.add_blank_page(page_size=(420, 595))
    pdf.save(body)
    jpg = _jpeg(300, 400)
    meta = {"cover": {"image": "c.jpg", "fit": "height", "blank_back": False,
                      "size_pt": [430.5, 590.25], "mark": "9780000000000"}}
    finish.add_cover(str(body), meta, jpg)
    with pikepdf.open(body) as out:
        assert len(out.pages) == 4
        assert [float(v) for v in out.pages[0].mediabox][2:] == [430.5, 590.25]
        (im,) = out.pages[0].images.values()
        assert im.read_raw_bytes() == jpg
        assert str(out.docinfo["/HokusaiPressCover"]) == "9780000000000"


def test_a_scanned_inside_cover_keeps_its_label(tmp_path):
    pikepdf = pytest.importorskip("pikepdf")
    from hokusai_press.navigation import Label, _encode, read_labels

    body = tmp_path / "body.pdf"
    pdf = pikepdf.new()
    for _ in range(3):
        pdf.add_blank_page(page_size=(420, 595))
    pdf.Root.PageLabels = pdf.make_indirect(_encode(pdf, [Label("前", 1), Label("", 1), Label("", 2)]))
    pdf.save(body)
    meta = {"cover": {"image": "c.jpg", "fit": "height", "blank_back": False,
                      "size_pt": [420, 595], "scanned_verso": True}}
    finish.add_cover(str(body), meta, _jpeg(300, 425))
    with pikepdf.open(body) as out:
        assert [lab.text() for lab in read_labels(out)] == ["表紙", "表紙裏", "1", "2"]
