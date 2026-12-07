from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import pikepdf
import pypdfium2
import pytest

from hokusai_press.model import Box, Flag, Margin, PageParams, Region, RegionKind, SourceRef
from hokusai_press.review import PageNumbers, parse_reports, recommendations, reported_shift
from hokusai_press.review_detection import flag_positions, placement
from hokusai_press.store import PageRow, Store


def test_parse_report_table():
    rows = parse_reports('ファイル名\tPDFページ番号\t内容\n本.pdf\t１３\t３.５文字分下ずれ\n'
                         '本.pdf\t14\t2行分左ずれ\n本.pdf\t15\t図版黒つぶれ')
    assert rows[0] == ('本.pdf', 13, dict(kind='shift', amount=3.5, unit='文字',
                                          direction='下', note='３.５文字分下ずれ'))
    assert rows[1][2]['unit'] == '行'
    assert rows[2][2]['kind'] == 'crush'
    assert parse_reports('"本,題.pdf",2,"二値化失敗,にじみ"')[0][2]['kind'] == 'binarize'
    assert parse_reports('本.pdf,3,図版の白飛び')[0][2]['kind'] == 'washout'
    with pytest.raises(ValueError, match='2行目'):
        parse_reports('ファイル名,PDFページ番号,内容\n本,なし,にじみ')


def test_pdf_numbers_with_cover_and_inserted_blanks():
    numbers = PageNumbers(5, leading=2, insert_before=(1, 4))
    assert [numbers.to_pdf(i) for i in range(5)] == [3, 5, 6, 7, 9]
    assert [numbers.to_index(i) for i in (3, 5, 6, 7, 9)] == list(range(5))
    for special in (1, 2, 4, 8, 10):
        with pytest.raises(ValueError):
            numbers.to_index(special)


def body(index, shift=0):
    return PageParams(
        SourceRef('test.pdf', index), dpi=300,
        margin=Margin(Box(100, 120, 1050, 1780), page_w=1200, page_h=2000,
                      crop=Box(shift, 0, 1200+shift, 2000)),
        regions=[Region(RegionKind.TEXT, Box(x, 140, x+36, 1720), ocr_text='本文文字' * 10)
                 for x in range(180, 1100, 46)])


def test_recommendations_use_measured_alignment_and_text_metrics():
    page = body(12, shift=90)
    row = PageRow('test.pdf', 12, page, 'auto', [])
    report = dict(kind='shift', amount=2, unit='行', direction='左')
    assert reported_shift(page, report) == (92, 0)
    assert reported_shift(page, dict(report, unit='文字', direction='下')) == (0, -72)
    references = [placement(body(i)) for i in [6, 8, 10, 14, 16]]
    candidates = recommendations(row, report, references, 0)
    assert [c.id for c in candidates] == ['align', 'reported']
    assert candidates[0].params.review_shift == pytest.approx((90, 0))
    assert [c.id for c in recommendations(row, {'kind':'binarize'}, [], .02)] == [
        'local', 'gray', 'darker', 'lighter']
    assert [c.id for c in recommendations(row, {'kind':'binarize'}, [], .15)] == [
        'local', 'gray', 'lighter', 'darker']


def test_position_detection_only_changes_flags_and_status():
    from dataclasses import replace

    pages = [body(i, 90 if i in (12, 14) else 0) for i in range(27)]
    before = [replace(p, flags=p.flags.copy()) for p in pages]
    assert set(flag_positions(pages)) == {12, 14}
    assert pages[12].flags == [Flag.OUTPUT_POSITION]
    assert pages[12].needs_review()
    assert [replace(p, flags=s.flags, review_status=s.review_status)
            for p, s in zip(pages, before)] == before


def test_photo_candidate_replaces_solid_figure_classification():
    page = body(12)
    figure = Region(RegionKind.FIGURE, Box(80, 100, 200, 450), ocr_text="caption")
    page.regions.append(figure)
    row = PageRow('test.pdf', 12, page, 'auto', [])
    proposal = Box(95, 100, 205, 460)
    photo, selected, gray = recommendations(row, {'kind': 'crush'}, [], 0,
                                            figure_box=proposal)
    assert [c.id for c in (photo, selected, gray)] == ['photo', 'photo-box', 'gray']
    assert photo.params.regions[-1].kind == RegionKind.PHOTO
    assert photo.params.regions[-1].ocr_text == "caption"
    assert all(r.kind != RegionKind.FIGURE for r in selected.params.regions)
    assert selected.params.regions[-1].box == proposal


def sample(pdf, index):
    doc = pypdfium2.PdfDocument(pdf)
    try:
        page = doc[index]
        text_page = page.get_textpage()
        return (page.get_size(), page.render(scale=2).to_numpy().copy(),
                text_page.get_text_bounded(),
                [text_page.get_charbox(i) for i in range(text_page.count_chars())])
    finally:
        doc.close()


def test_web_import_save_and_selective_rebuild(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from reportlab.pdfgen.canvas import Canvas
    from hokusai_press.webui.app import create_app

    source = tmp_path / 'book.png'
    raster = np.full((200, 120, 3), 255, dtype=np.uint8)
    cv2.rectangle(raster, (17,20), (83,160), (22,22,22), 3)
    cv2.imencode('.png', raster)[1].tofile(source)
    db = tmp_path / 'archive.db'
    store = Store(str(db))
    for i in range(3):
        store.upsert_page('book.png', i, PageParams(
            SourceRef(str(source), i, source_page_index=0), dpi=300,
            regions=[Region(RegionKind.TEXT, Box(17,20,83,36), ocr_text='review text')]))
    ocr = tmp_path / 'ocr'
    ocr.mkdir()
    published = ocr / 'book_HP（OCR済）.pdf'
    canvas = Canvas(str(published), pagesize=(144, 200))
    names = ('Cover', '', 'First', 'Second', 'Third')
    for name in names:
        canvas.drawString(10, 170, name)
        canvas.showPage()
    canvas.save()
    before_hash = published.read_bytes()
    client = TestClient(create_app(str(db), ocr_dir=ocr, out_dir=tmp_path / 'out'))
    endpoint = '/api/archive/book.png/4'
    bad = client.post('/api/archive/import', json={'text':'book.png,4,二値化失敗\nunknown,1,その他'})
    assert bad.status_code == 400
    assert not store.feedback()
    result = client.post('/api/archive/import', json={'text':'book_HP（OCR済）,4,二値化失敗'})
    assert result.json() == {'count': 1}
    assert store.get_page('book.png', 1).params.needs_review()
    assert store.feedback()[0]['decided_by'] == 'user'
    assert '/review/book.png/4' in client.get('/').text
    candidates = client.post(endpoint+'/candidates', json={}).json()
    assert client.get(candidates['items'][0]['preview']).headers['content-type'] == 'image/png'
    saved = client.post(endpoint+'/save', json={'candidate':'gray','revision':candidates['revision']})
    assert saved.json() == {'status':'corrected'}
    assert client.post(endpoint+'/save', json={'candidate':'gray','revision':candidates['revision']}).status_code == 409
    result = client.post(endpoint+'/rebuild', json={})
    assert result.status_code == 200
    output = Path(result.json()['path'])
    assert published.read_bytes() == before_hash
    with pikepdf.Pdf.open(output) as pdf:
        assert len(pdf.pages) == 5
    for index in (0,1,2,4):
        old = sample(published, index)
        new = sample(output, index)
        assert old[0] == new[0] and old[2:] == new[2:]
        assert np.array_equal(old[1], new[1])
    assert 'reviewtext' in sample(output, 3)[2].replace(" ", "")
    store.close()
