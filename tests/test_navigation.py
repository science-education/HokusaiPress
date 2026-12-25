import pikepdf

from hokusai_press.model import Box, Margin, PageParams, SourceRef
from hokusai_press.navigation import (
    Label,
    apply_navigation,
    insert_plates,
    navigation_for,
    page_labels,
    prepend_pages,
    read_labels,
    write_navigation,
)


def texts(labels):
    return [lab.text() for lab in labels]


def test_body_numbers_extend_over_unread_pages_and_front_matter():
    # slots 0-3 front matter, body page 1 at slot 4; folios read from p.3 on
    nums = [None, None, None, None, None, None, 3, 4, None, 6, 7, 8]
    labels = page_labels(nums)
    assert texts(labels) == ["前1", "前2", "前3", "前4", "1", "2", "3", "4", "5", "6", "7", "8"]


def test_single_misread_is_ignored():
    nums = [1, 2, 3, 84, 5, 6, 7]
    assert texts(page_labels(nums)) == ["1", "2", "3", "4", "5", "6", "7"]


def test_unnumbered_plates_between_runs_get_sub_labels():
    # 10, 11, two plates without folios, then 12, 13
    nums = [10, 11, None, None, 12, 13]
    assert texts(page_labels(nums)) == ["10", "11", "11の1", "11の2", "12", "13"]


def test_front_matter_numbers_reused_by_the_body_become_roman():
    # 目次 read as 5, 6, 7 (printed v, vi, vii), a blank, then the body from 1
    nums = [None, None, 3, None, 5, 6, 7, None, 1, 2, 3, 4, 5, 6]
    assert texts(page_labels(nums)) == [
        "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "1", "2", "3", "4", "5", "6"]


def test_back_run_repeating_body_numbers_is_prefixed():
    nums = [1, 2, 3, 4, 5, 6, None, 1, 2, 3]
    labels = page_labels(nums)
    assert texts(labels) == ["1", "2", "3", "4", "5", "6", "7", "後1", "後2", "後3"]
    assert len(set(texts(labels))) == len(labels)


def test_lone_folio_after_a_missing_page_moves_the_numbering_on():
    # 225-227, page 228 not scanned, 229 read once, then two unread pages
    nums = [223, 224, 225, 226, 227, 229, None, None]
    assert texts(page_labels(nums))[4:] == ["227", "229", "230", "231"]


def test_plates_are_kept_out_of_the_numbering():
    pages = _book(1, recto_rel=0.05)
    slots = insert_plates(pages, 2, 2)
    nav = navigation_for(slots)
    assert texts(nav.labels)[:6] == ["1", "2", "図版1", "図版2", "3", "4"]
    assert nav.first_recto is True and nav.direction == "R2L"


def test_sparse_or_inconsistent_folios_give_no_labels():
    assert page_labels([None, 5, None, None]) is None
    assert page_labels([3, 9, 1, 40, 22, 7, 15, 30]) is None


def test_folios_misread_throughout_give_no_labels():
    # only the last digit of each numeral was read: 1-9 over and over
    assert page_labels([(i % 10) or None for i in range(1, 80)]) is None
    # two short agreeing runs that leave most pages "<previous>の<n>"
    numbers = [None] * 60
    numbers[0:4] = [1, 2, 3, 4]
    numbers[50:54] = [7, 8, 9, 10]
    assert page_labels(numbers) is None


def test_book_bound_from_two_numbered_parts_keeps_its_labels():
    labels = page_labels(list(range(1, 41)) + list(range(1, 25)))
    assert texts(labels)[:2] == ["1", "2"] and texts(labels)[40:42] == ["後1", "後2"]


def _page(number, nombre_rel, i):
    content = Box(100, 100, 1100, 1700)
    cx = content.x0 + nombre_rel * content.width
    margin = Margin(content=content, nombre_box=Box(cx - 20, 1750, cx + 20, 1780))
    return PageParams(source=SourceRef(path="x.pdf", page_index=i), margin=margin,
                      page_number=number)


def _book(first_number, recto_rel):
    pages = []
    for i in range(12):
        n = first_number + i
        pages.append(_page(n, recto_rel if n % 2 else 1 - recto_rel, i))
    return pages


def test_left_bound_book_folio_outside_right_on_rectos():
    nav = navigation_for(_book(1, recto_rel=0.95))
    assert nav.direction == "L2R"
    assert nav.first_recto is True


def test_right_bound_book_and_verso_first():
    nav = navigation_for(_book(2, recto_rel=0.05))
    assert nav.direction == "R2L"
    assert nav.first_recto is False


def _spread(first_slot, numbers):
    """Two-page frames: slots first_slot, first_slot + 1 share a frame, etc."""
    pages = []
    for i, n in enumerate(numbers):
        page = _page(n, 0.5, i)
        frame, half = divmod(i - first_slot, 2)
        page.source.source_page_index = frame + 1
        page.source.spread_side = "LR"[half]
        pages.append(page)
    return pages


def test_halves_of_one_frame_decide_the_spread():
    # misread folios of the wrong parity do not outvote the scan
    numbers = list(range(2, 14))
    assert navigation_for(_spread(1, numbers)).first_recto is True
    assert navigation_for(_spread(0, [n + 1 for n in numbers])).first_recto is False
    # nothing read at all
    assert navigation_for(_spread(1, [None] * 12)).first_recto is True
    # a single-page scan still goes by its folios
    assert navigation_for(_book(2, recto_rel=0.05)).first_recto is False


def _pdf(n):
    pdf = pikepdf.new()
    for _ in range(n):
        pdf.add_blank_page(page_size=(100, 150))
    return pdf


def test_catalog_roundtrip_and_cover_prepend():
    pages = _book(1, recto_rel=0.05)
    nav = navigation_for(pages)
    pdf = _pdf(len(pages))
    apply_navigation(pdf, nav)
    assert pdf.Root.PageLayout == pikepdf.Name.TwoPageRight
    assert pdf.Root.ViewerPreferences.Direction == pikepdf.Name.R2L
    assert texts(read_labels(pdf)) == [str(i) for i in range(1, 13)]
    write_navigation(pdf, [Label("", i + 1, roman=i < 3) for i in range(12)], None, None)
    assert texts(read_labels(pdf))[:4] == ["i", "ii", "iii", "4"]
    apply_navigation(pdf, nav)

    # cover + blank verso in front: labels shift, parity (and layout) unchanged
    pdf.pages.insert(0, pdf.pages[0])
    pdf.pages.insert(0, pdf.pages[0])
    prepend_pages(pdf, ("表紙", "表紙裏"))
    assert texts(read_labels(pdf))[:3] == ["表紙", "表紙裏", "1"]
    assert pdf.Root.PageLayout == pikepdf.Name.TwoPageRight

    # a single front page flips which page opens a spread
    pdf.pages.insert(0, pdf.pages[0])
    prepend_pages(pdf, ("表紙",))
    assert pdf.Root.PageLayout == pikepdf.Name.TwoPageLeft
    assert read_labels(pdf)[3] == Label("", 1)


def test_unnumbered_part_title_opens_the_body_after_front_matter():
    front = [None, None, 1, 2, 3, 4, 5, 6]
    labels = page_labels(front + [None, None] + list(range(3, 60)))
    assert [lab.text() for lab in labels[:12]] == [
        "前1", "前2", "i", "ii", "iii", "iv", "v", "vi", "1", "2", "3", "4"]
