"""Tests for hokusai_press.ndl_join and the `ndl-join` CLI subcommand."""

from __future__ import annotations

import io
from pathlib import Path

import img2pdf
import pikepdf
import pytest
from PIL import Image

from hokusai_press.cli import main as cli_main
from hokusai_press.ndl_join import JoinError, execute_join, plan_joins


def _make_jpeg_bytes(seed: int, size: tuple[int, int] = (32, 32)) -> bytes:
    """Create a deterministic, distinct JPEG image byte stream for a seed."""
    r = (seed * 37) % 256
    g = (seed * 73 + 40) % 256
    b = (seed * 113 + 80) % 256
    img = Image.new("RGB", size, (r, g, b))
    # Draw a unique pixel pattern so even modulo collisions stay distinct
    img.putpixel((seed % size[0], (seed // size[0]) % size[1]), (255 - r, 255 - g, 255 - b))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_ndl_pdf(
    path: Path,
    seeds: list[int],
    *,
    pid: str = "12155404",
    title: str = "教材と教具の理論",
    author: str = "中内敏夫 著",
    keywords: str | None = None,
    creation_date: str = "D:20261105143020Z",
    encrypt: bool = False,
) -> Path:
    jpegs = [_make_jpeg_bytes(s) for s in seeds]
    pdf_bytes = img2pdf.convert(jpegs)
    if keywords is None:
        keywords = (
            f"{author}『{title}』,有斐閣,1978.11. "
            f"国立国会図書館デジタルコレクション https://dl.ndl.go.jp/pid/{pid} (参照 2026-11-05)"
        )
    with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
        if title:
            pdf.docinfo["/Title"] = title
        if author:
            pdf.docinfo["/Author"] = author
        if keywords:
            pdf.docinfo["/Keywords"] = keywords
        if creation_date:
            pdf.docinfo["/CreationDate"] = creation_date
        pdf.docinfo["/Producer"] = "PyPDF2"
        if encrypt:
            pdf.save(
                path,
                encryption=pikepdf.Encryption(owner="ownerpw", user="", R=6),
            )
        else:
            pdf.save(path)
    return path


def _extract_raw_page_images(path: Path) -> list[bytes]:
    out: list[bytes] = []
    with pikepdf.open(path) as pdf:
        for page in pdf.pages:
            keys = sorted(page.images.keys())
            assert len(keys) == 1
            out.append(page.images[keys[0]].read_raw_bytes())
    return out


def test_join_lossless_and_metadata(tmp_path: Path):
    p0 = _make_ndl_pdf(
        tmp_path / "digidepo_12155404_0001.pdf",
        list(range(1, 101)),
        creation_date="D:20261105143020Z",
        encrypt=True,
    )
    p1 = _make_ndl_pdf(
        tmp_path / "digidepo_12155404_0001 (1).pdf",
        list(range(101, 116)),
        creation_date="D:20261105143049Z",
        encrypt=True,
    )
    out_dir = tmp_path / "joined"
    rc = cli_main(["ndl-join", str(p0), str(p1), "--out", str(out_dir)])
    assert rc == 0

    out_pdf = out_dir / "digidepo_12155404.pdf"
    assert out_pdf.is_file()

    with pikepdf.open(out_pdf) as pdf:
        assert not pdf.is_encrypted
        assert len(pdf.pages) == 115
        assert str(pdf.docinfo["/Title"]) == "教材と教具の理論"
        assert str(pdf.docinfo["/Author"]) == "中内敏夫 著"
        assert "pid/12155404" in str(pdf.docinfo["/Keywords"])

    orig_imgs = _extract_raw_page_images(p0) + _extract_raw_page_images(p1)
    joined_imgs = _extract_raw_page_images(out_pdf)
    assert len(joined_imgs) == 115
    assert joined_imgs == orig_imgs


def test_join_name_by_title_and_dry_run(tmp_path: Path):
    p0 = _make_ndl_pdf(
        tmp_path / "digidepo_12132165_0001.pdf",
        list(range(1, 11)),
        pid="12132165",
        title="指導過程と学習形態の理論 : 教育原論Ⅲ",
        author="中内敏夫 著",
    )
    out_dir = tmp_path / "joined"
    rc = cli_main([
        "ndl-join", str(p0), "--out", str(out_dir), "--name-by-title", "--dry-run"
    ])
    assert rc == 0
    assert not out_dir.exists()

    rc = cli_main([
        "ndl-join", str(p0), "--out", str(out_dir), "--name-by-title"
    ])
    assert rc == 0
    expected = out_dir / "『指導過程と学習形態の理論ー教育原論Ⅲー』（中内敏夫 著）.pdf"
    assert expected.is_file()


def test_warns_when_last_file_has_100_pages_and_date_mismatch(tmp_path: Path, capsys):
    p0 = _make_ndl_pdf(
        tmp_path / "digidepo_12155404_0001.pdf",
        list(range(1, 101)),
        creation_date="D:20261105143500Z",
    )
    p1 = _make_ndl_pdf(
        tmp_path / "digidepo_12155404_0001 (1).pdf",
        list(range(101, 201)),
        creation_date="D:20261105143000Z",
    )
    plans = plan_joins([str(p0), str(p1)], out_arg=str(tmp_path / "out"))
    assert len(plans) == 1
    assert not plans[0].errors
    assert any("100 pages" in w for w in plans[0].warnings)
    assert any("CreationDate" in w for w in plans[0].warnings)

    rc = cli_main(["ndl-join", str(p0), str(p1), "--out", str(tmp_path / "out")])
    assert rc == 0
    captured = capsys.readouterr()
    assert "warning:" in captured.out


def test_error_on_same_file_passed_twice(tmp_path: Path):
    p0 = _make_ndl_pdf(tmp_path / "digidepo_12155404_0001.pdf", list(range(1, 11)))
    with pytest.raises(JoinError, match="duplicate input file"):
        plan_joins([str(p0), str(p0)])
    assert cli_main(["ndl-join", str(p0), str(p0)]) == 1


def test_error_on_missing_middle_part_and_short_intermediate(tmp_path: Path):
    # Case A: sequence gap (missing (1), has unmarked and (2))
    p0 = _make_ndl_pdf(tmp_path / "digidepo_12155404_0001.pdf", list(range(1, 101)))
    p2 = _make_ndl_pdf(tmp_path / "digidepo_12155404_0001 (2).pdf", list(range(201, 211)))
    plans = plan_joins([str(p0), str(p2)], out_arg=str(tmp_path / "out"))
    assert any("sequence gap" in e for e in plans[0].errors)
    assert cli_main(["ndl-join", str(p0), str(p2), "--out", str(tmp_path / "out")]) == 1

    # Case B: intermediate file < 100 pages
    p0_short = _make_ndl_pdf(tmp_path / "digidepo_99999999_0001.pdf", list(range(1, 51)), pid="99999999")
    p1 = _make_ndl_pdf(tmp_path / "digidepo_99999999_0001 (1).pdf", list(range(51, 61)), pid="99999999")
    plans_b = plan_joins([str(p0_short), str(p1)], out_arg=str(tmp_path / "out"))
    assert any("< 100" in e for e in plans_b[0].errors)
    assert cli_main(["ndl-join", str(p0_short), str(p1), "--out", str(tmp_path / "out")]) == 1

    # --force allows proceeding
    assert cli_main(["ndl-join", str(p0_short), str(p1), "--out", str(tmp_path / "out"), "--force"]) == 0


def test_error_on_boundary_and_range_duplicate_frames(tmp_path: Path):
    p0 = _make_ndl_pdf(tmp_path / "digidepo_12155404_0001.pdf", list(range(1, 101)))
    # Frame 100 repeated as first page of (1)
    p1 = _make_ndl_pdf(tmp_path / "digidepo_12155404_0001 (1).pdf", [100] + list(range(101, 110)))
    plans = plan_joins([str(p0), str(p1)], out_arg=str(tmp_path / "out"))
    assert any("boundary frame duplicate" in e for e in plans[0].errors)
    with pytest.raises(JoinError):
        execute_join(plans[0], force=False)
    assert cli_main(["ndl-join", str(p0), str(p1), "--out", str(tmp_path / "out")]) == 1


def test_error_on_mixed_pids_single_out_or_mismatch(tmp_path: Path):
    p_a = _make_ndl_pdf(tmp_path / "digidepo_11111111_0001.pdf", list(range(1, 6)), pid="11111111", title="Book A")
    p_b = _make_ndl_pdf(tmp_path / "digidepo_22222222_0001.pdf", list(range(6, 11)), pid="22222222", title="Book B")

    # Single file --out with multiple PIDs stops
    with pytest.raises(JoinError, match="different PIDs"):
        plan_joins([str(p_a), str(p_b)], out_arg=str(tmp_path / "single.pdf"))
    assert cli_main(["ndl-join", str(p_a), str(p_b), "--out", str(tmp_path / "single.pdf")]) == 1

    # Filename PID vs keywords PID mismatch stops
    p_bad = _make_ndl_pdf(tmp_path / "digidepo_11111111_0001.pdf", list(range(1, 6)), pid="99999999", title="Book Bad")
    plans = plan_joins([str(p_bad)], out_arg=str(tmp_path / "out"))
    assert any("PID mismatch" in e for e in plans[0].errors)
    assert cli_main(["ndl-join", str(p_bad), "--out", str(tmp_path / "out")]) == 1


def test_error_on_title_mismatch_within_pid(tmp_path: Path):
    p0 = _make_ndl_pdf(tmp_path / "digidepo_12155404_0001.pdf", list(range(1, 101)), title="Title One")
    p1 = _make_ndl_pdf(tmp_path / "digidepo_12155404_0001 (1).pdf", list(range(101, 111)), title="Title Two")
    plans = plan_joins([str(p0), str(p1)], out_arg=str(tmp_path / "out"))
    assert any("title mismatch" in e for e in plans[0].errors)
    assert cli_main(["ndl-join", str(p0), str(p1), "--out", str(tmp_path / "out")]) == 1
