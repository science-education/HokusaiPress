"""Join split National Diet Library (NDL) Digital Collection PDFs into one book PDF.

NDL Digital Collection allows downloading at most 100 frames (pages) per PDF.
Continuation downloads (frames 101+) are typically saved by browsers with
suffixes like `` (1)``, `` (2)`` appended to the base filename.

This module:
1. Groups input PDFs by NDL PID (extracted from PDF ``/Keywords`` URL
   ``dl.ndl.go.jp/pid/<digits>`` or fallback filename ``digidepo_<digits>``).
2. Determines page order from the browser duplicate suffix (unmarked -> 0,
   `` (1)`` -> 1, ...) and warns if ``/CreationDate`` disagrees.
3. Validates against duplicate input files, boundary/range frame duplicates,
   intermediate files with fewer than 100 pages, sequence gaps, and
   PID/title mismatches (stopping unless ``force=True``). Warns if the final
   file has exactly 100 pages.
4. Copies pages losslessly using ``pikepdf`` without re-compressing embedded
   images, preserves ``/Title``, ``/Author``, and ``/Keywords``, and writes an
   unencrypted PDF.
"""

from __future__ import annotations

import glob
import hashlib
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pikepdf

from .naming import ILLEGAL, Record, format_name

_PID_URL_RE = re.compile(r"dl\.ndl\.go\.jp/pid/(\d+)")
_PID_NAME_RE = re.compile(r"digidepo_(\d+)")
_DUP_SUFFIX_RE = re.compile(r"\s+\((\d+)\)$")
_KW_TITLE_RE = re.compile(r"^(.*?)『(.+?)』")
_PDF_DATE_RE = re.compile(
    r"^D:(\d{4})(\d{2})?(\d{2})?(\d{2})?(\d{2})?(\d{2})?([Zz]|[+-]\d{2}'?\d{2}'?)?"
)


class JoinError(Exception):
    """Raised when validation fails and cannot proceed without --force."""


@dataclass
class NdlPart:
    path: str
    pid: str
    filename_pid: str | None
    keywords_pid: str | None
    seq_num: int
    page_count: int
    title: str
    author: str
    keywords: str
    creation_date_raw: str
    creation_dt: datetime | None
    page_hashes: list[str] = field(default_factory=list)


@dataclass
class JoinPlan:
    pid: str
    title: str
    author: str
    keywords: str
    parts: list[NdlPart]
    total_pages: int
    output_path: str
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def expand_join_sources(paths: list[str]) -> tuple[list[str], list[str]]:
    """Expand directories and globs to PDF paths, preserving explicit duplicates.

    Returns ``(files, duplicate_errors)``. Unlike ``cli._expand_sources``,
    passing the same file twice on the command line is reported as an error
    rather than silently deduplicated.
    """
    expanded: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            expanded.extend(sorted(glob.glob(os.path.join(p, "*.pdf"))))
        elif any(c in p for c in "*?["):
            expanded.extend(sorted(glob.glob(p)))
        else:
            expanded.append(p)

    seen: dict[str, str] = {}
    dup_errors: list[str] = []
    for p in expanded:
        norm = os.path.normcase(os.path.realpath(p))
        if norm in seen:
            dup_errors.append(
                f"duplicate input file: '{p}' (same as '{seen[norm]}')"
            )
        else:
            seen[norm] = p
    return expanded, dup_errors


def parse_pdf_date(raw: str) -> datetime | None:
    """Parse a PDF date string like ``D:20261105143020Z`` into a UTC datetime."""
    if not raw:
        return None
    m = _PDF_DATE_RE.match(raw.strip())
    if not m:
        return None
    year = int(m.group(1))
    month = int(m.group(2) or 1)
    day = int(m.group(3) or 1)
    hour = int(m.group(4) or 0)
    minute = int(m.group(5) or 0)
    second = int(m.group(6) or 0)
    try:
        return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    except ValueError:
        return None


def parse_seq_num(path: str) -> int:
    """Extract browser duplicate index from stem: unmarked -> 0, ' (1)' -> 1."""
    stem = os.path.splitext(os.path.basename(path))[0]
    m = _DUP_SUFFIX_RE.search(stem)
    return int(m.group(1)) if m else 0


def _page_image_hash(page: pikepdf.Page) -> str:
    """Compute a deterministic SHA-256 digest of a page's embedded image bytes."""
    h = hashlib.sha256()
    img_keys = sorted(page.images.keys())
    if img_keys:
        for k in img_keys:
            raw = page.images[k].read_raw_bytes()
            h.update(len(raw).to_bytes(8, "big"))
            h.update(raw)
    else:
        contents = page.get("/Contents")
        if contents is not None:
            if isinstance(contents, pikepdf.Array):
                for item in contents:
                    h.update(item.read_raw_bytes())
            else:
                h.update(contents.read_raw_bytes())
    return h.hexdigest()


def inspect_ndl_pdf(path: str) -> NdlPart:
    """Read metadata, PID, sequence number, and per-page image hashes."""
    if not os.path.isfile(path):
        raise JoinError(f"input file not found: '{path}'")

    with pikepdf.open(path) as pdf:
        info = pdf.docinfo
        title = str(info.get("/Title", "") or "").strip()
        author = str(info.get("/Author", "") or "").strip()
        keywords = str(info.get("/Keywords", "") or "").strip()
        creation_raw = str(info.get("/CreationDate", "") or "").strip()
        page_count = len(pdf.pages)
        page_hashes = [_page_image_hash(page) for page in pdf.pages]

    kw_m = _PID_URL_RE.search(keywords)
    keywords_pid = kw_m.group(1) if kw_m else None

    fn_m = _PID_NAME_RE.search(os.path.basename(path))
    filename_pid = fn_m.group(1) if fn_m else None

    pid = keywords_pid or filename_pid
    if not pid:
        raise JoinError(
            f"cannot determine NDL PID from keywords or filename: '{path}'"
        )

    return NdlPart(
        path=path,
        pid=pid,
        filename_pid=filename_pid,
        keywords_pid=keywords_pid,
        seq_num=parse_seq_num(path),
        page_count=page_count,
        title=title,
        author=author,
        keywords=keywords,
        creation_date_raw=creation_raw,
        creation_dt=parse_pdf_date(creation_raw),
        page_hashes=page_hashes,
    )


def _fallback_title_author_from_keywords(keywords: str) -> tuple[str, str]:
    m = _KW_TITLE_RE.search(keywords)
    if not m:
        return "", ""
    return m.group(2).strip(), m.group(1).strip()


def format_ndl_filename(part: NdlPart) -> str:
    """Build output filename using naming.format_name conventions."""
    title = part.title
    author = part.author
    if not title and part.keywords:
        fb_title, fb_author = _fallback_title_author_from_keywords(part.keywords)
        title = title or fb_title
        author = author or fb_author
    if not title:
        return f"digidepo_{part.pid}.pdf"
    rec = Record(isbn="", title=title, authors=author)
    name = format_name(rec)
    return ILLEGAL.sub("＿", name)


def resolve_output_path(
    out_arg: str | None,
    pid: str,
    representative: NdlPart,
    *,
    name_by_title: bool = False,
    total_groups: int = 1,
) -> str:
    """Determine the output PDF path for a PID group."""
    default_name = (
        format_ndl_filename(representative)
        if name_by_title
        else f"digidepo_{pid}.pdf"
    )
    if not out_arg:
        return default_name

    is_folder = (
        os.path.isdir(out_arg)
        or out_arg.endswith(("/", "\\"))
        or os.path.splitext(out_arg)[1] == ""
    )
    if is_folder:
        return os.path.join(out_arg, default_name)

    if total_groups > 1:
        raise JoinError(
            f"--out '{out_arg}' is a single file path, but {total_groups} "
            f"different PIDs were found in inputs"
        )
    return out_arg


def plan_joins(
    paths: list[str],
    out_arg: str | None = None,
    *,
    name_by_title: bool = False,
) -> list[JoinPlan]:
    """Group inputs by PID, sort parts, validate integrity, and build JoinPlans."""
    files, dup_errors = expand_join_sources(paths)
    if dup_errors:
        raise JoinError("; ".join(dup_errors))
    if not files:
        raise JoinError("no input PDF files found")

    parts = [inspect_ndl_pdf(p) for p in files]

    groups: dict[str, list[NdlPart]] = {}
    for part in parts:
        groups.setdefault(part.pid, []).append(part)

    total_groups = len(groups)
    plans: list[JoinPlan] = []

    for pid in sorted(groups.keys()):
        gparts = sorted(
            groups[pid],
            key=lambda x: (
                x.seq_num,
                x.creation_dt or datetime.max.replace(tzinfo=timezone.utc),
                os.path.basename(x.path),
            ),
        )
        rep = gparts[0]
        warnings: list[str] = []
        errors: list[str] = []

        # 1. PID mismatch within a file (keywords PID vs filename PID)
        for pt in gparts:
            if pt.keywords_pid and pt.filename_pid and pt.keywords_pid != pt.filename_pid:
                errors.append(
                    f"PID mismatch in '{os.path.basename(pt.path)}': "
                    f"keywords pid={pt.keywords_pid} != filename pid={pt.filename_pid}"
                )

        # 2. Title mismatch across parts
        titles = {pt.title for pt in gparts if pt.title}
        if len(titles) > 1:
            errors.append(
                f"title mismatch in pid={pid}: {sorted(titles)}"
            )

        # 3. Sequence number gaps or duplicates
        seqs = [pt.seq_num for pt in gparts]
        if len(set(seqs)) != len(seqs):
            errors.append(
                f"duplicate sequence suffix in pid={pid}: {seqs}"
            )
        expected_seqs = list(range(len(gparts)))
        if seqs != expected_seqs:
            errors.append(
                f"sequence gap or unexpected numbering in pid={pid}: "
                f"got {seqs}, expected {expected_seqs}"
            )

        # 4. CreationDate order vs filename sequence order
        dts = [pt.creation_dt for pt in gparts]
        if all(dt is not None for dt in dts):
            for prev_pt, cur_pt in zip(gparts, gparts[1:]):
                assert prev_pt.creation_dt is not None and cur_pt.creation_dt is not None
                if cur_pt.creation_dt < prev_pt.creation_dt:
                    warnings.append(
                        f"CreationDate order disagrees with filename order: "
                        f"'{os.path.basename(prev_pt.path)}' ({prev_pt.creation_date_raw}) > "
                        f"'{os.path.basename(cur_pt.path)}' ({cur_pt.creation_date_raw})"
                    )

        # 5. Intermediate files with fewer than 100 pages (missing frames suspicion)
        for pt in gparts[:-1]:
            if pt.page_count < 100:
                errors.append(
                    f"intermediate file '{os.path.basename(pt.path)}' has {pt.page_count} "
                    f"pages (< 100), possible missing frames"
                )

        # 6. Last file with exactly 100 pages (continuation warning)
        if gparts[-1].page_count == 100:
            warnings.append(
                f"last file '{os.path.basename(gparts[-1].path)}' has exactly 100 pages; "
                f"there may be a continuation (frame 101+)"
            )

        # 7. Frame image duplicates (boundary or overlapping range)
        for prev_pt, cur_pt in zip(gparts, gparts[1:]):
            if prev_pt.page_hashes and cur_pt.page_hashes:
                if prev_pt.page_hashes[-1] == cur_pt.page_hashes[0]:
                    errors.append(
                        f"boundary frame duplicate between "
                        f"'{os.path.basename(prev_pt.path)}' (last page) and "
                        f"'{os.path.basename(cur_pt.path)}' (first page)"
                    )

        seen_hashes: dict[str, tuple[str, int]] = {}
        dup_pages: list[str] = []
        for pt in gparts:
            bname = os.path.basename(pt.path)
            for idx, h in enumerate(pt.page_hashes, start=1):
                if h in seen_hashes:
                    prev_name, prev_idx = seen_hashes[h]
                    if prev_name != bname:
                        dup_pages.append(
                            f"{prev_name}#p{prev_idx} == {bname}#p{idx}"
                        )
                else:
                    seen_hashes[h] = (bname, idx)
        if dup_pages:
            sample = ", ".join(dup_pages[:3])
            extra = f" (+{len(dup_pages) - 3} more)" if len(dup_pages) > 3 else ""
            errors.append(
                f"duplicate frame images across files in pid={pid}: {sample}{extra}"
            )

        out_path = resolve_output_path(
            out_arg,
            pid,
            rep,
            name_by_title=name_by_title,
            total_groups=total_groups,
        )

        # Ensure output does not overwrite any input file
        out_norm = os.path.normcase(os.path.realpath(out_path))
        for pt in gparts:
            if os.path.normcase(os.path.realpath(pt.path)) == out_norm:
                errors.append(
                    f"output path '{out_path}' would overwrite input '{pt.path}'"
                )

        plans.append(
            JoinPlan(
                pid=pid,
                title=rep.title,
                author=rep.author,
                keywords=rep.keywords,
                parts=gparts,
                total_pages=sum(pt.page_count for pt in gparts),
                output_path=out_path,
                warnings=warnings,
                errors=errors,
            )
        )

    return plans


def execute_join(plan: JoinPlan, *, force: bool = False, dry_run: bool = False) -> None:
    """Write the joined unencrypted PDF for *plan* unless *dry_run* is True."""
    if plan.errors and not force:
        raise JoinError("; ".join(plan.errors))

    if dry_run:
        return

    out_dir = os.path.dirname(os.path.abspath(plan.output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    out_pdf = pikepdf.Pdf.new()
    try:
        opened: list[pikepdf.Pdf] = []
        try:
            for pt in plan.parts:
                src = pikepdf.open(pt.path)
                opened.append(src)
                out_pdf.pages.extend(src.pages)

            if plan.title:
                out_pdf.docinfo["/Title"] = plan.title
            if plan.author:
                out_pdf.docinfo["/Author"] = plan.author
            if plan.keywords:
                out_pdf.docinfo["/Keywords"] = plan.keywords
            out_pdf.docinfo["/Producer"] = "HokusaiPress ndl-join"

            out_pdf.save(plan.output_path)
        finally:
            for src in opened:
                src.close()
    finally:
        out_pdf.close()
