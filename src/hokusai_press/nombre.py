"""Page-number (nombre) resolution from OCR — robust to misreads.

The geometric heuristic scatters the box and the OCR text in a margin band is
noisy: running headers (柱), chapter/figure numbers, and stray "0"s all look
like page numbers. Picking greedily produces wrong numbers and false
"missing page" warnings.

Key idea: a *real* page number is linear in the physical page index with slope
~1 (number = index + offset) over a contiguous numbering run. So we:

- collect numeric tokens in the consistent margin band, parsing Arabic, kanji
  AND roman numerals (front matter is often i, ii, iii ...);
- vote for (kind, offset = value - index): the true run forms a strong cluster,
  while headers/chapter numbers/misreads scatter and are rejected;
- assign each page only the candidate that matches a *supported* cluster, so one
  misread can never pollute a page or fire a false warning;
- pages with no number (a title page, an unnumbered table of contents, a plate)
  simply stay None — that is normal and not flagged;
- a genuine missing page shows up as an offset shift between two supported runs,
  which is what the gap warning reports.

Runs only when OCR produced text; with --no-ocr the geometric box stands.
"""

from __future__ import annotations

import difflib
import os
import re
from collections import Counter
from dataclasses import dataclass
from statistics import median
from typing import Optional

from .model import Box, Flag, PageParams, Region  # noqa: F401

BAND_FRAC = 0.14          # top/bottom 14% of the page is the nombre band
MAX_NOMBRE_LEN = 6        # a page-number token is short
MIN_SUPPORT = 3           # a numbering run must span >= this many pages to trust
GAP_TOLERANCE = 1         # skipped numbers beyond this (with no blank pages) warn
POS_K = 4.0               # robust spread multiplier for the position model
POS_FLOOR_X = 0.03        # minimum horizontal acceptance window (page fraction)
POS_FLOOR_Y = 0.02        # minimum vertical acceptance window (page fraction)
POS_SEP_THRESH = 0.25     # parity x separation: alternating corners vs pooled
POS_MIN_ANCHORS = 8       # below this, keep the historical vote-only behavior
POS_MAX_SPREAD = 0.15     # too broad means the document has no stable nombre pos
POS_DOM_FRAC = 0.3        # a cluster is "primary" only if it reaches this fraction
                         # of its own numbering system's strongest offset (so a
                         # minority misread offset within a kind is rejected, while
                         # a legitimate secondary system like roman front matter,
                         # which is dominant within its own kind, is kept)
POS_CLUSTER_X = 0.055     # pre-vote page-crossing position cluster windows
POS_CLUSTER_Y = 0.030
POS_CLUSTER_MIN_SUPPORT = 3
POS_CLUSTER_MIN_OFFSET_SUPPORT = 2

_KANJI_DIGIT = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
                "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_KANJI_UNIT = {"十": 10, "百": 100, "千": 1000}
_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def _pdf_page_count(path: str) -> Optional[int]:
    """Return PDF page count without reading MediaBox/CropBox of every page."""
    try:
        import pikepdf

        with pikepdf.open(path) as pdf:
            return len(pdf.pages)
    except Exception:
        return None


def parse_numeral(text: str) -> Optional[int]:
    """Parse Arabic (half/full-width) or kanji numerals to int (else None)."""
    if not text:
        return None
    s = "".join(text.split())
    if not s or len(s) > MAX_NOMBRE_LEN:
        return None
    a = s.translate(_FULLWIDTH_DIGITS)
    if a.isdigit():
        try:
            return int(a)
        except ValueError:
            return None
    return _parse_kanji(s)


def _parse_kanji(s: str) -> Optional[int]:
    if any(c not in _KANJI_DIGIT and c not in _KANJI_UNIT for c in s):
        return None
    if all(c in _KANJI_DIGIT for c in s):           # positional 一二三 -> 123
        return int("".join(str(_KANJI_DIGIT[c]) for c in s))
    total, section, last_digit = 0, 0, 0             # structured 十二 -> 12
    for c in s:
        if c in _KANJI_DIGIT:
            last_digit = _KANJI_DIGIT[c]
            section += last_digit
        else:
            unit = _KANJI_UNIT[c]
            section = section - last_digit + max(last_digit, 1) * unit
            total += section
            section, last_digit = 0, 0
    return total + section


def parse_roman(text: str) -> Optional[int]:
    """Parse a lower/upper-case roman numeral (i, ii, iv, xii ...) to int."""
    if not text:
        return None
    s = "".join(text.split()).lower()
    if not s or len(s) > 8 or any(c not in _ROMAN for c in s):
        return None
    total, prev = 0, 0
    for c in reversed(s):
        val = _ROMAN[c]
        total += -val if val < prev else val
        prev = max(prev, val)
    return total if total > 0 else None


def _band(box: Box, page_h: float) -> Optional[str]:
    cy = (box.y0 + box.y1) / 2.0
    if cy <= page_h * BAND_FRAC:
        return "top"
    if cy >= page_h * (1.0 - BAND_FRAC):
        return "bottom"
    return None


_LEAD_DIGITS = re.compile(r"^\s*([0-9０-９]{1,6})")
_TRAIL_DIGITS = re.compile(r"([0-9０-９]{1,6})\s*$")


def _fused_digit_candidates(r: Region, page_h: float):
    """A page number is often OCR'd fused with the running header into one region
    ('112第3部'). Recover a leading and/or trailing digit run as its own
    candidate, with a sub-box at the matching end so the position model still
    sees a corner-anchored nombre. The downstream position + primary-cluster gate
    rejects the chapter/figure digits this also picks up, so being liberal here
    is safe."""
    text = r.ocr_text or ""
    w = r.box.width
    n = len(text)
    if n == 0 or w <= 0:
        return []
    out = []
    m = _LEAD_DIGITS.match(text)
    if m:
        v = parse_numeral(m.group(1))
        if v and v > 0:
            frac = len(m.group(0)) / n
            sub = Box(r.box.x0, r.box.y0, r.box.x0 + w * frac, r.box.y1)
            out.append((v, sub))
    m = _TRAIL_DIGITS.search(text)
    if m:
        v = parse_numeral(m.group(1))
        if v and v > 0:
            frac = len(m.group(1)) / n
            sub = Box(r.box.x1 - w * frac, r.box.y0, r.box.x1, r.box.y1)
            out.append((v, sub))
    return out


def _candidates(params: PageParams, page_h: float):
    """(band, kind, value, region) for numeric tokens in a margin band.

    kind is 'num' (Arabic/kanji) or 'roman' — separate numbering systems get
    separate offset clusters, so roman front matter and the Arabic body don't
    interfere.
    """
    out = []
    for item in getattr(params, "_nombre_candidates", []) or []:
        try:
            band, kind, value, region = item
        except ValueError:
            continue
        if value is not None and value > 0:
            out.append((band, kind, value, region))
        else:
            out.append((band, "unparsed", None, region))
    for r in params.regions:
        if not r.ocr_text:
            continue
        b = _band(r.box, page_h)
        if not b:
            continue
        v = parse_numeral(r.ocr_text)
        if v is not None and v > 0:
            out.append((b, "num", v, r))
            continue
        rv = parse_roman(r.ocr_text)
        if rv is not None and rv > 0:
            out.append((b, "roman", rv, r))
            continue
        # number fused with the running header ('112第3部'): recover the digits
        fused = _fused_digit_candidates(r, page_h)
        if fused:
            for v, sub in fused:
                out.append((b, "num", v, Region(kind=r.kind, box=sub,
                                                ocr_text=str(v), source=r.source)))
            continue
        
        # Keep as unparsed for fuzzy matching fallback
        out.append((b, "unparsed", None, r))
    return out


def _cluster_x(fx: float) -> float:
    """Parity-tolerant x coordinate: outside corners mirror to one position."""
    return min(fx, 1.0 - fx)


def _cluster_feature(box: Box, page_w: float, page_h: float) -> tuple[float, float]:
    fx, fy = _box_center_frac(box, page_w, page_h)
    return _cluster_x(fx), fy


def _position_clustered_candidates(cands, pages, page_heights, page_widths, max_v):
    """Prefer candidates from the strongest cross-page position+offset cluster.

    The historical resolver first voted by number offset and only then learned a
    position model.  When body fragments intrude into the nombre band, that order
    can let repeated non-footer fragments dominate.  This lightweight pre-pass
    groups candidates by mirrored x/y position, then scores each position by its
    slope-1 offset support.  If no stable position exists, callers keep the old
    candidate set unchanged.
    """
    clusters: list[dict] = []
    for i, cl in enumerate(cands):
        for cand_i, (band, kind, v, r) in enumerate(cl):
            if v is None or v > max_v:
                continue
            x, y = _cluster_feature(r.box, page_widths[i], page_heights[i])
            best = None
            best_d = None
            for c in clusters:
                if c["band"] != band:
                    continue
                dx = abs(x - c["mx"])
                dy = abs(y - c["my"])
                if dx <= POS_CLUSTER_X and dy <= POS_CLUSTER_Y:
                    d = dx / POS_CLUSTER_X + dy / POS_CLUSTER_Y
                    if best is None or d < best_d:
                        best, best_d = c, d
            if best is None:
                best = {"band": band, "items": [], "mx": x, "my": y}
                clusters.append(best)
            best["items"].append((i, cand_i, kind, v, x, y))
            n = len(best["items"])
            best["mx"] += (x - best["mx"]) / n
            best["my"] += (y - best["my"]) / n

    best_cluster = None
    best_score = 0.0
    for c in clusters:
        pages_seen = {i for i, *_ in c["items"]}
        if len(pages_seen) < POS_CLUSTER_MIN_SUPPORT:
            continue
        vote_pages: dict[tuple[str, int], set[int]] = {}
        for i, _, kind, v, _, _ in c["items"]:
            pidx = pages[i].source.page_index
            vote_pages.setdefault((kind, v - pidx), set()).add(i)
        support = max((len(s) for s in vote_pages.values()), default=0)
        if support < POS_CLUSTER_MIN_OFFSET_SUPPORT:
            continue
        xs = [x for *_, x, _ in c["items"]]
        ys = [y for *_, y in c["items"]]
        spread = (max(xs) - min(xs) if xs else 1.0) + (max(ys) - min(ys) if ys else 1.0)
        score = support * 4.0 + len(pages_seen) - spread * 20.0
        if score > best_score:
            best_cluster, best_score = c, score

    if best_cluster is None:
        return None

    selected = [set() for _ in cands]
    best_pages = {i for i, *_ in best_cluster["items"]}
    for i, cand_i, *_ in best_cluster["items"]:
        selected[i].add(cand_i)

    analysis = []
    assignment = []
    for i, cl in enumerate(cands):
        picked = [cand for j, cand in enumerate(cl) if j in selected[i]]
        analysis.append(picked)
        assignment.append(picked if picked else cl)
    return analysis, assignment, len(best_pages)


@dataclass
class _PosStats:
    mx: float
    my: float
    sx: float
    sy: float
    n: int


@dataclass
class _PositionModel:
    x_mode: str
    x_stats: dict[int, _PosStats] | _PosStats
    y_stats: dict[int, _PosStats]


def resolve(
    pages: list[PageParams],
    page_heights: list[float],
    page_widths: list[float],
    total_pages: Optional[int] = None,
) -> list[str]:
    """Assign page_number/nombre_text robustly and return gap warnings.

    Mutates each page's margin.nombre_box / page_number / nombre_text / flags.
    """
    raw_cands = [_candidates(p, h) for p, h in zip(pages, page_heights)]
    if total_pages is None and pages:
        src_path = pages[0].source.path if pages[0].source else ""
        if src_path and src_path.lower().endswith(".pdf") and os.path.exists(src_path):
            total_pages = _pdf_page_count(src_path)
    max_idx_pages = max((p.source.page_index + 1 for p in pages), default=0)
    max_v = max(len(pages), max_idx_pages, total_pages or 0) + 50
    # Position clustering rejects body-text fragments but currently interacts with
    # the position model so the "missing pages" gap warning can be lost. Keep it
    # opt-in until that is made gap-warning-safe (default OFF = proven behavior).
    if os.environ.get("HOKUSAI_NOMBRE_POSITION_CLUSTER") == "1":
        clustered = _position_clustered_candidates(
            raw_cands, pages, page_heights, page_widths, max_v)
    else:
        clustered = None
    if clustered is None:
        cands = raw_cands
        assign_cands = raw_cands
        min_support = MIN_SUPPORT
        min_anchors = POS_MIN_ANCHORS
        strict_short_cluster = False
    else:
        cands, assign_cands, _cluster_pages = clustered
        min_support = MIN_SUPPORT
        strict_short_cluster = False
        min_anchors = POS_MIN_ANCHORS

    # choose the band (top/bottom) that carries numbers on the most pages
    pages_with = {"top": set(), "bottom": set()}
    for i, cl in enumerate(cands):
        for band, _, _, _ in cl:
            pages_with[band].add(i)
    band = ("bottom" if len(pages_with["bottom"]) >= len(pages_with["top"])
            else "top")
    if not pages_with[band]:
        return []

    # vote for (kind, offset) with slope 1; a real run clusters, noise scatters
    votes: Counter = Counter()
    for p, cl in zip(pages, cands):
        pidx = p.source.page_index
        for b, kind, v, _ in cl:
            if b == band and v is not None and v <= max_v:
                votes[(kind, v - pidx)] += 1
    supported = {k for k, c in votes.items() if c >= min_support}
    if not supported and clustered is not None:
        min_support = POS_CLUSTER_MIN_OFFSET_SUPPORT
        supported = {k for k, c in votes.items() if c >= min_support}
    if not supported:
        return []

    dominant = max(supported, key=lambda k: (votes[k], -abs(k[1])))
    if clustered is not None and votes[dominant] < POS_MIN_ANCHORS:
        strict_short_cluster = True
        min_anchors = POS_CLUSTER_MIN_OFFSET_SUPPORT

    anchors = []
    for i, (p, cl) in enumerate(zip(pages, assign_cands)):
        pidx = p.source.page_index
        for b, kind, v, r in cl:
            if b != band or v is None or v > max_v or (kind, v - pidx) != dominant:
                continue
            fx, fy = _box_center_frac(r.box, page_widths[i], page_heights[i])
            anchors.append((pidx, fx, fy))
            break
    model = _build_position_model(anchors, min_anchors)
    if model is None:
        return _assign_supported(
            pages, assign_cands, band, votes, supported, max_v)

    return _assign_with_position_model(
        pages, assign_cands, page_heights, page_widths, band, votes, max_v,
        model, min_support, strict_short_cluster)


def _assign_supported(pages, cands, band, votes, supported, max_v) -> list[str]:
    # assign each page the candidate matching the strongest supported cluster
    assigns = []  # (page_index, kind, value)
    for p, cl in zip(pages, cands):
        pidx = p.source.page_index
        choice, best_sup = None, -1
        for b, kind, v, r in cl:
            if b != band or v is None or v > max_v:
                continue
            key = (kind, v - pidx)
            if key in supported and votes[key] > best_sup:
                choice, best_sup = (kind, v, r), votes[key]
        if choice is None:
            p.page_number, p.nombre_text = None, None
            p.page_number_source = None
            if p.margin:           # drop the unreliable geometric box (often in
                p.margin.nombre_box = None   # the wrong band) for unread pages
                p.margin.nombre_source = None
            continue
        kind, v, r = choice
        p.page_number, p.nombre_text = v, r.ocr_text
        p.page_number_source = "folio" if r.source == "nombre_reader" else "ocr"
        if p.margin:
            p.margin.nombre_box = r.box
            p.margin.nombre_source = "folio" if r.source == "nombre_reader" else "ocr"
        assigns.append((p.source.page_index, kind, v))
    _clear_gap_flags(pages)
    return _gap_warnings(assigns, {p.source.page_index: p for p in pages})


def _box_center_frac(box: Box, page_w: float, page_h: float) -> tuple[float, float]:
    return ((box.x0 + box.x1) / 2.0 / page_w,
            (box.y0 + box.y1) / 2.0 / page_h)


def _robust_stats(points: list[tuple[float, float]]) -> Optional[_PosStats]:
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    mx = median(xs)
    my = median(ys)
    sx = 1.4826 * median([abs(x - mx) for x in xs])
    sy = 1.4826 * median([abs(y - my) for y in ys])
    return _PosStats(mx, my, sx, sy, len(points))


def _inside_stats(fx: float, fy: float, st: _PosStats) -> bool:
    return (abs(fx - st.mx) <= max(POS_K * st.sx, POS_FLOOR_X)
            and abs(fy - st.my) <= max(POS_K * st.sy, POS_FLOOR_Y))


def _stats_after_rejection(points: list[tuple[float, float]]) -> Optional[_PosStats]:
    st = _robust_stats(points)
    if st is None:
        return None
    kept = [p for p in points if _inside_stats(p[0], p[1], st)]
    return _robust_stats(kept)


def _too_broad(stats) -> bool:
    if isinstance(stats, dict):
        return any(_too_broad(v) for v in stats.values())
    return stats.sx > POS_MAX_SPREAD or stats.sy > POS_MAX_SPREAD


def _build_position_model(
    anchors: list[tuple[int, float, float]],
    min_anchors: int = POS_MIN_ANCHORS,
) -> Optional[_PositionModel]:
    if len(anchors) < min_anchors:
        return None

    by_parity = {
        0: [(fx, fy) for idx, fx, fy in anchors if idx % 2 == 0],
        1: [(fx, fy) for idx, fx, fy in anchors if idx % 2 == 1],
    }
    use_merged = any(len(points) < min_anchors
                     for points in by_parity.values())

    if use_merged:
        all_points = [(fx, fy) for _, fx, fy in anchors]
        st = _stats_after_rejection(all_points)
        if st is None or st.n < min_anchors or _too_broad(st):
            return None
        return _PositionModel(
            x_mode="pooled",
            x_stats=st,
            y_stats={0: st, 1: st},
        )

    y_stats = {}
    filtered_by_parity = {}
    for parity, points in by_parity.items():
        st = _stats_after_rejection(points)
        if st is None or st.n < min_anchors:
            return None
        y_stats[parity] = st
        filtered_by_parity[parity] = [
            p for p in points if _inside_stats(p[0], p[1], st)
        ]
    if _too_broad(y_stats):
        return None

    sep = abs(y_stats[0].mx - y_stats[1].mx)
    if sep > POS_SEP_THRESH:
        x_mode = "parity"
        x_stats: dict[int, _PosStats] | _PosStats = y_stats
    else:
        x_mode = "pooled"
        pooled = [p for points in filtered_by_parity.values() for p in points]
        pooled_stats = _stats_after_rejection(pooled)
        if (pooled_stats is None or pooled_stats.n < min_anchors
                or _too_broad(pooled_stats)):
            return None
        x_stats = pooled_stats

    return _PositionModel(x_mode, x_stats, y_stats)


def _position_norm_dist(
    idx: int, box: Box, page_h: float, page_w: float, model: _PositionModel,
) -> Optional[float]:
    """Normalized squared distance inside the position model, or None if outside."""
    fx, fy = _box_center_frac(box, page_w, page_h)
    parity = idx % 2
    if model.x_mode == "parity":
        x_stats = model.x_stats[parity]  # type: ignore[index]
    else:
        x_stats = model.x_stats          # type: ignore[assignment]
    y_stats = model.y_stats[parity]
    tx = max(POS_K * x_stats.sx, POS_FLOOR_X)
    ty = max(POS_K * y_stats.sy, POS_FLOOR_Y)
    dx = fx - x_stats.mx
    dy = fy - y_stats.my
    if abs(dx) > tx or abs(dy) > ty:
        return None
    return (dx / tx) ** 2 + (dy / ty) ** 2


def _inside_position_model(
    idx: int, box: Box, page_h: float, page_w: float, model: _PositionModel,
) -> bool:
    return _position_norm_dist(idx, box, page_h, page_w, model) is not None


def _primary_clusters(votes: Counter, min_support: int = MIN_SUPPORT) -> set:
    """(kind, offset) clusters that are dominant *within their own numbering
    system*. A kind's strongest offset sets the bar; an offset reaching
    POS_DOM_FRAC of it is primary. This keeps a legitimate secondary system
    (roman front matter is the only roman cluster, so it qualifies) while
    rejecting a minority misread offset inside the body's kind (e.g. a few
    single digits mis-OCR'd into a +N cluster)."""
    kind_top: dict = {}
    for (kind, _off), c in votes.items():
        kind_top[kind] = max(kind_top.get(kind, 0), c)
    return {
        (kind, off) for (kind, off), c in votes.items()
        if c >= max(min_support, POS_DOM_FRAC * kind_top[kind])
    }


def _in_position_candidate(p, cl, i, band, max_v, page_heights, page_widths,
                           model, predicate):
    """Closest in-position candidate satisfying predicate(kind, offset),
    as (kind, v, r), or None."""
    pidx = p.source.page_index
    best = None
    best_dist = float("inf")
    for b, kind, v, r in cl:
        if b != band:
            continue
        if v is not None and v > max_v:
            continue
        if not predicate(kind, v if v is not None else -1 - pidx):
            continue
        dist = _position_norm_dist(
            pidx, r.box, page_heights[i], page_widths[i], model)
        if dist is not None and dist < best_dist:
            best = (kind, v, r)
            best_dist = dist
    return best


def _viterbi_offset_path(
    obs_offsets: list[set[int]],
    candidate_offsets: list[int],
    switch_cost: float,
) -> Optional[list[int]]:
    """1D piecewise-constant Viterbi DP over candidate offsets for one kind.

    Returns the optimal offset assigned to every page index (holding across
    pages with no candidate of this kind), or None if no page matches.
    """
    if not candidate_offsets:
        return None
    non_empty = [i for i, offs in enumerate(obs_offsets) if offs]
    if not non_empty:
        return None
    num_states = len(candidate_offsets)
    if num_states == 1:
        return [candidate_offsets[0]] * len(obs_offsets)

    skip_cost = 1.0
    m = len(non_empty)

    first_offs = obs_offsets[non_empty[0]]
    dp = [0.0 if off in first_offs else skip_cost for off in candidate_offsets]
    back: list[list[int]] = []

    for t in range(1, m):
        prev_min = dp[0]
        prev_argmin = 0
        for j in range(1, num_states):
            if dp[j] < prev_min:
                prev_min = dp[j]
                prev_argmin = j
        switch_val = prev_min + switch_cost
        cur_offs = obs_offsets[non_empty[t]]
        new_dp = [0.0] * num_states
        row_back = [0] * num_states
        for j in range(num_states):
            if switch_val < dp[j]:
                base = switch_val
                row_back[j] = prev_argmin
            else:
                base = dp[j]
                row_back[j] = j
            new_dp[j] = base if candidate_offsets[j] in cur_offs else base + skip_cost
        dp = new_dp
        back.append(row_back)

    state = 0
    best_cost = dp[0]
    for j in range(1, num_states):
        if dp[j] < best_cost:
            best_cost = dp[j]
            state = j
    states = [0] * m
    states[m - 1] = state
    for t in range(m - 1, 0, -1):
        state = back[t - 1][state]
        states[t - 1] = state

    # Map sparse Viterbi decisions back to every page index (hold across gaps).
    path = [candidate_offsets[states[0]]] * len(obs_offsets)
    for t, page_i in enumerate(non_empty):
        off = candidate_offsets[states[t]]
        end = non_empty[t + 1] if t + 1 < m else len(obs_offsets)
        for k in range(page_i, end):
            path[k] = off
    return path


def _assign_with_position_model(
    pages, cands, page_heights, page_widths, band, votes, max_v, model,
    min_support=MIN_SUPPORT, strict_dominant=False,
) -> list[str]:
    # Position is the gate (kind-agnostic). For each numbering kind, a 1D
    # piecewise-constant Viterbi DP selects the active offset per page, so a
    # legitimate shorter run after a missing page is kept even in long books
    # while scattered misread clusters pay 2*switch_cost and are rejected.
    # Pass 1 keeps candidates matching their page's active offset (no snapping,
    # so real missing-page gaps are preserved). Pass 2 recovers bracketed OCR
    # misreads using each page's local segment offset. Pass 2.5 rescues similar
    # unparsed tokens against the local segment offset.
    n = len(pages)
    dom_kind, dom_offset = max(votes, key=lambda k: (votes[k], -abs(k[1])))

    # Collect in-position candidates once per page to avoid repeated geometry math.
    in_pos_by_page: list[list[tuple[str, int, object]]] = [[] for _ in range(n)]
    in_pos_counts: Counter = Counter()
    for i, (p, cl) in enumerate(zip(pages, cands)):
        pidx = p.source.page_index
        seen_keys: set[tuple[str, int]] = set()
        for b, kind, v, r in cl:
            if b != band or v is None or v > max_v:
                continue
            if _inside_position_model(pidx, r.box, page_heights[i], page_widths[i], model):
                in_pos_by_page[i].append((kind, v, r))
                key = (kind, v - pidx)
                if key not in seen_keys:
                    seen_keys.add(key)
                    in_pos_counts[key] += 1

    kind_paths: dict[str, list[int]] = {}
    if strict_dominant:
        kind_paths[dom_kind] = [dom_offset] * n
    else:
        switch_cost = max(1.5, float(min_support) - 0.5)
        offsets_by_kind: dict[str, list[int]] = {}
        for (kind, off), count in in_pos_counts.items():
            if count >= min_support:
                offsets_by_kind.setdefault(kind, []).append(off)
        for kind, cand_offs in offsets_by_kind.items():
            cand_offs.sort(key=lambda o: (-in_pos_counts[(kind, o)], abs(o), o))
            cand_set = set(cand_offs)
            obs_offsets: list[set[int]] = [set() for _ in range(n)]
            for i, items in enumerate(in_pos_by_page):
                pidx = pages[i].source.page_index
                for k, v, _ in items:
                    if k == kind:
                        off = v - pidx
                        if off in cand_set:
                            obs_offsets[i].add(off)
            path = _viterbi_offset_path(obs_offsets, cand_offs, switch_cost)
            if path is not None:
                kind_paths[kind] = path

    chosen: list = [None] * n
    dom_idx: list[int] = []
    seg_bounds: dict[tuple[str, int], list[int]] = {}

    for i, p in enumerate(pages):
        pidx = p.source.page_index
        in_model = []
        for kind, v, r in in_pos_by_page[i]:
            off = v - pidx
            kpath = kind_paths.get(kind)
            if kpath is None or kpath[i] != off:
                continue
            in_model.append((votes[(kind, off)], kind, v, r))
        if in_model:
            _, kind, v, r = max(in_model, key=lambda item: item[0])
            off = v - pidx
            chosen[i] = (kind, v, r)
            if kind == dom_kind and off == dom_offset:
                dom_idx.append(i)
            key = (kind, off)
            bounds = seg_bounds.get(key)
            if bounds is None:
                seg_bounds[key] = [i, i]
            else:
                bounds[1] = i

    first_dom = dom_idx[0] if dom_idx else n
    last_dom = dom_idx[-1] if dom_idx else -1

    for i, (p, cl) in enumerate(zip(pages, cands)):
        if chosen[i] is not None:
            continue
        pidx = p.source.page_index
        target_seg: Optional[tuple[str, int]] = None
        if strict_dominant:
            bracketed = first_dom < i < last_dom
            near_short = (
                bool(dom_idx)
                and (i > first_dom or i < last_dom)
                and first_dom - 1 <= i <= last_dom + 1
            )
            if bracketed or near_short:
                target_seg = (dom_kind, dom_offset)
        else:
            for kind, kpath in kind_paths.items():
                key = (kind, kpath[i])
                bounds = seg_bounds.get(key)
                if bounds is not None and bounds[0] < i < bounds[1]:
                    if target_seg is None or (kind == dom_kind and target_seg[0] != dom_kind):
                        target_seg = key
        if target_seg is None:
            continue
        seg_kind, seg_off = target_seg
        cand = _in_position_candidate(
            p, cl, i, band, max_v, page_heights, page_widths, model,
            lambda kind, off, sk=seg_kind: kind == sk)
        if cand is not None:
            chosen[i] = (seg_kind, pidx + seg_off, cand[2])  # misread -> expected

    # Pass 2.5: Similarity Rescue
    # For pages that still have no valid candidate, check unparsed candidates.
    # If an unparsed candidate sits in the correct geometric position, compute
    # similarity to the expected number using the page's local segment offset.
    rescue_kind = dom_kind if dom_kind in kind_paths else next(iter(kind_paths), dom_kind)
    rescue_path = kind_paths.get(rescue_kind)
    for i, (p, cl) in enumerate(zip(pages, cands)):
        if chosen[i] is not None:
            continue
        local_offset = rescue_path[i] if rescue_path is not None else dom_offset
        expected_val = p.source.page_index + local_offset
        if expected_val <= 0:
            continue
        expected_str = str(expected_val)
        best_sim_cand = None
        best_sim = 0.0
        for b, kind, v, r in cl:
            if b != band or v is not None:
                continue
            if not _inside_position_model(p.source.page_index, r.box, page_heights[i], page_widths[i], model):
                continue
            if not r.ocr_text:
                continue
            sim = difflib.SequenceMatcher(None, expected_str, r.ocr_text).ratio()
            if sim >= 0.7 and sim > best_sim:
                best_sim = sim
                best_sim_cand = r
        if best_sim_cand is not None:
            chosen[i] = (rescue_kind, expected_val, best_sim_cand)

    # Pass 3 (anchor-only, no page_number): a page with no in-position primary
    # or bracketed-misread candidate -- e.g. front matter that has its own real
    # per-page numbering, just too few pages to ever form a "primary" cluster
    # (_primary_clusters), and before the dominant run even starts so pass 2's
    # bracketing never reaches it either. Its OCR'd digit VALUE isn't trusted
    # (too few corroborating pages, easy 1-vs-misread-digit confusion), but the
    # box's PHYSICAL POSITION is real: every page prints its nombre in the same
    # slot, so a candidate sitting in the position model's expected spot is
    # almost certainly the real nombre regardless of what digit it reads as.
    # Anchor margins on it without touching page_number/gap tracking.
    # Use cl's candidates first (their value at least parsed as a positive
    # numeral); if none sits in position, fall back to ANY OCR'd text region
    # in the band, value unparsed/zero/garbled and all (e.g. "00" -- a single
    # real digit so badly misread parse_numeral rejected it as non-positive).
    # Position is the only thing being trusted here, so a parse failure is no
    # reason to give up on it.
    geo_box: list = [None] * len(pages)
    geo_src: list = [None] * len(pages)
    for i, (p, cl) in enumerate(zip(pages, cands)):
        if chosen[i] is not None:
            continue
        cand = _in_position_candidate(
            p, cl, i, band, max_v, page_heights, page_widths, model,
            lambda kind, off: True)
        if cand is not None:
            geo_box[i] = cand[2].box
            geo_src[i] = "folio" if cand[2].source == "nombre_reader" else "ocr"
            continue
        for r in p.regions:
            if not r.ocr_text or _band(r.box, page_heights[i]) != band:
                continue
            if _inside_position_model(p.source.page_index, r.box,
                                      page_heights[i], page_widths[i], model):
                geo_box[i] = r.box
                geo_src[i] = "ocr"
                break

    assigns = []
    for i, p in enumerate(pages):
        c = chosen[i]
        if c is None:
            p.page_number, p.nombre_text = None, None
            p.page_number_source = None
            if p.margin:
                # Store the TRUE detected box, never a y-snapped one: margin
                # normalization anchors the crop on this box to land the real
                # nombre INK at one shared output height. Snapping the box to a
                # common band (the old _aligned_box) moves the box but NOT the
                # ink, so the render would still show each page's real nombre
                # offset -- the very recto/verso height mismatch we're aligning.
                p.margin.nombre_box = geo_box[i]
                p.margin.nombre_source = geo_src[i] if geo_box[i] is not None else None
            continue
        kind, v, r = c
        p.page_number, p.nombre_text = v, r.ocr_text
        p.page_number_source = "folio" if r.source == "nombre_reader" else "ocr"
        if p.margin:
            p.margin.nombre_box = r.box
            p.margin.nombre_source = "folio" if r.source == "nombre_reader" else "ocr"
        assigns.append((p.source.page_index, kind, v))

    _clear_gap_flags(pages)
    return _gap_warnings(assigns, {p.source.page_index: p for p in pages})


def infer_folio_runs(pages: list[PageParams]) -> dict[int, int]:
    """Fill only holes bracketed by a supported, uninterrupted offset."""
    ordered = sorted(pages, key=lambda p: p.source.page_index)
    anchors = []
    for p in ordered:
        source = p.margin.nombre_source if p.margin else None
        if p.page_number_source == "inferred":
            p.page_number = p.page_number_source = None
        if source == "manual" and p.page_number is not None:
            p.page_number_source = "manual"
        if (p.blank or not p.page_number or parse_roman(p.nombre_text or "")
                or (p.page_number_source or source) not in ("folio", "manual", "inverted_folio")):
            continue
        idx = p.source.page_index
        offset = p.page_number - idx
        anchors.append((idx, offset, source == "manual" or p.page_number_source == "manual"))

    runs = []
    current = []
    for j, (idx, offset, manual) in enumerate(anchors):
        if not manual and 0 < j < len(anchors) - 1:
            left, right = anchors[j-1], anchors[j+1]
            if left[1] == right[1] != offset and right[0]-left[0] <= 12:
                continue
        if current and (offset != current[-1][1] or idx - current[-1][0] > 12):
            current = []
        if not current:
            runs.append(current)
        current.append((idx, offset))

    by_index = {p.source.page_index: p for p in ordered}
    inferred = {}
    for run in runs:
        if len(run) < 4 or len({idx % 2 for idx, _ in run}) < 2:
            continue
        start, offset = run[0]
        for idx in range(start + 1, run[-1][0]):
            p = by_index.get(idx)
            if p is None:
                continue
            # an unlocated Roman reading inside an Arabic run is a misread mark
            # (a chapter-title page read as "i"): the run overrides it
            stale_roman = (p.page_number is not None and p.page_number_source is None
                           and parse_roman(p.nombre_text or "") is not None
                           and parse_numeral(p.nombre_text or "") is None)
            if (p.blank or (p.page_number is not None and not stale_roman) or idx + offset <= 0
                    or (parse_roman(p.nombre_text or "") and not stale_roman)
                    or p.page_number_source == "manual"
                    or (p.margin and p.margin.nombre_source == "manual")):
                continue
            if stale_roman:
                p.nombre_text = None
            p.page_number = inferred[idx] = idx + offset
            p.page_number_source = "inferred"
    return inferred


def refresh_gap_warnings(pages: list[PageParams]) -> list[str]:
    """Recompute PAGE_NUMBER_GAP flags and warnings from current page_number values."""
    assigns = []
    for p in pages:
        if p.page_number is None:
            continue
        kind = "roman" if (p.nombre_text and parse_roman(p.nombre_text) == p.page_number
                           and parse_numeral(p.nombre_text) is None) else "num"
        assigns.append((p.source.page_index, kind, p.page_number))
    _clear_gap_flags(pages)
    return _gap_warnings(assigns, {p.source.page_index: p for p in pages})


def _clear_gap_flags(pages: list[PageParams]) -> None:
    for p in pages:
        p.flags = [f for f in p.flags if f != Flag.PAGE_NUMBER_GAP]


def _gap_warnings(assigns, idx2page) -> list[str]:
    """Within each numbering system, warn when consecutive assigned pages jump
    by more printed numbers than physical pages between them can explain. Misread
    tokens were never assigned, so they cannot trigger this; only a real
    offset shift (a missing page) does. Decreases (section restarts) are ignored.
    Flags the later page PAGE_NUMBER_GAP so it also reaches the review queue.
    """
    warnings: list[str] = []
    by_kind: dict[str, list] = {}
    for idx, kind, v in assigns:
        by_kind.setdefault(kind, []).append((idx, v))
    for lst in by_kind.values():
        lst.sort()
        for (i1, v1), (i2, v2) in zip(lst, lst[1:]):
            if v2 <= v1:
                continue
            span = i2 - i1
            if v2 - v1 > span + GAP_TOLERANCE:
                missing = (v2 - v1) - span
                warnings.append(
                    f"p{i2 + 1}: page number {v1} -> {v2} "   # PDF page number
                    f"(~{missing} page(s) may be missing)")
                p = idx2page.get(i2)
                if p is not None and Flag.PAGE_NUMBER_GAP not in p.flags:
                    p.flags.append(Flag.PAGE_NUMBER_GAP)
    return warnings
