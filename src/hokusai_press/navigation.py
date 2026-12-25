"""Reader navigation written into the PDF catalog.

Three things a scanned book needs so a viewer behaves like the paper book:

1. /PageLabels -- the viewer's page box shows the printed page number, so
   "go to 123" lands on the page that says 123. Labels come from the folio
   numbers the pipeline read (PageParams.page_number), never from OCR text.
2. /PageLayout TwoPageLeft|TwoPageRight -- which page opens a spread. A spread
   is always (verso, recto) and a recto carries an odd page number, so the
   parity of the printed numbers decides whether PDF page 1 stands alone. A
   two-page scan shows it directly: the halves of one frame face each other.
3. /ViewerPreferences /Direction R2L|L2R -- the binding. The folio sits at the
   outer corner, so on rectos it is on the right of the text block of a
   left-bound book and on the left of a right-bound one. When the folios are
   centred the text lines decide: tategaki books bind on the right.

Labels are built from runs of read folios that agree on one physical->printed
shift (two pages at least), so a single misread number never shows up as a
label. Pages between runs take the number of the run before them while it
stays below the next run's first number; pages that are left over (plates,
inserted sheets) are labelled "<previous>の1", "<previous>の2", ... Front
matter before the first numbered page is "前1", "前2", ... Plates added to
the PDF outside the scan are "図版1", "図版2", ...
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Optional, Sequence

FRONT_PREFIX = "前"
BACK_PREFIX = "後"
COVER_LABELS = ("表紙", "表紙裏")
PLATE_PREFIX = "図版"
PLATE = object()     # output_slots entry for a page added outside the scan
# Labels are kept only if this share of the folios read lands in the body
# numbering, and at most this share of the pages needs a "<previous>の" label.
# Books bound from several separately numbered parts read 0.56 and up; books
# whose folios are mostly misread stay at 0.4 or below, or exceed the latter.
MIN_BODY_SHARE = 0.5
MAX_SUB_SHARE = 1 / 3


def roman(n: int) -> str:
    out = ""
    for value, sym in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"),
                       (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"),
                       (5, "v"), (4, "iv"), (1, "i")):
        while n >= value:
            out, n = out + sym, n - value
    return out


@dataclass(frozen=True)
class Label:
    prefix: str = ""
    number: Optional[int] = None    # None: the label is the prefix alone
    roman: bool = False             # lower-case roman numerals (front matter)

    def text(self) -> str:
        if self.number is None:
            return self.prefix
        return self.prefix + (roman(self.number) if self.roman else str(self.number))

    @property
    def body(self) -> bool:
        """An ordinary printed page number of the main sequence."""
        return self.number is not None and not self.prefix and not self.roman


@dataclass(frozen=True)
class Navigation:
    labels: Optional[list[Label]]   # None: folios too sparse to trust
    first_recto: Optional[bool]     # is PDF page 1 a recto (opens alone)?
    direction: Optional[str]        # "L2R" | "R2L" | None


@dataclass
class _Run:
    descending: bool
    key: int        # number = key + slot (ascending) / key - slot (descending)
    first: int
    last: int
    count: int

    def value(self, slot: int) -> int:
        return self.key - slot if self.descending else self.key + slot


def _runs(read: list[tuple[int, int]], descending: bool, min_count: int) -> list[_Run]:
    """Find piecewise-constant shift runs via 1D Viterbi DP over candidate keys.

    Each observation either matches the current state key (cost 0) or is skipped
    as noise (cost 1). Switching to a different key costs 1.5, so:
    - a single-page or 2–3 page burst of noise inside a run is absorbed
      (round-trip cost 3.0 >= 2–3 skips), making runs resilient to interleaved
      noise like ``true, noise, true, noise, true``;
    - a genuine new run of >= 2 pages at a boundary (e.g. after unnumbered
      plates) can still switch (1.5 < 2 skips).
    """
    if not read:
        return []
    obs_keys = [num + slot if descending else num - slot for slot, num in read]
    counts: dict[int, int] = {}
    for k in obs_keys:
        counts[k] = counts.get(k, 0) + 1
    keys = [k for k, c in counts.items() if c >= 2]
    if not keys:
        return []

    m = len(read)
    num_states = len(keys)
    if num_states == 1:
        k0 = keys[0]
        matching = [read[t][0] for t, ok in enumerate(obs_keys) if ok == k0]
        if len(matching) < min_count:
            return []
        return [_Run(descending, k0, matching[0], matching[-1], len(matching))]

    key_to_idx = {k: j for j, k in enumerate(keys)}
    skip_cost = 1.0
    switch_cost = 1.5

    # dp[j]: min cost ending in state j; back[t][j]: predecessor state index.
    first_idx = key_to_idx.get(obs_keys[0], -1)
    dp = [0.0 if j == first_idx else skip_cost for j in range(num_states)]
    back: list[list[int]] = []

    for t in range(1, m):
        prev_min = dp[0]
        prev_argmin = 0
        for j in range(1, num_states):
            if dp[j] < prev_min:
                prev_min = dp[j]
                prev_argmin = j
        switch_val = prev_min + switch_cost
        match_j = key_to_idx.get(obs_keys[t], -1)
        new_dp = [0.0] * num_states
        row_back = [0] * num_states
        for j in range(num_states):
            # Strict < preserves the current state on ties (noise burst absorbed).
            if switch_val < dp[j]:
                base = switch_val
                row_back[j] = prev_argmin
            else:
                base = dp[j]
                row_back[j] = j
            new_dp[j] = base if j == match_j else base + skip_cost
        dp = new_dp
        back.append(row_back)

    # Backtrack optimal state sequence.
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

    # Build _Run records from matching observations inside each state segment.
    kept: list[_Run] = []
    cur_state = states[0]
    first_slot: Optional[int] = None
    last_slot = 0
    count = 0
    for t, st in enumerate(states):
        if st != cur_state:
            if count >= min_count:
                kept.append(_Run(descending, keys[cur_state], first_slot, last_slot, count))  # type: ignore[arg-type]
            cur_state = st
            first_slot = None
            count = 0
        if obs_keys[t] == keys[cur_state]:
            slot = read[t][0]
            if first_slot is None:
                first_slot = slot
            last_slot = slot
            count += 1
    if count >= min_count:
        kept.append(_Run(descending, keys[cur_state], first_slot, last_slot, count))  # type: ignore[arg-type]
    return kept


def page_labels(numbers: Sequence[Optional[int]], min_agree: float = 0.6) -> Optional[list[Label]]:
    """One label per output page from the folio read on each page (None where
    nothing was read). Returns None when the folios are too sparse or too
    inconsistent to label the book.

    The longest run is the body. A run before it whose numbers the body uses
    again is front matter, which books number in roman numerals (the folio
    recognizer reads "vii" as 7): it is labelled i, ii, ... A run after the
    body that repeats its numbers is labelled 後1, 後2, ..."""
    n = len(numbers)
    read = [(i, v) for i, v in enumerate(numbers) if v is not None and v > 0]
    asc = _runs(read, descending=False, min_count=2)
    covered = sum(r.count for r in asc)
    if covered < 4 or covered < min_agree * len(read):
        return None
    # Two-pointer sweep over disjoint sorted ascending spans: O(|read| + |asc|).
    rest: list[tuple[int, int]] = []
    si = 0
    n_asc = len(asc)
    for item in read:
        slot = item[0]
        while si < n_asc and asc[si].last < slot:
            si += 1
        if si < n_asc and asc[si].first <= slot <= asc[si].last:
            continue
        rest.append(item)
    runs = sorted(asc + _runs(rest, descending=True, min_count=3), key=lambda r: r.first)
    # descending runs must not interleave with the ascending spans around them
    clean: list[_Run] = []
    for r in runs:
        if clean and r.first <= clean[-1].last:
            continue
        clean.append(r)
    runs = clean

    def span_values(r: _Run) -> set[int]:
        return {r.value(s) for s in range(r.first, r.last + 1)}

    body = max(range(len(runs)), key=lambda k: (not runs[k].descending, runs[k].count))
    space = [""] * len(runs)            # "" body numbers, "r" roman, "後" prefixed
    used = {"": set(span_values(runs[body])), "r": set(), BACK_PREFIX: set()}
    for k in range(body - 1, -1, -1):
        vals = span_values(runs[k])
        space[k] = "r" if (vals & used[""] or runs[k].descending) else ""
        used[space[k]] |= vals
    for k in range(body + 1, len(runs)):
        vals = span_values(runs[k])
        space[k] = BACK_PREFIX if vals & used[""] else ""
        used[space[k]] |= vals

    def make(sp: str, value: int) -> Label:
        if sp == "r":
            return Label("", value, roman=True)
        return Label(sp, value)

    labels: list[Optional[Label]] = [None] * n
    for k, r in enumerate(runs):
        sp = space[k]
        for s in range(r.first, r.last + 1):
            labels[s] = make(sp, r.value(s))
        # the gap after this run, up to the next run (or the end of the book)
        nxt = runs[k + 1] if k + 1 < len(runs) else None
        end = nxt.first if nxt else n
        if nxt and sp == "r" and space[k + 1] == "" and not nxt.descending:
            # Body pages before its first printed folio (a part title and its
            # back) belong to the body when the gap reaches down to page 1.
            before = nxt.value(nxt.first) - 1
            if 0 < before <= nxt.first - r.last - 1:
                end = nxt.first - before
                for s in range(end, nxt.first):
                    labels[s] = make("", nxt.value(s))
                    used[""].add(nxt.value(s))
        ceiling = (nxt.value(nxt.first)
                   if nxt and space[k + 1] == sp and not nxt.descending and not r.descending
                   else None)
        last, extra, skip = labels[r.last], 0, 0
        for s in range(r.last + 1, end):
            v = r.value(s) + skip
            seen = numbers[s]
            if (not r.descending and seen is not None and v < seen
                    and (ceiling is None or seen < ceiling) and seen not in used[sp]):
                # pages missing from the scan: a folio read past the run's
                # extension moves the numbering on (never back)
                skip += seen - v
                v = seen
            if v >= 1 and (ceiling is None or v < ceiling) and v not in used[sp]:
                labels[s] = last = make(sp, v)
                used[sp].add(v)
            else:
                extra += 1
                labels[s] = Label(f"{last.text()}の", extra)

    first, sp = runs[0], space[0]
    front = 0
    for s in range(first.first - 1, -1, -1):
        v = first.value(s)
        if v >= 1 and v not in used[sp] and not first.descending:
            labels[s] = make(sp, v)
            used[sp].add(v)
        else:
            front = s + 1
            break
    for s in range(front):
        labels[s] = Label(FRONT_PREFIX, s + 1)
    out = [lab or Label(FRONT_PREFIX, i + 1) for i, lab in enumerate(labels)]
    # Folios misread throughout (a kanji numeral read as its last digit) still
    # chain into short runs, 1-9, 1-9, ...: most reads then land outside the
    # body numbering, or most pages get a made-up sub-label. No labels at all
    # serve the reader better than those.
    in_body = sum(out[i].body for i, _ in read)
    sub = sum("の" in lab.prefix for lab in out)
    if in_body < MIN_BODY_SHARE * len(read) or sub > MAX_SUB_SHARE * n:
        return None
    return out


def _spread_first_recto(pages) -> Optional[bool]:
    """Which pages face each other, from the scan itself: the two halves of
    one two-page frame do. None when the book has too few such pairs, or they
    fall on both parities (pages or blanks put in between)."""
    votes = [i % 2 for i, (a, b) in enumerate(zip(pages, pages[1:]))
             if a is not None and b is not None
             and a.source.spread_side and b.source.spread_side
             and a.source.spread_side != b.source.spread_side
             and a.source.raw_page_index == b.source.raw_page_index]
    odd = sum(votes)
    if len(votes) < 4 or min(odd, len(votes) - odd) > 0.1 * len(votes):
        return None
    return odd * 2 > len(votes)     # pairs start on odd slots -> slot 0 opens alone


def _first_recto(numbers: Sequence[Optional[int]], labels: Optional[list[Label]]) -> Optional[bool]:
    """A recto carries an odd page number; PDF page 1 is a recto when slot 0
    falls on the odd parity of the numbered pages."""
    votes = [(lab.number - i) % 2 for i, lab in enumerate(labels or [])
             if lab.body and numbers[i] is not None]
    if len(votes) < 4:
        return None
    odd = sum(votes)
    if odd * 2 == len(votes):
        return None
    return odd * 2 > len(votes)     # slot 0 + odd shift -> odd number -> recto


def _direction(pages, numbers: Sequence[Optional[int]], labels: Optional[list[Label]]) -> Optional[str]:
    recto, verso = [], []
    for page, lab, num in zip(pages, labels or [], numbers):
        m = page.margin if page is not None else None
        if (m is None or m.nombre_box is None or not lab.body
                or num is None or m.content.width <= 0):
            continue
        cx = (m.nombre_box.x0 + m.nombre_box.x1) / 2
        rel = (cx - m.content.x0) / m.content.width
        (recto if lab.number % 2 else verso).append(rel)
    if len(recto) >= 3 and len(verso) >= 3:
        diff = statistics.median(recto) - statistics.median(verso)
        if diff > 0.2:
            return "L2R"
        if diff < -0.2:
            return "R2L"
    aspects = [(r.box.height / r.box.width)
               for page in pages if page is not None
               for r in page.regions
               if getattr(r.kind, "value", r.kind) == "text" and r.box.width > 0 and r.box.height > 0]
    if len(aspects) >= 5:
        med = statistics.median(aspects)
        if med > 1.2:
            return "R2L"
        if med < 0.8:
            return "L2R"
    return None


def output_slots(document, dropped: bool = False) -> list:
    """The pages of the built PDF in order: PageParams, or None for an
    inserted blank (same rule as render.build_pdf). dropped=True keeps the
    pages finish.py takes out (the numbering --drop-pages counts in)."""
    from .model import OutputStages

    insert = set(getattr(document, "blank_insert_before", None) or [])
    drop = set() if dropped else set(getattr(document, "drop_pages", None) or [])
    drop_blank = set() if dropped else set(getattr(document, "drop_blanks_before", None) or [])
    slots = []
    for p in document.pages:
        stages = p.output_stages or OutputStages()
        idx = p.source.page_index
        if idx in insert and stages.insert_blanks and idx not in drop_blank:
            slots.append(None)
        if idx not in drop:
            slots.append(p)
    return slots


def navigation_for(slots: Sequence) -> Navigation:
    """Slots are PageParams, None (an inserted blank) or PLATE (a page added
    to the PDF outside the scan, e.g. plates: kept out of the page numbering
    and labelled 図版1, 図版2, ...)."""
    pages = [p if p is not PLATE else None for p in slots]
    numbers = [p.page_number if p is not None else None for p in pages]
    body = page_labels([v for v, p in zip(numbers, slots) if p is not PLATE])
    labels = None
    if body is not None:
        it, plates, labels = iter(body), 0, []
        for p in slots:
            if p is PLATE:
                plates += 1
                labels.append(Label(PLATE_PREFIX, plates))
            else:
                labels.append(next(it))
    recto = _spread_first_recto(pages)
    if recto is None:
        recto = _first_recto(numbers, labels)
    return Navigation(labels, recto, _direction(pages, numbers, labels))


def insert_plates(slots: list, before: int, count: int) -> list:
    """Slots with `count` PLATE pages inserted before slot `before`."""
    return slots[:before] + [PLATE] * count + slots[before:]


# ---------------------------------------------------------------- PDF catalog

def _label_dict(pdf, lab: Label, start: Optional[int]):
    import pikepdf

    d = pikepdf.Dictionary()
    if lab.prefix:
        d.P = pikepdf.String(lab.prefix)
    if start is not None:
        d.S = pikepdf.Name.r if lab.roman else pikepdf.Name.D
        if start != 1:
            d.St = start
    return d


def _encode(pdf, labels: Sequence[Label]):
    import pikepdf

    nums = []
    prev: Optional[Label] = None
    for i, lab in enumerate(labels):
        cont = (prev is not None and lab.prefix == prev.prefix and lab.roman == prev.roman
                and lab.number is not None
                and prev.number is not None and lab.number == prev.number + 1)
        if not cont:
            nums += [i, _label_dict(pdf, lab, lab.number)]
        prev = lab
    return pikepdf.Dictionary(Nums=pikepdf.Array(nums))


def read_labels(pdf, count: Optional[int] = None) -> Optional[list[Label]]:
    """Decode /PageLabels (a flat /Nums array, as written here) for the first
    `count` pages (default: every page)."""
    root = pdf.Root
    if "/PageLabels" not in root or "/Nums" not in root.PageLabels:
        return None
    count = len(pdf.pages) if count is None else count
    nums = list(root.PageLabels.Nums)
    starts = [(int(nums[k]), nums[k + 1]) for k in range(0, len(nums), 2)]
    out: list[Label] = []
    for k, (start, d) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else count
        prefix = str(d.get("/P", ""))
        styled = "/S" in d
        rom = styled and d.S == "/r"
        st = int(d.get("/St", 1))
        out += [Label(prefix, st + (j - start) if styled else None, rom) for j in range(start, end)]
    return out[:count]


def write_navigation(pdf, labels: Optional[Sequence[Label]], first_recto: Optional[bool],
                     direction: Optional[str]) -> None:
    import pikepdf

    root = pdf.Root
    if labels is not None:
        if len(labels) != len(pdf.pages):
            raise ValueError(f"{len(labels)} labels for {len(pdf.pages)} pages")
        root.PageLabels = pdf.make_indirect(_encode(pdf, labels))
    elif "/PageLabels" in root:
        del root.PageLabels
    if first_recto is not None:
        root.PageLayout = pikepdf.Name.TwoPageRight if first_recto else pikepdf.Name.TwoPageLeft
    if direction is not None:
        if "/ViewerPreferences" not in root:
            root.ViewerPreferences = pikepdf.Dictionary()
        root.ViewerPreferences.Direction = pikepdf.Name("/" + direction)


def apply_navigation(pdf, nav: Navigation, leading: Sequence[str] = ()) -> None:
    """Write `nav` for a PDF whose body pages follow len(leading) front pages
    (cover, blank verso) labelled with the given names."""
    labels = None if nav.labels is None else [Label(name) for name in leading] + list(nav.labels)
    first = nav.first_recto
    if first is not None and len(leading) % 2:
        first = not first
    write_navigation(pdf, labels, first, nav.direction)


def prepend_pages(pdf, names: Sequence[str], drop: int = 0) -> None:
    """Keep the navigation of a PDF valid after `drop` leading pages were
    replaced by len(names) new ones (call after the page edit)."""
    import pikepdf

    root = pdf.Root
    shift = len(names) - drop
    old_count = len(pdf.pages) - shift
    if "/PageLabels" in root and "/Nums" in root.PageLabels:
        raw_nums = list(root.PageLabels.Nums)
        new_nums = []
        for i, name in enumerate(names):
            new_nums.extend((i, _label_dict(pdf, Label(name), None)))
        if old_count > drop:
            starts = [(int(raw_nums[k]), raw_nums[k + 1]) for k in range(0, len(raw_nums), 2)]
            # If `drop` splits an existing range, synthesize an entry at len(names).
            carry_entry = None
            for k, (start, d) in enumerate(starts):
                end = starts[k + 1][0] if k + 1 < len(starts) else old_count
                if start < drop < end:
                    carry_entry = (start, d)
                    break
            if carry_entry is not None:
                start, d = carry_entry
                nd = pikepdf.Dictionary()
                if "/P" in d:
                    nd.P = d["/P"]
                if "/S" in d:
                    nd.S = d["/S"]
                    st = int(d.get("/St", 1)) + (drop - start)
                    if st != 1:
                        nd.St = st
                new_nums.extend((len(names), nd))
            for start, d in starts:
                if drop <= start < old_count:
                    new_nums.extend((start + shift, d))
        root.PageLabels = pdf.make_indirect(pikepdf.Dictionary(Nums=pikepdf.Array(new_nums)))
    layout = root.get("/PageLayout")
    if shift % 2 and layout in (pikepdf.Name.TwoPageRight, pikepdf.Name.TwoPageLeft):
        root.PageLayout = (pikepdf.Name.TwoPageLeft if layout == pikepdf.Name.TwoPageRight
                           else pikepdf.Name.TwoPageRight)

