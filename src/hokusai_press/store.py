"""SQLite-backed job and decision store.

Two tables:
- pages: one row per page, holding the serialized PageParams and review state,
  so the batch run, the review UI, and the renderer all share one source of
  truth that survives restarts.
- decisions: an append-only log of every human/AI override, with the page
  feature vector captured at decision time. This log is the training data
  that later replaces the hand-tuned auto thresholds with a learned model.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Optional

from .model import PageParams, _decode_page

_SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    doc_id        TEXT NOT NULL,
    page_index    INTEGER NOT NULL,
    params_json   TEXT NOT NULL,
    review_status TEXT NOT NULL,
    flags         TEXT NOT NULL,
    updated_at    REAL NOT NULL,
    PRIMARY KEY (doc_id, page_index)
);
CREATE INDEX IF NOT EXISTS idx_pages_status ON pages(review_status);

CREATE TABLE IF NOT EXISTS decisions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      TEXT NOT NULL,
    page_index  INTEGER NOT NULL,
    decided_by  TEXT NOT NULL,
    field       TEXT NOT NULL,
    old_value   TEXT,
    new_value   TEXT,
    features    TEXT NOT NULL,
    created_at  REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_decisions_doc_page ON decisions(doc_id, page_index);
CREATE INDEX IF NOT EXISTS idx_decisions_field_doc ON decisions(field, doc_id, page_index);

-- Parameter-profile tables (docs/PARAM_PROFILE_PLAN.md). Copyright-safe:
-- geometry/structure/statistics only, never OCR text content.
CREATE TABLE IF NOT EXISTS book (
    book_id     TEXT PRIMARY KEY,
    isbn        TEXT,
    title       TEXT,
    author      TEXT,
    publisher   TEXT,
    year        INTEGER,
    ndc         TEXT,
    fmt         TEXT,
    writing_dir TEXT,
    binding     TEXT,
    source      TEXT,
    confidence  REAL,
    resolved_at REAL
);

CREATE TABLE IF NOT EXISTS scan_profile (
    book_id      TEXT PRIMARY KEY,
    scanner_sig  TEXT,
    front_end    INTEGER,
    body_end     INTEGER,
    page_count   INTEGER,
    ocr_pages    INTEGER,
    profile_json TEXT,
    created_at   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS page_feature (
    book_id      TEXT NOT NULL,
    page_index   INTEGER NOT NULL,
    is_ocr       INTEGER,
    region_count INTEGER,
    deskew_angle REAL,
    deskew_conf  REAL,
    content_w    REAL,
    content_h    REAL,
    nombre_value INTEGER,
    nombre_cx    REAL,
    nombre_cy    REAL,
    blank        INTEGER,
    PRIMARY KEY (book_id, page_index)
);

CREATE TABLE IF NOT EXISTS region_feature (
    book_id    TEXT NOT NULL,
    page_index INTEGER NOT NULL,
    cls        TEXT,
    x0 REAL, y0 REAL, x1 REAL, y1 REAL,
    conf REAL,
    source TEXT
);
CREATE INDEX IF NOT EXISTS idx_region_book ON region_feature(book_id);

-- A bucket key uses '' for an absent scope dimension so the primary key is
-- well-defined (SQLite treats NULLs as distinct in a PK).
CREATE TABLE IF NOT EXISTS bucket_profile (
    scanner    TEXT NOT NULL DEFAULT '',
    fmt        TEXT NOT NULL DEFAULT '',
    genre      TEXT NOT NULL DEFAULT '',
    writing    TEXT NOT NULL DEFAULT '',
    binding    TEXT NOT NULL DEFAULT '',
    param_name TEXT NOT NULL,
    median     REAL,
    mad        REAL,
    n          INTEGER,
    updated_at REAL NOT NULL,
    PRIMARY KEY (scanner, fmt, genre, writing, binding, param_name)
);

CREATE TABLE IF NOT EXISTS doc_meta (
    doc_id     TEXT PRIMARY KEY,
    meta_json  TEXT NOT NULL,
    updated_at REAL NOT NULL
);

-- Files a book's output is made with besides its source, e.g. the cover
-- image finish.py puts in front (kept here so rebuild needs nothing else).
CREATE TABLE IF NOT EXISTS doc_asset (
    doc_id     TEXT NOT NULL,
    name       TEXT NOT NULL,
    data       BLOB NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (doc_id, name)
);
"""


_UPSERT_PAGE_SQL = (
    "INSERT INTO pages(doc_id, page_index, params_json, review_status, "
    "flags, updated_at) VALUES(?,?,?,?,?,?) "
    "ON CONFLICT(doc_id, page_index) DO UPDATE SET "
    "params_json=excluded.params_json, review_status=excluded.review_status, "
    "flags=excluded.flags, updated_at=excluded.updated_at"
)

_UPSERT_BOOK_SQL = (
    "INSERT INTO book(book_id,isbn,title,author,publisher,year,ndc,"
    "fmt,writing_dir,binding,source,confidence,resolved_at) "
    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
    "ON CONFLICT(book_id) DO UPDATE SET isbn=excluded.isbn,"
    "title=excluded.title,author=excluded.author,"
    "publisher=excluded.publisher,year=excluded.year,ndc=excluded.ndc,"
    "fmt=excluded.fmt,writing_dir=excluded.writing_dir,"
    "binding=excluded.binding,source=excluded.source,"
    "confidence=excluded.confidence,resolved_at=excluded.resolved_at"
)

_UPSERT_SCAN_PROFILE_SQL = (
    "INSERT INTO scan_profile(book_id,scanner_sig,front_end,body_end,"
    "page_count,ocr_pages,profile_json,created_at) "
    "VALUES(?,?,?,?,?,?,?,?) "
    "ON CONFLICT(book_id) DO UPDATE SET scanner_sig=excluded.scanner_sig,"
    "front_end=excluded.front_end,body_end=excluded.body_end,"
    "page_count=excluded.page_count,ocr_pages=excluded.ocr_pages,"
    "profile_json=excluded.profile_json,created_at=excluded.created_at"
)

_UPSERT_BUCKET_SQL = (
    "INSERT INTO bucket_profile(scanner,fmt,genre,writing,binding,"
    "param_name,median,mad,n,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?) "
    "ON CONFLICT(scanner,fmt,genre,writing,binding,param_name) DO "
    "UPDATE SET median=excluded.median,mad=excluded.mad,n=excluded.n,"
    "updated_at=excluded.updated_at"
)


@dataclass
class PageRow:
    doc_id: str
    page_index: int
    params: PageParams
    review_status: str
    flags: list[str]


class Store:
    def __init__(self, db_path: str = "hokusai.db"):
        # check_same_thread=False lets the review web UI serve sync endpoints
        # from a threadpool. A single page load fires several requests at once
        # (analysis.png + output.png + api calls), so concurrent access to the
        # one connection is real: a lock serializes every statement+fetch so
        # interleaved cursors can't return half-populated rows.
        # sqlite creates the db file on connect but not missing parent dirs, so
        # make them first (skip in-memory / bare-filename paths).
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            if db_path != ":memory:":
                self.conn.execute("PRAGMA journal_mode=WAL")
                self.conn.execute("PRAGMA synchronous=NORMAL")
                self.conn.execute("PRAGMA busy_timeout=5000")
            self.conn.executescript(_SCHEMA)
            self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def upsert_page(self, doc_id: str, page_index: int, params: PageParams) -> None:
        params_json = _page_to_json(params)
        flags_json = json.dumps([f.value for f in params.flags])
        with self._lock:
            self.conn.execute(
                _UPSERT_PAGE_SQL,
                (
                    doc_id,
                    page_index,
                    params_json,
                    params.review_status.value,
                    flags_json,
                    time.time(),
                ),
            )
            self.conn.commit()

    def upsert_pages(self, doc_id: str, pages: list[PageParams]) -> None:
        """Upsert multiple pages for *doc_id* in a single transaction."""
        if not pages:
            return
        now = time.time()
        rows = [
            (
                doc_id,
                p.source.page_index,
                _page_to_json(p),
                p.review_status.value,
                json.dumps([f.value for f in p.flags]),
                now,
            )
            for p in pages
        ]
        with self._lock, self.conn:
            self.conn.executemany(_UPSERT_PAGE_SQL, rows)

    def replace_doc_pages(self, doc_id: str, pages: list[PageParams]) -> None:
        """Upsert all pages for *doc_id* and prune any stale rows with
        page_index >= len(pages) in a single transaction."""
        now = time.time()
        n = len(pages)
        rows = [
            (
                doc_id,
                p.source.page_index,
                _page_to_json(p),
                p.review_status.value,
                json.dumps([f.value for f in p.flags]),
                now,
            )
            for p in pages
        ]
        with self._lock, self.conn:
            self.conn.executemany(_UPSERT_PAGE_SQL, rows)
            self.conn.execute(
                "DELETE FROM pages WHERE doc_id=? AND page_index>=?",
                (doc_id, n),
            )
            self.conn.execute(
                "DELETE FROM page_feature WHERE book_id=? AND page_index>=?",
                (doc_id, n),
            )
            self.conn.execute(
                "DELETE FROM region_feature WHERE book_id=? AND page_index>=?",
                (doc_id, n),
            )

    def get_page(self, doc_id: str, page_index: int) -> Optional[PageRow]:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM pages WHERE doc_id=? AND page_index=?",
                (doc_id, page_index),
            ).fetchone()
        return _row_to_page(row) if row else None

    def get_pages(self, doc_id: str, page_indices: list[int]) -> dict[int, PageRow]:
        """Fetch multiple pages for *doc_id* via batched IN queries."""
        if not page_indices:
            return {}
        unique = list(dict.fromkeys(page_indices))
        fetched: list[sqlite3.Row] = []
        chunk_size = 500
        with self._lock:
            for i in range(0, len(unique), chunk_size):
                chunk = unique[i:i + chunk_size]
                placeholders = ",".join("?" * len(chunk))
                fetched.extend(
                    self.conn.execute(
                        f"SELECT * FROM pages WHERE doc_id=? AND page_index IN ({placeholders})",
                        (doc_id, *chunk),
                    ).fetchall()
                )
        result: dict[int, PageRow] = {}
        for row in fetched:
            page_row = _row_to_page(row)
            result[page_row.page_index] = page_row
        return result

    def doc_source_paths(self, doc_id: str) -> set[str]:
        """Return distinct source file paths referenced by pages of *doc_id*."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT DISTINCT json_extract(params_json, '$.source.path') "
                "FROM pages WHERE doc_id=?",
                (doc_id,),
            ).fetchall()
        return {r[0] for r in rows if r[0] is not None}

    def next_review_page(self, doc_id: str, page_index: int) -> tuple[str, int] | None:
        """Return the next (doc_id, page_index) with review_status='needs_review'
        after (doc_id, page_index) in the same doc, wrapping to the first item
        in the global review queue (or None if the queue is empty)."""
        with self._lock:
            row = self.conn.execute(
                "SELECT doc_id, page_index FROM pages "
                "WHERE review_status='needs_review' AND doc_id=? AND page_index>? "
                "ORDER BY page_index LIMIT 1",
                (doc_id, page_index),
            ).fetchone()
            if row is None:
                row = self.conn.execute(
                    "SELECT doc_id, page_index FROM pages "
                    "WHERE review_status='needs_review' "
                    "ORDER BY doc_id, page_index LIMIT 1"
                ).fetchone()
        return (row["doc_id"], row["page_index"]) if row else None

    def review_queue_summary(self) -> list[tuple[str, int, list[str]]]:
        """Return (doc_id, page_index, flags) for needs_review pages without
        decoding params_json."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT doc_id, page_index, flags FROM pages "
                "WHERE review_status='needs_review' "
                "ORDER BY doc_id, page_index"
            ).fetchall()
        return [(r["doc_id"], r["page_index"], json.loads(r["flags"])) for r in rows]

    def review_queue(self, doc_id: Optional[str] = None) -> list[PageRow]:
        with self._lock:
            if doc_id:
                rows = self.conn.execute(
                    "SELECT * FROM pages WHERE review_status='needs_review' AND doc_id=? "
                    "ORDER BY page_index",
                    (doc_id,),
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT * FROM pages WHERE review_status='needs_review' "
                    "ORDER BY doc_id, page_index"
                ).fetchall()
        return [_row_to_page(r) for r in rows]

    def list_pages(self, doc_id: str) -> list[PageRow]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM pages WHERE doc_id=? ORDER BY page_index", (doc_id,)
            ).fetchall()
        return [_row_to_page(r) for r in rows]

    def doc_ids(self) -> list[str]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT DISTINCT doc_id FROM pages ORDER BY doc_id"
            ).fetchall()
        return [r["doc_id"] for r in rows]

    def review_entries(self, doc_id: str = "", status: str = "") -> list[dict]:
        clauses = ["(review_status='needs_review' OR flags<>'[]')"]
        params: list[str] = []
        if doc_id:
            clauses.append("doc_id=?")
            params.append(doc_id)
        if status:
            clauses.append("review_status=?")
            params.append(status)
        sql = (
            "SELECT doc_id, page_index, review_status, flags FROM pages WHERE "
            + " AND ".join(clauses)
            + " ORDER BY doc_id, page_index"
        )
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [dict(row, flags=json.loads(row["flags"])) for row in rows]

    def page_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self.conn.execute("SELECT doc_id, count(*) FROM pages GROUP BY doc_id"))

    def page_count(self, doc_id: str) -> int:
        with self._lock:
            return self.conn.execute("SELECT count(*) FROM pages WHERE doc_id=?", (doc_id,)).fetchone()[0]

    def add_position_flags(self, doc_id: str, indices) -> int:
        from .model import Flag

        flag = Flag.OUTPUT_POSITION.value
        with self._lock, self.conn:
            cursor = self.conn.executemany(
                """UPDATE pages
                   SET flags=json_insert(flags,'$[#]',?), review_status='needs_review',
                       params_json=json_set(params_json,'$.flags[#]',?,'$.review_status','needs_review'),
                       updated_at=?
                   WHERE doc_id=? AND page_index=? AND review_status IN ('auto','needs_review')
                   AND NOT EXISTS (SELECT 1 FROM json_each(pages.flags) WHERE value=?)""",
                ((flag, flag, time.time(), doc_id, i, flag) for i in indices),
            )
            return cursor.rowcount

    def feedback(
        self, doc_id=None, page_index=None, fields: tuple[str, ...] | None = None,
    ) -> list[dict]:
        target_fields = ("report", "candidate", "review_approve") if fields is None else fields
        if not target_fields:
            return []
        placeholders = ",".join("?" * len(target_fields))
        clauses = [f"field IN ({placeholders})"]
        params: list = list(target_fields)
        if doc_id is not None:
            clauses.append("doc_id=?")
            params.append(doc_id)
        if page_index is not None:
            clauses.append("page_index=?")
            params.append(page_index)
        sql = "SELECT * FROM decisions WHERE " + " AND ".join(clauses) + " ORDER BY id"
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def record_feedback(self, changes) -> None:
        """Commit each page update and its feedback as one transaction."""
        with self._lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            for row, params, kind, value, features in changes:
                current = self.get_page(row.doc_id, row.page_index)
                if current is None or current.params != row.params:
                    raise ValueError("頁の内容が更新されました。再読み込みしてください。")
                now = time.time()
                self.conn.execute(
                    """UPDATE pages SET params_json=?, review_status=?, flags=?, updated_at=?
                       WHERE doc_id=? AND page_index=?""",
                    (_page_to_json(params),
                     params.review_status.value, json.dumps([f.value for f in params.flags]),
                     now, row.doc_id, row.page_index),
                )
                self.conn.execute(
                    """INSERT INTO decisions(doc_id,page_index,decided_by,field,old_value,
                       new_value,features,created_at) VALUES(?,?,?,?,?,?,?,?)""",
                    (row.doc_id, row.page_index, "user", kind,
                     json.dumps({"review_status": row.review_status}),
                     json.dumps(value, ensure_ascii=False),
                     json.dumps(features, ensure_ascii=False, default=str), now),
                )

    def get_doc_meta(self, doc_id: str) -> dict:
        """Return document-level metadata dict (empty dict if absent)."""
        with self._lock:
            row = self.conn.execute(
                "SELECT meta_json FROM doc_meta WHERE doc_id=?", (doc_id,)
            ).fetchone()
        return json.loads(row["meta_json"]) if row else {}

    def get_doc_asset(self, doc_id: str, name: str) -> bytes | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT data FROM doc_asset WHERE doc_id=? AND name=?", (doc_id, name)
            ).fetchone()
        return bytes(row["data"]) if row else None

    def set_doc_asset(self, doc_id: str, name: str, data: bytes) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO doc_asset(doc_id, name, data, updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(doc_id, name) DO UPDATE SET data=excluded.data, "
                "updated_at=excluded.updated_at",
                (doc_id, name, data, time.time()),
            )
            self.conn.commit()

    def delete_doc_asset(self, doc_id: str, name: str) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM doc_asset WHERE doc_id=? AND name=?", (doc_id, name))
            self.conn.commit()

    def set_doc_meta(self, doc_id: str, meta: dict) -> None:
        """Persist document-level metadata dict."""
        with self._lock:
            self.conn.execute(
                "INSERT INTO doc_meta(doc_id, meta_json, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(doc_id) DO UPDATE SET meta_json=excluded.meta_json, "
                "updated_at=excluded.updated_at",
                (doc_id, json.dumps(meta, ensure_ascii=False), time.time()),
            )
            self.conn.commit()

    def log_decision(
        self,
        doc_id: str,
        page_index: int,
        decided_by: str,
        field: str,
        old_value,
        new_value,
        features: dict,
    ) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO decisions(doc_id, page_index, decided_by, field, "
                "old_value, new_value, features, created_at) VALUES(?,?,?,?,?,?,?,?)",
                (
                    doc_id,
                    page_index,
                    decided_by,
                    field,
                    json.dumps(old_value, ensure_ascii=False, default=str),
                    json.dumps(new_value, ensure_ascii=False, default=str),
                    json.dumps(features, ensure_ascii=False, default=str),
                    time.time(),
                ),
            )
            self.conn.commit()

    def decisions_for_training(self, field: Optional[str] = None) -> list[dict]:
        """Return (features, new_value) pairs for the learning step."""
        with self._lock:
            if field:
                rows = self.conn.execute(
                    "SELECT features, new_value FROM decisions WHERE field=?", (field,)
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT field, features, new_value FROM decisions"
                ).fetchall()
        return [dict(r) for r in rows]

    # --- parameter profile (docs/PARAM_PROFILE_PLAN.md) ---

    def save_book(self, book_id: str, *, isbn=None, title=None, author=None,
                  publisher=None, year=None, ndc=None, fmt=None,
                  writing_dir=None, binding=None,
                  source=None, confidence=None) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO book(book_id,isbn,title,author,publisher,year,ndc,"
                "fmt,writing_dir,binding,source,confidence,resolved_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(book_id) DO UPDATE SET isbn=excluded.isbn,"
                "title=excluded.title,author=excluded.author,"
                "publisher=excluded.publisher,year=excluded.year,ndc=excluded.ndc,"
                "fmt=excluded.fmt,writing_dir=excluded.writing_dir,"
                "binding=excluded.binding,source=excluded.source,"
                "confidence=excluded.confidence,resolved_at=excluded.resolved_at",
                (book_id, isbn, title, author, publisher, year, ndc, fmt,
                 writing_dir, binding, source, confidence, time.time()),
            )
            self.conn.commit()

    def save_scan_profile(self, book_id: str, scanner_sig, front_end, body_end,
                          page_count, ocr_pages, profile_json: str) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO scan_profile(book_id,scanner_sig,front_end,body_end,"
                "page_count,ocr_pages,profile_json,created_at) "
                "VALUES(?,?,?,?,?,?,?,?) "
                "ON CONFLICT(book_id) DO UPDATE SET scanner_sig=excluded.scanner_sig,"
                "front_end=excluded.front_end,body_end=excluded.body_end,"
                "page_count=excluded.page_count,ocr_pages=excluded.ocr_pages,"
                "profile_json=excluded.profile_json,created_at=excluded.created_at",
                (book_id, scanner_sig, front_end, body_end, page_count,
                 ocr_pages, profile_json, time.time()),
            )
            self.conn.commit()

    def save_page_features(self, book_id: str, feats) -> None:
        rows = [(book_id, f.page_index, int(f.is_ocr), f.region_count,
                 f.deskew_angle, f.deskew_conf, f.content_w, f.content_h,
                 f.nombre_value, f.nombre_cx, f.nombre_cy, int(f.blank))
                for f in feats]
        with self._lock:
            self.conn.execute(
                "DELETE FROM page_feature WHERE book_id=?", (book_id,))
            self.conn.executemany(
                "INSERT INTO page_feature(book_id,page_index,is_ocr,region_count,"
                "deskew_angle,deskew_conf,content_w,content_h,nombre_value,"
                "nombre_cx,nombre_cy,blank) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            self.conn.commit()

    def save_region_features(self, book_id: str, feats) -> None:
        rows = [(book_id, f.page_index, f.cls, f.x0, f.y0, f.x1, f.y1,
                 f.conf, f.source) for f in feats]
        with self._lock:
            self.conn.execute(
                "DELETE FROM region_feature WHERE book_id=?", (book_id,))
            self.conn.executemany(
                "INSERT INTO region_feature(book_id,page_index,cls,x0,y0,x1,y1,"
                "conf,source) VALUES(?,?,?,?,?,?,?,?,?)", rows)
            self.conn.commit()

    def page_features(self, book_id: str) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM page_feature WHERE book_id=? ORDER BY page_index",
                (book_id,)).fetchall()
        return [dict(r) for r in rows]

    def upsert_bucket_param(self, scanner, fmt, genre, writing, binding,
                            param_name: str, median, mad, n) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO bucket_profile(scanner,fmt,genre,writing,binding,"
                "param_name,median,mad,n,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(scanner,fmt,genre,writing,binding,param_name) DO "
                "UPDATE SET median=excluded.median,mad=excluded.mad,n=excluded.n,"
                "updated_at=excluded.updated_at",
                (scanner or "", fmt or "", genre or "", writing or "",
                 binding or "", param_name, median, mad, n, time.time()),
            )
            self.conn.commit()

    def get_bucket_param(self, scanner, fmt, genre, writing, binding,
                         param_name: str):
        with self._lock:
            row = self.conn.execute(
                "SELECT median,mad,n FROM bucket_profile WHERE scanner=? AND "
                "fmt=? AND genre=? AND writing=? AND binding=? AND param_name=?",
                (scanner or "", fmt or "", genre or "", writing or "",
                 binding or "", param_name)).fetchone()
        return (row["median"], row["mad"], row["n"]) if row else None

    def merge_from(self, other: "Store", full_run: bool = True) -> None:
        """Fold *other* store's tables into this store inside a single transaction.

        Copies raw page rows directly without deserializing/re-serializing
        PageParams. When *full_run* is True (whole-book analysis), replaces each
        doc's pages (pruning stale trailing rows) and copies the per-book
        profile tables (book, scan_profile, page_feature, region_feature) and
        doc_asset rows. When *full_run* is False (--pages subset), upserts the
        processed pages and leaves profile tables untouched. The document's
        stroke adjustment is copied in either mode when present. Any rows in
        decisions and bucket_profile present in *other* are also merged.
        """
        pages_by_doc: dict[str, list[tuple]] = {}
        assets_by_doc: dict[str, list[tuple]] = {}
        other_metas: dict[str, dict] = {}
        with other._lock:
            raw_pages = other.conn.execute(
                "SELECT doc_id, page_index, params_json, review_status, flags, updated_at "
                "FROM pages ORDER BY doc_id, page_index"
            ).fetchall()
            for r in raw_pages:
                pages_by_doc.setdefault(r["doc_id"], []).append(
                    (
                        r["doc_id"], r["page_index"], r["params_json"],
                        r["review_status"], r["flags"], r["updated_at"],
                    )
                )
            doc_ids = list(pages_by_doc.keys())
            if doc_ids:
                placeholders = ",".join("?" * len(doc_ids))
                for m in other.conn.execute(
                    f"SELECT doc_id, meta_json FROM doc_meta WHERE doc_id IN ({placeholders})",
                    doc_ids,
                ).fetchall():
                    other_metas[m["doc_id"]] = json.loads(m["meta_json"])
                if full_run:
                    for a in other.conn.execute(
                        f"SELECT doc_id, name, data, updated_at FROM doc_asset "
                        f"WHERE doc_id IN ({placeholders})",
                        doc_ids,
                    ).fetchall():
                        assets_by_doc.setdefault(a["doc_id"], []).append(
                            (a["doc_id"], a["name"], bytes(a["data"]), a["updated_at"])
                        )
            books = other.conn.execute(
                "SELECT book_id,isbn,title,author,publisher,year,ndc,fmt,"
                "writing_dir,binding,source,confidence,resolved_at FROM book"
            ).fetchall()
            scan_profiles = other.conn.execute(
                "SELECT book_id,scanner_sig,front_end,body_end,page_count,"
                "ocr_pages,profile_json,created_at FROM scan_profile"
            ).fetchall()
            page_feats = other.conn.execute(
                "SELECT book_id,page_index,is_ocr,region_count,deskew_angle,"
                "deskew_conf,content_w,content_h,nombre_value,nombre_cx,"
                "nombre_cy,blank FROM page_feature"
            ).fetchall()
            region_feats = other.conn.execute(
                "SELECT book_id,page_index,cls,x0,y0,x1,y1,conf,source FROM region_feature"
            ).fetchall()
            decisions = other.conn.execute(
                "SELECT doc_id, page_index, decided_by, field, old_value, "
                "new_value, features, created_at FROM decisions ORDER BY id"
            ).fetchall()
            buckets = other.conn.execute(
                "SELECT scanner,fmt,genre,writing,binding,param_name,"
                "median,mad,n,updated_at FROM bucket_profile"
            ).fetchall()

        book_rows = [tuple(b) for b in books]
        sp_rows = [tuple(sp) for sp in scan_profiles]
        pf_rows = [tuple(pf) for pf in page_feats]
        rf_rows = [tuple(rf) for rf in region_feats]
        decision_rows = [tuple(d) for d in decisions]
        bucket_rows = [tuple(bp) for bp in buckets]
        now = time.time()

        with self._lock, self.conn:
            for doc, rows in pages_by_doc.items():
                self.conn.executemany(_UPSERT_PAGE_SQL, rows)
                if full_run:
                    n = len(rows)
                    self.conn.execute(
                        "DELETE FROM pages WHERE doc_id=? AND page_index>=?",
                        (doc, n),
                    )
                    self.conn.execute(
                        "DELETE FROM page_feature WHERE book_id=? AND page_index>=?",
                        (doc, n),
                    )
                    self.conn.execute(
                        "DELETE FROM region_feature WHERE book_id=? AND page_index>=?",
                        (doc, n),
                    )
                other_meta = other_metas.get(doc, {})
                adjust = other_meta.get("highlighter_stroke_adjust")
                if full_run and adjust is None:
                    adjust = 0.0
                meta_row = self.conn.execute(
                    "SELECT meta_json FROM doc_meta WHERE doc_id=?", (doc,)
                ).fetchone()
                meta = json.loads(meta_row["meta_json"]) if meta_row else {}
                updated_meta = dict(meta)
                if adjust is not None:
                    updated_meta["highlighter_stroke_adjust"] = adjust
                if "scan_layout" in other_meta and (full_run or "scan_layout" not in updated_meta):
                    updated_meta["scan_layout"] = other_meta["scan_layout"]
                if "blank_insert_before" in other_meta and full_run:
                    updated_meta["blank_insert_before"] = other_meta["blank_insert_before"]
                if full_run:
                    # a full run decides the drops and cover (finish.py) afresh
                    for key in ("drop", "cover"):
                        if key in other_meta:
                            updated_meta[key] = other_meta[key]
                        else:
                            updated_meta.pop(key, None)
                    self.conn.execute("DELETE FROM doc_asset WHERE doc_id=?", (doc,))
                    doc_assets = assets_by_doc.get(doc)
                    if doc_assets:
                        self.conn.executemany(
                            "INSERT INTO doc_asset(doc_id, name, data, updated_at) "
                            "VALUES(?,?,?,?) "
                            "ON CONFLICT(doc_id, name) DO UPDATE SET "
                            "data=excluded.data, updated_at=excluded.updated_at",
                            doc_assets,
                        )
                if updated_meta != meta:
                    self.conn.execute(
                        "INSERT INTO doc_meta(doc_id, meta_json, updated_at) VALUES(?,?,?) "
                        "ON CONFLICT(doc_id) DO UPDATE SET meta_json=excluded.meta_json, "
                        "updated_at=excluded.updated_at",
                        (doc, json.dumps(updated_meta, ensure_ascii=False), now),
                    )

            if full_run:
                if book_rows:
                    self.conn.executemany(_UPSERT_BOOK_SQL, book_rows)
                if sp_rows:
                    self.conn.executemany(_UPSERT_SCAN_PROFILE_SQL, sp_rows)
                pf_book_ids = {b["book_id"] for b in books} | {pf["book_id"] for pf in page_feats} | set(doc_ids)
                for bid in pf_book_ids:
                    self.conn.execute("DELETE FROM page_feature WHERE book_id=?", (bid,))
                if pf_rows:
                    self.conn.executemany(
                        "INSERT INTO page_feature(book_id,page_index,is_ocr,region_count,"
                        "deskew_angle,deskew_conf,content_w,content_h,nombre_value,"
                        "nombre_cx,nombre_cy,blank) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        pf_rows,
                    )
                rf_book_ids = {b["book_id"] for b in books} | {rf["book_id"] for rf in region_feats} | set(doc_ids)
                for bid in rf_book_ids:
                    self.conn.execute("DELETE FROM region_feature WHERE book_id=?", (bid,))
                if rf_rows:
                    self.conn.executemany(
                        "INSERT INTO region_feature(book_id,page_index,cls,x0,y0,x1,y1,"
                        "conf,source) VALUES(?,?,?,?,?,?,?,?,?)",
                        rf_rows,
                    )

            if decision_rows:
                self.conn.executemany(
                    "INSERT INTO decisions(doc_id, page_index, decided_by, field, "
                    "old_value, new_value, features, created_at) VALUES(?,?,?,?,?,?,?,?)",
                    decision_rows,
                )

            if bucket_rows:
                self.conn.executemany(_UPSERT_BUCKET_SQL, bucket_rows)


def _page_to_json(params: PageParams) -> str:
    from dataclasses import asdict

    from .model import _enc, _model_fields

    return json.dumps(
        asdict(params, dict_factory=_model_fields), ensure_ascii=False, default=_enc
    )


def _page_to_dict(params: PageParams) -> dict:
    return json.loads(_page_to_json(params))


def _row_to_page(row: sqlite3.Row) -> PageRow:
    return PageRow(
        doc_id=row["doc_id"],
        page_index=row["page_index"],
        params=_decode_page(json.loads(row["params_json"])),
        review_status=row["review_status"],
        flags=json.loads(row["flags"]),
    )
