"""Japanese archive review screens and their JSON endpoints."""

import hashlib
import inspect
import json
from collections import OrderedDict
from dataclasses import replace
from functools import lru_cache
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Lock
from urllib.parse import quote, urlencode

from fastapi import HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field, FiniteFloat

from ..learn import page_features
from ..model import Box, ReviewStatus
from ..review import (
    Archive, DIRECTIONS, KINDS, issue_label, latest_issue, output_png, pdf_raster,
    recommendations, report_change,
)
from ..review_detection import placement
from ..store import _page_to_dict

FLAGS = {
    "user_report": "ユーザー報告", "output_position_outlier": "同じ側の頁との版面位置のずれ",
    "deskew_low_confidence": "傾き補正の確信度が低い", "margin_not_found": "余白を判定できない",
    "margin_inconsistent_with_neighbors": "近傍の頁と余白が異なる",
    "page_kind_borderline": "白黒・カラーの判定が不確か", "ocr_low_coverage": "文字認識の範囲が狭い",
    "ocr_dropout_retry_fired": "文字認識を再試行", "detection_density_anomaly": "文字領域の密度が異常",
    "no_text_detected": "文字を検出できない", "ocr_failed_on_page": "文字認識でエラー",
    "nombre_unreadable": "印刷頁番号を読み取れない", "page_number_gap": "印刷頁番号に欠番",
    "page_reoriented_to_match_book": "頁を本の向きに回転", "scanner_streak": "スキャナーの筋",
    "content_scaled_down_to_match_book": "版面を本の頁サイズに合わせて縮小",
}
STATES = {"needs_review": "未対応", "corrected": "修正済み", "approved": "問題なし", "auto": "自動処理済み"}

CSS = """
*{box-sizing:border-box}
[hidden]{display:none!important}
:root{color-scheme:light;--ink:#17283a;--muted:#4d6172;--accent:#245b7e;--wash:#f0f4f6;--line:#d1dee5}
body{margin:0;background:var(--wash);color:var(--ink);font:16px/1.55 system-ui,'Yu Gothic UI',sans-serif}
header{background:#152e45;color:white;padding:1rem max(1rem,calc((100% - 1240px)/2));font-weight:700}
header a{color:white;text-decoration:none}
main{max-width:1280px;margin:auto;padding:1.6rem 1.2rem 4rem}
h1{line-height:1.3;margin:.25rem 0 1.2rem;font-size:clamp(1.45rem,3vw,2.35rem)}
h2{font-size:1.3rem;margin:1.2rem 0 .6rem}
h3{font-size:1rem;line-height:1.45;margin:0}
a{color:var(--accent);text-underline-offset:.17em}
section,details{background:white;border:1px solid var(--line);border-radius:12px;padding:1rem 1.2rem;margin-bottom:1rem;min-width:0}
summary{cursor:pointer;font-weight:700}
.controls{display:flex;gap:.8rem;align-items:end;flex-wrap:wrap;margin:.6rem 0}
label{font-weight:600;display:block}
label>input,label>select{display:block;margin-top:.25rem}
input,select,textarea,button{font:inherit;border-radius:6px;border:1px solid #8ca4b5;background:white;color:var(--ink);padding:.45rem .65rem}
.controls select{max-width:min(100%,600px)}
.controls label{min-width:0}
input[type=number]{width:8rem}
button{cursor:pointer;font-weight:700}
button:disabled{cursor:wait;opacity:.58}
button.primary{background:#245b7e;border-color:#245b7e;color:white}
button:hover,a:hover{filter:brightness(.90)}
:focus-visible{outline:3px solid #cf831b;outline-offset:2px}
textarea{width:100%;display:block;margin:.6rem 0}
.muted{color:var(--muted)}
.notice{padding:.55rem .75rem;background:#e8f1f7;border-radius:6px}
.error{color:#9b2320}
table{width:100%;border-collapse:collapse}
th,td{padding:.65rem .5rem;text-align:left;border-bottom:1px solid var(--line)}
th:first-child,td:first-child,th:last-child,td:last-child{white-space:nowrap}
.badge{font-size:.86rem;font-weight:700;background:#e6eef4;padding:.18rem .52rem;border-radius:20px}
.badge.needs_review{background:#f9ebcb;color:#6b460c}
.badge.corrected{background:#e2f1e7;color:#1d5739}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));gap:.75rem}
figure{margin:0;background:#f0f4f6;border:1px solid var(--line);border-radius:8px;overflow:hidden}
figcaption,.cardBody{padding:.6rem .75rem}
figure img{width:100%;display:block;object-fit:contain;background:#e7edf1}
figure.current{border:2px solid var(--accent)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));gap:.85rem}
.card{background:#f7f9fa;border:1px solid var(--line);border-radius:9px;overflow:hidden;margin:0;padding:0}
.card:has(input:checked){outline:2px solid var(--accent);outline-offset:-2px}
.card label{display:flex;align-items:flex-start;gap:.45rem;cursor:pointer}
.card img{width:100%;display:block;cursor:zoom-in;min-height:140px;background:white}
.card p{font-size:.88rem;margin:.35rem 0 0}
#figureSource{position:relative;width:min(100%,460px);touch-action:none;cursor:crosshair}
#figureSource img{width:100%;display:block;pointer-events:none}
#figureRect{position:absolute;border:2px solid #a01713;background:#dc5b283a;pointer-events:none}
@media(max-width:600px){main{padding:1rem .55rem}section,details{padding:.75rem}th,td{white-space:normal!important}}
"""

JS = """
async function send(url, data) {
  const response = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'},
                                    body:JSON.stringify(data)});
  const payload = await response.json();
  if (!response.ok) throw Error(typeof payload.detail === 'string' ? payload.detail : '入力内容を確認してください。');
  return payload;
}
function announce(element, message, error=false) {
  element.textContent=message;
  element.className=error?'notice error':'notice';
}
function connect(id, action) {
  const form=document.getElementById(id);
  if (!form) return;
  form.addEventListener('submit', async event=>{
    event.preventDefault();
    const button=event.submitter || form.querySelector('button');
    const status=form.querySelector('[role=status]');
    button.disabled=true;
    try { await action(new FormData(form), status); }
    catch (error) { announce(status,error.message,true); }
    finally { button.disabled=false; }
  });
}
"""

INDEX_JS = """
connect('paste', async (data, status)=>{
  const result=await send('/api/archive/import',{text:data.get('text')});
  sessionStorage.setItem('reviewImport', result.count+'件の報告を取り込みました。');
  location.reload();
});
const receipt=sessionStorage.getItem('reviewImport');
if(receipt) {
  announce(document.getElementById('receipt'),receipt);
  sessionStorage.removeItem('reviewImport');
}
connect('openPage', async data=>{
  location.href='/review/'+encodeURIComponent(data.get('doc'))+'/'+data.get('page');
});
"""

PAGE_JS = """
const base=location.pathname.replace('/review/','/api/archive/');
let box=null;
const issueForm=document.getElementById('reportForm');
const shiftFields=document.getElementById('shiftFields');
function syncShift() {
  shiftFields.hidden=issueForm.elements.kind.value!=='shift';
  shiftFields.disabled=shiftFields.hidden;
}
issueForm.elements.kind.addEventListener('change',syncShift);
syncShift();
connect('reportForm', async data=>{
  await send(base+'/report',Object.fromEntries(data));
  location.reload();
});
connect('approveForm', async (_,status)=>{
  await send(base+'/approve',{});
  location.reload();
});
connect('rebuildForm', async (_,status)=>{
  announce(status,'OCR済 PDFを作り直しています。');
  const result=await send(base+'/rebuild',{});
  announce(status,'出力先 '+result.path);
});
connect('saveForm', async (data,status)=>{
  if(!data.get('candidate')) throw Error('修正候補を選んでください。');
  announce(status,'修正頁を作り直しています。');
  await send(base+'/save',{candidate:data.get('candidate'),revision:data.get('revision'),box});
  location.reload();
});
async function loadCandidates() {
  const cards=document.getElementById('cards');
  const status=document.getElementById('candidateStatus');
  try {
    announce(status,'修正候補を計算しています。');
    cards.replaceChildren();
    const data=await send(base+'/candidates',{box});
    document.querySelector('[name=revision]').value=data.revision;
    document.querySelector('#saveForm button').disabled=!data.items.length;
    announce(status,data.items.length ? '候補を選択し、プレビューを拡大して確認できます。'
      : '原本画像で図版領域を指定するか、問題の種類を報告してください。');
    data.items.forEach((item,index)=>{
      const card=document.createElement('article'); card.className='card';
      const link=document.createElement('a'); link.href=item.preview; link.target='_blank';
      const image=document.createElement('img'); image.src=item.preview; image.alt=item.title; image.loading='lazy';
      link.append(image); card.append(link);
      const body=document.createElement('div'); body.className='cardBody';
      const label=document.createElement('label');
      const radio=document.createElement('input'); radio.type='radio'; radio.name='candidate'; radio.value=item.id;
      label.append(radio,document.createTextNode((index+1)+'位　'+item.title)); body.append(label);
      const reason=document.createElement('p'); reason.textContent=item.reason; body.append(reason);
      card.append(body); cards.append(card);
    });
  } catch(error) { announce(status,error.message,true); }
}
const figureSource=document.getElementById('figureSource');
if(figureSource) {
  let start=null;
  const rect=document.getElementById('figureRect');
  function point(event){
    const b=figureSource.getBoundingClientRect();
    return [Math.min(1,Math.max(0,(event.clientX-b.left)/b.width)),
            Math.min(1,Math.max(0,(event.clientY-b.top)/b.height))];
  }
  function draw(event) {
    const end=point(event), x=Math.min(start[0],end[0]), y=Math.min(start[1],end[1]);
    const w=Math.abs(end[0]-start[0]), h=Math.abs(end[1]-start[1]);
    Object.assign(rect.style,{left:100*x+'%',top:100*y+'%',width:100*w+'%',height:100*h+'%'});
    return [x,y,x+w,y+h];
  }
  figureSource.addEventListener('pointerdown',event=>{
    start=point(event); figureSource.setPointerCapture(event.pointerId);
  });
  figureSource.addEventListener('pointermove',event=>{if(start) draw(event);});
  figureSource.addEventListener('pointerup',event=>{
    if(!start) return;
    const chosen=draw(event); start=null;
    if(chosen[2]-chosen[0]>.015 && chosen[3]-chosen[1]>.015) {box=chosen;loadCandidates();}
  });
}
loadCandidates();
"""


class ImportBody(BaseModel):
    text: str = Field(max_length=500_000)


class ReportBody(BaseModel):
    kind: str
    direction: str | None = None
    unit: str | None = None
    amount: FiniteFloat | None = None
    note: str = Field(default="", max_length=4000)


class BoxBody(BaseModel):
    box: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] | None = None


class SaveBody(BoxBody):
    candidate: str
    revision: str


def layout(title, content, script):
    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} | HokusaiPress</title><style>{CSS}</style></head>
<body><header><a href="/">HokusaiPress　書庫レビュー</a></header>
<main>{content}</main><script>{JS}{script}</script></body></html>"""


def badge(status):
    return f'<span class="badge {status}">{STATES[status]}</span>'


def page_link(doc_id, number):
    return f"/review/{quote(doc_id, safe='')}/{number}"


def register_archive(app, store, library, ocr_dir, out_dir):
    archive = Archive(store, library, ocr_dir, out_dir)
    render_slots = BoundedSemaphore(2)
    feedback_has_fields = "fields" in inspect.signature(store.feedback).parameters
    preview_lock = Lock()
    preview_cache: OrderedDict[tuple, bytes] = OrderedDict()
    preview_cache_max = 32
    saved_cache: OrderedDict[tuple[str, int, str], bytes] = OrderedDict()
    saved_cache_max = 32

    def _lru_get(cache, key):
        with preview_lock:
            value = cache.get(key)
            if value is not None:
                cache.move_to_end(key)
            return value

    def _lru_put(cache, key, value, maxsize):
        with preview_lock:
            cache[key] = value
            cache.move_to_end(key)
            while len(cache) > maxsize:
                cache.popitem(last=False)

    def _params_digest(params) -> str:
        return hashlib.sha256(
            json.dumps(_page_to_dict(params), sort_keys=True).encode()
        ).hexdigest()[:24]

    def find(doc_id, number):
        try:
            row = archive.page(doc_id, number)
        except (ValueError, OSError) as error:
            raise HTTPException(404, str(error)) from error
        if row is None:
            raise HTTPException(404, "頁が見つかりません。")
        return row

    @app.get("/", response_class=HTMLResponse)
    def index(doc: str = "", status: str = "needs_review", batch: int = 1):
        from itertools import groupby

        counts = store.page_counts()
        book_options = "".join(
            f'<option value="{escape(key)}" {"selected" if key == doc else ""}>{escape(key)}</option>'
            for key in counts)
        status_options = "".join(
            f'<option value="{key}" {"selected" if key == status else ""}>{label}</option>'
            for key, label in [("", "すべて"), *list(STATES.items())[:3]])
        reports = {}
        events = (store.feedback(doc or None, fields=("report",))
                  if feedback_has_fields else store.feedback(doc or None))
        for event in events:
            if event["field"] == "report":
                reports.setdefault((event["doc_id"], event["page_index"]), []).append(
                    json.loads(event["new_value"]))
        rows = store.review_entries(doc, status)
        books = [(key, list(entries)) for key, entries in groupby(rows, key=lambda row: row["doc_id"])]
        books.sort(key=lambda item: (not any((item[0], row["page_index"]) in reports
                                            for row in item[1]), item[0]))
        batch = max(1, min(batch, (len(books) + 7) // 8))
        groups = []
        for key, entries in books[(batch - 1) * 8:batch * 8]:
            try:
                numbers = archive.numbers(key, counts[key])
            except (ValueError, OSError) as error:
                groups.append(f'<section class="error">{escape(str(error))}</section>')
                continue
            items = []
            for row in entries:
                index = row["page_index"]
                number = numbers.to_pdf(index)
                reasons = [FLAGS.get(flag, "自動検出の要確認項目") for flag in row["flags"]
                           if flag != "user_report"]
                for report in reports.get((key, index), ()):
                    reasons.append(issue_label(report) + (
                        f'（{report["note"]}）' if report.get("note") else ""))
                link = page_link(key, number)
                legacy = (f' <a href="/page/{quote(key, safe="")}/{index+1}">{escape(key)} p{index+1}</a>'
                          if not ocr_dir else "")
                items.append(f'<tr><td><a href="{link}">{number}頁</a>{legacy}</td>'
                             f'<td>{escape("／".join(reasons)) or "要確認"}</td>'
                             f'<td>{badge(row["review_status"])}</td></tr>')
            groups.append(f'<section><h3>{escape(key)}</h3><table><thead><tr>'
                          '<th>OCR済 PDF頁</th><th>理由</th><th>状態</th></tr></thead>'
                          f'<tbody>{"".join(items)}</tbody></table></section>')
        navigation = "　".join(
            f'<a href="/?{urlencode(dict(doc=doc, status=status, batch=i))}">{label}</a>'
            for i, label in [(batch - 1, "← 前の本"), (batch + 1, "次の本 →")]
            if 1 <= i <= (len(books) + 7) // 8
        )
        return layout("要注意ページ", f"""
<h1>要注意ページ</h1><p id="receipt" role="status"></p>
<section>
<form class="controls" method="get"><label>本<select name="doc"><option value="">すべての本</option>{book_options}</select></label>
<label>状態<select name="status">{status_options}</select></label>
<button class="primary">絞り込む</button></form>
<form id="openPage" class="controls"><label>本から頁を開く<select name="doc" required>
<option value="">本を選択</option>{book_options}</select></label>
<label>OCR済 PDF頁<input type="number" name="page" min="1" required></label><button>頁を開く</button></form>
</section>
<details><summary>報告表を取り込む</summary><form id="paste">
<label for="pasteText">ファイル名、PDFページ番号、内容の順に貼り付け（タブ区切りまたはCSV）</label>
<textarea id="pasteText" name="text" rows="5" required></textarea>
<button class="primary">報告を取り込む</button><p role="status"></p></form></details>
<h2>{len(rows):,}頁</h2><p>{navigation}</p>
{''.join(groups) if groups else '<p>該当する頁はありません。</p>'}<p>{navigation}</p>
""", INDEX_JS)

    def neighbors(row, number, numbers, slots=1):
        targets = []
        for step in range(-2 * slots, 2 * slots + 1, 2):
            if not step or (other := number + step) < 1:
                continue
            try:
                index = numbers.to_index(other)
            except ValueError:
                continue
            targets.append((other, index))
        if not targets:
            return []
        if hasattr(store, "get_pages"):
            pages = store.get_pages(row.doc_id, [idx for _, idx in targets])
            return [(other, pages[idx]) for other, idx in targets if idx in pages]
        result = []
        for other, idx in targets:
            item = store.get_page(row.doc_id, idx)
            if item is not None:
                result.append((other, item))
        return result

    @app.get("/review/{doc_id}/{number}", response_class=HTMLResponse)
    def view(doc_id: str, number: int):
        row = find(doc_id, number)
        events = store.feedback(doc_id, row.page_index)
        issue = latest_issue(events, row)
        current = page_link(doc_id, number)
        numbers = archive.numbers(doc_id, store.page_count(doc_id))
        images = {f"原本 · {number}頁": "original",
                  f"現在の出力 · {number}頁": "current"}
        if row.review_status == "corrected" and any(e["field"] == "candidate" for e in events):
            images[f"保存した出力 · {number}頁"] = "saved"
        for prev, _ in neighbors(row, number, numbers):
            label = "前の同じ側の頁" if prev < number else "次の同じ側の頁"
            images[f"{label} · {prev}頁"] = f"neighbor-{prev}"
        figures = "".join(
            f'<figure class="{kind}"><figcaption>{label}</figcaption>'
            f'<a href="{current}/{kind}.png" target="_blank"><img src="{current}/{kind}.png" alt="{label}"></a></figure>'
            for label, kind in images.items())
        kinds = "".join(f'<option value="{key}">{label}</option>' for key, label in KINDS.items())
        directions = "".join(f'<option>{direction}</option>' for direction in DIRECTIONS)
        history = []
        if any(event["field"] == "report" for event in events):
            history.append(escape(issue_label(issue)))
        if issue.get("note"):
            history.append(escape(issue["note"]))
        history.extend(FLAGS.get(flag, "自動検出の要確認項目") for flag in row.flags
                       if flag != "user_report")
        advanced = f'/page/{quote(doc_id, safe="")}/{row.page_index + 1}'
        return layout(f"{number}頁", f"""
<p><a href="/?{urlencode({'doc':doc_id,'status':''})}">← この本の要注意ページ</a>　<a href="/">書庫の一覧</a></p>
<h1>{escape(doc_id)}<br>OCR済 PDF {number}頁</h1>
<p>{badge(row.review_status)}　{'／'.join(history)}</p>
<section><h2>原本と出力を比較</h2><p class="muted">青枠は検出した版面です。同じ側の前後の頁と比べられます。</p>
<div class="grid">{figures}</div></section>
<details><summary>問題を報告</summary><form id="reportForm">
<div class="controls"><label>種類<select name="kind">{kinds}</select></label></div>
<fieldset id="shiftFields" class="controls"><legend>ずれている方向と量</legend>
<label>方向<select name="direction">{directions}</select></label>
<label>量<input type="number" name="amount" min=".1" max="50" step=".1" value="1" required></label>
<label>単位<select name="unit"><option>文字</option><option>行</option></select></label></fieldset>
<label>メモ<textarea name="note" rows="2"></textarea></label>
<button class="primary">報告を保存</button><p role="status"></p></form></details>
<section id="recommendations"><h2>修正候補</h2><p id="candidateStatus" role="status"></p>
<form id="saveForm"><input type="hidden" name="revision"><div id="cards" class="cards"></div>
<p><button class="primary" disabled>修正を保存</button></p><p role="status"></p></form></section>
<details id="figureEdit"><summary>図版領域を指定する</summary>
<p>原本画像で図版を囲むようにドラッグしてください。</p>
<div id="figureSource"><img src="{current}/original.png" alt="図版領域を選ぶ原本画像"><div id="figureRect"></div></div></details>
<section><div class="controls"><form id="approveForm"><button>問題なしにする</button><p role="status"></p></form>
<form id="rebuildForm"><button>この本の OCR済 を作り直す</button><p role="status"></p></form></div>
<a href="{advanced}">内容枠・ノンブルの詳細編集</a></section>
""", PAGE_JS)

    @app.get("/review/{doc_id}/{number}/{kind}.png")
    def compare(doc_id: str, number: int, kind: str):
        from ..preview import _deskew

        row = find(doc_id, number)
        cache_control = "no-store"
        if kind == "original":
            image = _deskew(archive.original(row.params), row.params.deskew.angle_deg)
            png = output_png(image)
            cache_control = "private, max-age=60"
        elif kind == "saved":
            saved_key = (doc_id, number, _params_digest(row.params))
            png = _lru_get(saved_cache, saved_key)
            if png is None:
                with render_slots, TemporaryDirectory(dir=_scratch()) as temp:
                    path = Path(temp) / "saved.pdf"
                    archive.build_pages(doc_id, [row.params], path)
                    png = output_png(pdf_raster(path, 0), placement(row.params))
                _lru_put(saved_cache, saved_key, png, saved_cache_max)
        else:
            if kind.startswith("neighbor-") and kind[9:].isdigit():
                row = find(doc_id, int(kind[9:]))
            elif kind != "current":
                raise HTTPException(404, "画像が見つかりません。")
            params = row.params
            # The published raster predates any saved candidate.
            corrections = [e for e in store.feedback(doc_id, row.page_index)
                           if e["field"] == "candidate"]
            if corrections and archive.filename(doc_id) in archive.ocr_files:
                from ..model import _decode_page

                before = json.loads(corrections[0]["new_value"]).get("before")
                if before:
                    params = _decode_page(before)
            png = output_png(archive.published(row), placement(params))
        return Response(png, media_type="image/png", headers={"Cache-Control": cache_control})

    def _scratch():
        directory = archive.out_dir.parent
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    @app.post("/api/archive/import")
    def import_reports(body: ImportBody):
        try:
            return {"count": archive.import_reports(body.text)}
        except (ValueError, OSError) as error:
            raise HTTPException(400, str(error)) from error

    @app.post("/api/archive/{doc_id}/{number}/report")
    def report(doc_id: str, number: int, body: ReportBody):
        row = find(doc_id, number)
        if body.kind not in KINDS or (body.kind == "shift" and (
            body.direction not in DIRECTIONS or body.unit not in ("文字", "行")
            or body.amount is None or not 0 < body.amount <= 50
        )) or (body.kind == "other" and not body.note.strip()):
            raise HTTPException(400, "問題の種類、ずれの方向と量、またはメモを確認してください。")
        item = body.model_dump(exclude_none=True)
        item["pdf_page"] = number
        store.record_feedback([report_change(row, item)])
        return {"status": "needs_review"}

    def revision(row, entries, box):
        state = [_page_to_dict(row.params), [e["id"] for e in entries], box]
        return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()[:24]

    @lru_cache(maxsize=24)
    def plan(doc_id, number, expected, box):
        row = find(doc_id, number)
        events = store.feedback(doc_id, row.page_index)
        if revision(row, events, box) != expected:
            raise HTTPException(409, "頁の内容が更新されました。再読み込みしてください。")
        issue = latest_issue(events, row)
        original = archive.original(row.params) if box or issue["kind"] in ("shift", "clipped", "other") else None
        figure = None
        if box is not None:
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise HTTPException(400, "図版領域を指定し直してください。")
            h, w = original.shape[:2]
            figure = Box(x0*w, y0*h, x1*w, y1*h)
        numbers = archive.numbers(doc_id, store.page_count(doc_id))
        references = [area for _, item in neighbors(row, number, numbers, 5)
                      if (area := placement(item.params)) is not None]
        black = float((archive.published(row, 600).mean(axis=2) <= 40).mean()) if issue["kind"] in ("binarize", "other") else 0.0
        return row, recommendations(row, issue, references, black, original, figure)

    @app.post("/api/archive/{doc_id}/{number}/candidates")
    def candidates(doc_id: str, number: int, body: BoxBody):
        row = find(doc_id, number)
        rev = revision(row, store.feedback(doc_id, row.page_index), body.box)
        _, items = plan(doc_id, number, rev, body.box)
        query = urlencode({"box": ",".join(map(str, body.box))}) if body.box else ""
        prefix = f"/api/archive/{quote(doc_id, safe='')}/{number}/{rev}"
        return {"revision": rev, "items": [
            {"id": c.id, "title": c.title, "reason": c.reason, "detail": c.detail,
             "preview": f"{prefix}/{c.id}/output.png" + (f"?{query}" if query else "")}
            for c in items]}

    def choose(doc_id, number, rev, key, box):
        row = find(doc_id, number)
        if revision(row, store.feedback(doc_id, row.page_index), box) != rev:
            raise HTTPException(409, "頁の内容が更新されました。再読み込みしてください。")
        _, items = plan(doc_id, number, rev, box)
        for rank, candidate in enumerate(items, 1):
            if candidate.id == key:
                return row, candidate, rank
        raise HTTPException(404, "候補が見つかりません。")

    @app.get("/api/archive/{doc_id}/{number}/{rev}/{key}/output.png")
    def preview(doc_id: str, number: int, rev: str, key: str, box: str = ""):
        try:
            bounds = tuple(float(v) for v in box.split(",")) if box else None
            if bounds is not None and len(bounds) != 4:
                raise ValueError
        except ValueError as error:
            raise HTTPException(400, "図版領域を指定し直してください。") from error
        cache_key = (doc_id, number, rev, key, bounds)
        png = _lru_get(preview_cache, cache_key)
        if png is None:
            _, candidate, _ = choose(doc_id, number, rev, key, bounds)
            with render_slots, TemporaryDirectory(dir=_scratch()) as temp:
                path = Path(temp) / "preview.pdf"
                archive.build_pages(doc_id, [candidate.params], path)
                png = output_png(pdf_raster(path, 0), placement(candidate.params))
            _lru_put(preview_cache, cache_key, png, preview_cache_max)
        return Response(png, media_type="image/png",
                        headers={"Cache-Control": "private, max-age=300"})

    @app.post("/api/archive/{doc_id}/{number}/save")
    def save(doc_id: str, number: int, body: SaveBody):
        row, candidate, rank = choose(doc_id, number, body.revision, body.candidate, body.box)
        params = replace(candidate.params, review_status=ReviewStatus.CORRECTED)
        # Reuse the already-rendered preview PNG when available (review_status
        # does not affect PDF rendering); otherwise render once and cache it so
        # the post-save reload's saved.png does not rebuild the PDF.
        preview_key = (doc_id, number, body.revision, body.candidate, body.box)
        saved_png = _lru_get(preview_cache, preview_key)
        if saved_png is None:
            with render_slots, TemporaryDirectory(dir=_scratch()) as temp:
                path = Path(temp) / "saved.pdf"
                archive.build_pages(doc_id, [params], path)
                saved_png = output_png(pdf_raster(path, 0), placement(params))
        result = {"id": candidate.id, "rank": rank, "pdf_page": number,
                  "detail": candidate.detail, "before": _page_to_dict(row.params),
                  "after": _page_to_dict(params)}
        try:
            store.record_feedback([(row, params, "candidate", result, page_features(row.params))])
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        _lru_put(saved_cache, (doc_id, number, _params_digest(params)), saved_png, saved_cache_max)
        return {"status": "corrected"}

    @app.post("/api/archive/{doc_id}/{number}/approve")
    def approve(doc_id: str, number: int):
        row = find(doc_id, number)
        params = replace(row.params, review_status=ReviewStatus.APPROVED)
        store.record_feedback([(row, params, "review_approve", {"pdf_page": number}, page_features(row.params))])
        return {"status": "approved"}

    @app.post("/api/archive/{doc_id}/{number}/rebuild")
    def rebuild(doc_id: str, number: int):
        find(doc_id, number)
        try:
            with render_slots:
                return {"path": str(archive.rebuild(doc_id))}
        except (ValueError, OSError) as error:
            raise HTTPException(400, str(error)) from error
