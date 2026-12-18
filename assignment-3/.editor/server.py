"""Paragraph editor for write-up/main.tex with delta logging and live PDF rebuild.

Serves an HTML editor on 127.0.0.1:8899. Each paragraph is a text box; every save
is written to main.tex and appended to the existing .deltas log (snapshot,
unified diff, index line) in the same format the watcher used. The PDF is
recompiled two seconds after the last change.

Run: python3 .editor/server.py
"""
import difflib
import html
import sys
import uuid
import hashlib
import json
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
STEM = sys.argv[1] if len(sys.argv) > 1 else "main"
TEX = ROOT / f"{STEM}.tex"
DELTAS = ROOT / ".deltas"
SNAPSHOTS = DELTAS / "snapshots"
DIFF_LOG = DELTAS / "deltas.diff"
INDEX = DELTAS / "index.tsv"
PDF = ROOT / f"{STEM}.pdf"
PAGES = Path("/tmp/ss112-final-pages")
COMMENTS = ROOT / ".comments" / "comments.json"
PORT = 8899
SEPARATOR = "\n\n"
COMPILE_DELAY_SECONDS = 2.0

lock = threading.Lock()
state = {
    "chunks": [],
    "disk_text": "",
    "disk_mtime": 0.0,
    "sequence": 0,
    "version": 0,
    "pdf_version": 0,
    "compile_state": "idle",
    "compile_error": None,
    "compiled_at": None,
    "logged_at": None,
    "log_count": 0,
}
compile_timer = None


def read_index():
    if not INDEX.exists():
        return 0, 0
    lines = [line for line in INDEX.read_text().splitlines() if line]
    if not lines:
        return 0, 0
    return int(lines[-1].split("\t")[1]), len(lines)


def load_document():
    text = TEX.read_text()
    with lock:
        state["chunks"] = text.split(SEPARATOR)
        state["disk_text"] = text
        state["disk_mtime"] = TEX.stat().st_mtime
        state["sequence"], state["log_count"] = read_index()
    return text


def current_text():
    return SEPARATOR.join(state["chunks"])


def write_delta(previous, current):
    sequence = state["sequence"] + 1
    now = datetime.now()
    digest = hashlib.sha1(current.encode()).hexdigest()[:10]
    name = f"{sequence:04d}-{now.strftime('%H%M%S')}-{digest}.tex"
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    (SNAPSHOTS / name).write_text(current)
    diff = list(difflib.unified_diff(
        previous.splitlines(True), current.splitlines(True),
        fromfile="previous", tofile="current"))
    added = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
    with DIFF_LOG.open("a") as log:
        log.write(f"=== change at {now:%Y-%m-%d %H:%M:%S} (+{added} -{removed}) ===\n")
        log.writelines(diff)
        log.write("\n")
    with INDEX.open("a") as index:
        index.write(f"{now:%Y-%m-%d %H:%M:%S}\t{sequence}\t{digest}\t+{added}\t-{removed}\t{name}\n")
    state["sequence"] = sequence
    state["log_count"] += 1
    state["logged_at"] = f"{now:%H:%M:%S}"


def render_pages():
    # Render into a fresh folder and swap it in, so the browser never sees a half-empty page set.
    fresh = PAGES.with_name(PAGES.name + "-new")
    if fresh.exists():
        shutil.rmtree(fresh)
    fresh.mkdir(parents=True)
    subprocess.run(["pdftoppm", "-png", "-r", "240", str(PDF), str(fresh / "page")], check=False)
    if PAGES.exists():
        shutil.rmtree(PAGES)
    fresh.rename(PAGES)


def compile_pdf():
    with lock:
        if state["compile_state"] == "compiling":
            return
        state["compile_state"] = "compiling"
    outcome = None
    for attempt in range(2):
        outcome = subprocess.run(
            ["pdflatex", "-shell-escape", "-interaction=nonstopmode", "-halt-on-error",
             f"{STEM}.tex"],
            cwd=ROOT, capture_output=True, text=True)
        if outcome.returncode != 0:
            break
    success = outcome is not None and outcome.returncode == 0
    if success:
        render_pages()
    with lock:
        if success:
            state["compile_state"] = "ok"
            state["compile_error"] = None
            state["pdf_version"] += 1
            state["compiled_at"] = f"{datetime.now():%H:%M:%S}"
        else:
            state["compile_state"] = "error"
            errors = [line for line in (outcome.stdout or "").splitlines() if line.startswith("!")]
            state["compile_error"] = errors[0] if errors else "pdflatex failed"


def schedule_compile():
    global compile_timer
    if compile_timer is not None:
        compile_timer.cancel()
    compile_timer = threading.Timer(COMPILE_DELAY_SECONDS, compile_pdf)
    compile_timer.daemon = True
    compile_timer.start()


def save_chunk(index, text, original=None):
    with lock:
        # the box must still match what it was rendered from, or the edit is stale
        if original is not None and state["chunks"][index] != original:
            return {"ok": False, "error": "stale: reload the page, your box is out of date"}
        # never overwrite edits made outside the editor: reload instead
        if TEX.exists() and TEX.read_text() != state["disk_text"]:
            disk = TEX.read_text()
            state["chunks"] = disk.split(SEPARATOR)
            state["disk_text"] = disk
            state["disk_mtime"] = TEX.stat().st_mtime
            state["version"] += 1
            return {"ok": False, "error": "file changed on disk - reload the page and redo the edit"}
        if index < 0 or index >= len(state["chunks"]):
            return {"ok": False, "error": "index out of range"}
        if state["chunks"][index] == text:
            return {"ok": True, "changed": False}
        state["chunks"][index] = text
        new_text = current_text()
        previous = state["disk_text"]
        if new_text == previous:
            return {"ok": True, "changed": False}
        TEX.write_text(new_text)
        state["disk_text"] = new_text
        state["disk_mtime"] = TEX.stat().st_mtime
        state["version"] += 1
        write_delta(previous, new_text)
    schedule_compile()
    return {"ok": True, "changed": True}


def normalize():
    with lock:
        chunks = [chunk for chunk in current_text().split(SEPARATOR) if chunk.strip()]
        new_text = SEPARATOR.join(chunks)
        if new_text == state["disk_text"]:
            return {"ok": True, "changed": False}
        previous = state["disk_text"]
        state["chunks"] = chunks
        TEX.write_text(new_text)
        state["disk_text"] = new_text
        state["disk_mtime"] = TEX.stat().st_mtime
        state["version"] += 1
        write_delta(previous, new_text)
    schedule_compile()
    return {"ok": True, "changed": True}


def normalize_text(text):
    """Lowercase and flatten the characters PDF extraction and LaTeX disagree on."""
    text = text.lower().replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    return " ".join(text.split())


def plain_text(chunk):
    """The chunk read as prose, with LaTeX commands removed.

    Captions and heading titles are kept because they are the most
    distinctive text a figure, table or section chunk has.
    """
    text = re.sub(r"(?<!\\)%.*", "", chunk)
    text = re.sub(r"\\(sub)*section\*?\{([^}]*)\}", r"\2", text)
    text = re.sub(r"\\caption\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\$[^$]*\$", " ", text)
    for command in ("url", "texttt", "textit", "textbf", "emph"):
        text = re.sub(r"\\" + command + r"\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(ref|label|eqref)\{[^{}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", text)
    text = text.replace("\\#", "#").replace("\\%", "%").replace("~", " ")
    return normalize_text(text)


PAGE_MAP_CACHE = {}


def pdf_page_texts():
    """Normalized text of every PDF page."""
    out = subprocess.run(["pdftotext", "-layout", str(PDF), "-"],
                         capture_output=True, text=True).stdout
    return [normalize_text(page) for page in out.split("\f")]


def page_for_words(words, pages):
    """First page containing a run of `words`, trying shorter runs last."""
    for offset in (0, 2, 4, 6):
        for size in (8, 5, 4, 2):
            needle = " ".join(words[offset:offset + size])
            if not needle:
                continue
            for number, page in enumerate(pages, start=1):
                if needle in page:
                    return number
    return None


def chunk_pages():
    """Chunk index -> PDF page, cached until the PDF changes."""
    try:
        key = PDF.stat().st_mtime
    except FileNotFoundError:
        return {}
    if key in PAGE_MAP_CACHE:
        return PAGE_MAP_CACHE[key]
    pages = pdf_page_texts()
    mapping = {}
    for index, chunk in enumerate(state["chunks"]):
        # Table layouts leave tokens like "{@{}p{0.85in}" that never appear in
        # the PDF and would break every needle containing them.
        words = [word for word in plain_text(chunk).split()
                 if not re.search(r"[{}\[\]@\\]", word)]
        mapping[index] = page_for_words(words, pages) if words else None
    PAGE_MAP_CACHE.clear()
    PAGE_MAP_CACHE[key] = mapping
    return mapping


def locate_page(index):
    """Page number of the PDF containing the start of chunk `index`."""
    return chunk_pages().get(index)


def chunk_at_page(page_number):
    """The chunk printed on `page_number`, or the last one starting before it."""
    mapping = chunk_pages()
    candidates = [(page, index) for index, page in mapping.items()
                  if page is not None and page <= page_number]
    if not candidates:
        return None
    # Nearest page at or before the click, first chunk on that page.
    return max(candidates, key=lambda pair: (pair[0], -pair[1]))[1]


def check_external_change():
    try:
        mtime = TEX.stat().st_mtime
    except FileNotFoundError:
        return False
    with lock:
        if abs(mtime - state["disk_mtime"]) < 1e-6:
            return False
        text = TEX.read_text()
        if text == state["disk_text"]:
            state["disk_mtime"] = mtime
            return False
        state["chunks"] = text.split(SEPARATOR)
        state["disk_text"] = text
        state["disk_mtime"] = mtime
        state["version"] += 1
        return True


def snapshot():
    with lock:
        return {
            "version": state["version"],
            "pdf_version": state["pdf_version"],
            "compile_state": state["compile_state"],
            "compile_error": state["compile_error"],
            "compiled_at": state["compiled_at"],
            "logged_at": state["logged_at"],
            "sequence": state["sequence"],
            "log_count": state["log_count"],
            "chunks": state["chunks"],
        }


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>main.tex editor</title>
<style>
* { box-sizing: border-box; }
body { margin: 0; font-family: -apple-system, system-ui, sans-serif; color: #1f2328; background: #f6f8fa; height: 100vh; display: flex; flex-direction: column; }
header { display: flex; align-items: center; gap: 14px; padding: 8px 16px; background: #fff; border-bottom: 1px solid #d0d7de; font-size: 13px; }
header h1 { font-size: 14px; margin: 0 8px 0 0; }
.chip { padding: 2px 8px; border-radius: 999px; background: #eaeef2; color: #57606a; white-space: nowrap; }
.chip.ok { background: #dafbe1; color: #1a7f37; }
.chip.busy { background: #fff8c5; color: #7d4e00; }
.chip.error { background: #ffebe9; color: #cf222e; }
main { flex: 1; display: flex; min-height: 0; }
#editor { flex: 1.1; overflow-y: auto; padding: 16px; position: relative; }
#sidebar { width: 240px; flex: none; overflow-y: auto; background: #fff; border-right: 1px solid #d0d7de; padding: 6px 0; font-size: 12px; }
#sidebar a { display: block; padding: 4px 12px; color: #1f2328; text-decoration: none; cursor: pointer; border-left: 3px solid transparent; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
#sidebar a:hover { background: #f6f8fa; }
#sidebar a.active { background: #fff8c5; border-left-color: #bf8700; font-weight: 600; }
.splitter { flex: none; width: 6px; cursor: col-resize; background: #d0d7de; }
.splitter:hover, .splitter.dragging { background: #bf8700; }
#preview { flex: 1; border-left: 1px solid #d0d7de; background: #525659; display: flex; flex-direction: column; min-width: 0; position: relative; }
#pdfbar { display: flex; gap: 6px; align-items: center; padding: 4px 10px; background: #fff; border-bottom: 1px solid #d0d7de; font-size: 12px; }
#pdfbar button { border: 1px solid #d0d7de; background: #f6f8fa; border-radius: 4px; padding: 1px 9px; cursor: pointer; font-size: 13px; }
#pdfbar button:hover { background: #eaeef2; }
#pages { flex: 1; overflow: auto; padding: 10px; }
#pages .page { position: relative; width: 100%; margin: 0 auto 10px; }
#pages .page img { display: block; width: 100%; aspect-ratio: 2040 / 2640; background: #fff; box-shadow: 0 1px 5px rgba(0,0,0,.5); user-select: none; }
#pages .overlay { position: absolute; inset: 0; }
.hl { position: absolute; background: rgba(255, 213, 0, .30); border: 1px solid rgba(191, 135, 0, .85); border-radius: 2px; cursor: pointer; }
.hl:hover { background: rgba(255, 213, 0, .50); }
.hl.flash { animation: flash .8s ease 2; }
@keyframes flash { 50% { background: rgba(255, 120, 0, .55); } }
.drag { position: absolute; border: 1px dashed #bf8700; background: rgba(255, 213, 0, .22); pointer-events: none; }
#comments { position: absolute; top: 33px; right: 0; bottom: 0; width: 320px; background: #fff; border-left: 1px solid #d0d7de; overflow-y: auto; transform: translateX(102%); transition: transform .18s ease; z-index: 10; font-size: 12px; }
#comments.open { transform: none; }
#comments-tab { position: absolute; top: 50%; right: 0; transform: translateY(-50%); z-index: 11; width: 18px; height: 64px; border: 1px solid #d0d7de; border-right: 0; border-radius: 6px 0 0 6px; background: #f6f8fa; color: #57606a; cursor: pointer; font-size: 13px; padding: 0; transition: right .18s ease; }
#comments.open ~ #comments-tab { right: 320px; }
body.dark #comments-tab { background: #21262d; color: #c9d1d9; border-color: #30363d; }
#comments .empty { padding: 16px; color: #57606a; }
#comments .item { padding: 8px 10px; border-bottom: 1px solid #eaeef2; cursor: pointer; }
#comments .item:hover { background: #f6f8fa; }
#comments .meta { color: #57606a; font-size: 11px; display: flex; gap: 6px; align-items: baseline; }
#comments .meta .del { margin-left: auto; border: 0; background: none; color: #cf222e; cursor: pointer; font-size: 11px; }
#comments .quote { margin: 4px 0; padding-left: 6px; border-left: 3px solid #d0d7de; color: #57606a; font-style: italic; max-height: 54px; overflow: hidden; }
#comments .text { color: #1f2328; white-space: pre-wrap; }
#composer { position: fixed; z-index: 30; width: 290px; background: #fff; border: 1px solid #d0d7de; border-radius: 8px; box-shadow: 0 8px 28px rgba(0,0,0,.25); padding: 10px; display: none; }
#composer .hint { color: #57606a; font-size: 11px; margin-bottom: 6px; }
#composer textarea { width: 100%; height: 76px; resize: vertical; font: 12px/1.4 -apple-system, system-ui, sans-serif; border: 1px solid #d0d7de; border-radius: 4px; padding: 6px; }
#composer .row { display: flex; gap: 6px; justify-content: flex-end; margin-top: 6px; }
#composer button { border: 1px solid #d0d7de; background: #f6f8fa; border-radius: 4px; padding: 3px 12px; cursor: pointer; font-size: 12px; }
#composer button.primary { background: #1f883d; border-color: #1f883d; color: #fff; }
.box { background: #fff; border: 1px solid #d0d7de; border-radius: 6px; margin-bottom: 10px; overflow: hidden; }
.box.dirty { border-color: #bf8700; box-shadow: 0 0 0 2px #fff8c5; }
.box-head { display: flex; gap: 10px; align-items: center; padding: 4px 10px; background: #f6f8fa; border-bottom: 1px solid #eaeef2; font-size: 11px; color: #57606a; }
.box-head .kind { font-weight: 600; color: #1f2328; }
.box-head .status { margin-left: auto; }
.box textarea { width: 100%; border: 0; padding: 10px 12px; font: 14px/1.6 Charter, Georgia, 'Times New Roman', serif; resize: vertical; display: block; background: #fff; outline: none; }
.box textarea:focus { background: #fffdf5; }
#editor:has(.box:focus-within) .box { opacity: 0.3; transition: opacity .15s ease; }
#editor:has(.box:focus-within) .box:focus-within { opacity: 1; }
body.dark { background: #0d1117; color: #c9d1d9; }
body.dark header, body.dark #sidebar, body.dark #pdfbar, body.dark .box, body.dark #comments, body.dark #composer { background: #161b22; color: #c9d1d9; border-color: #30363d; }
body.dark .box-head { background: #21262d; border-color: #30363d; color: #8b949e; }
body.dark .box textarea { background: #0d1117; color: #c9d1d9; }
body.dark .box textarea:focus { background: #161b22; }
body.dark #sidebar a { color: #c9d1d9; }
body.dark #sidebar a:hover { background: #21262d; }
body.dark #sidebar a.active { background: #3d2f00; border-left-color: #d29922; }
body.dark .chip { background: #21262d; color: #8b949e; }
body.dark .chip.ok { background: #1a3a24; color: #7ee787; }
body.dark .chip.busy { background: #3d2f00; color: #e3b341; }
body.dark .chip.error { background: #3d1418; color: #ff7b72; }
body.dark #pdfbar button, body.dark #normalize, body.dark #theme { background: #21262d; color: #c9d1d9; border-color: #30363d; }
body.dark #pdfbar button:hover, body.dark #normalize:hover, body.dark #theme:hover { background: #30363d; }
body.dark .splitter { background: #30363d; }
body.dark #preview { background: #010409; }
body.dark #comments .item { border-color: #30363d; }
body.dark #comments .item:hover { background: #21262d; }
body.dark #comments .quote { border-left-color: #30363d; color: #8b949e; }
body.dark #composer textarea { background: #0d1117; color: #c9d1d9; border-color: #30363d; }
body.dark #composer button { background: #21262d; color: #c9d1d9; border-color: #30363d; }
body.dark #composer button.primary { background: #238636; border-color: #238636; color: #fff; }
#theme { border: 1px solid #d0d7de; background: #f6f8fa; border-radius: 4px; padding: 2px 10px; cursor: pointer; font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1>main.tex</h1>
  <span class="chip" id="version">v0</span>
  <span class="chip" id="log">0 snapshots</span>
  <span class="chip" id="saved">saved -</span>
  <span class="chip" id="compile">compile -</span>
  <button id="theme" style="margin-left:auto">dark</button>
  <button id="normalize" title="split paragraphs on blank lines and drop empty blocks" style="border:1px solid #d0d7de;background:#f6f8fa;border-radius:4px;padding:2px 10px;cursor:pointer;font-size:12px">clean up</button>
</header>
<main>
  <nav id="sidebar"></nav>
  <div id="split1" class="splitter"></div>
  <div id="editor"></div>
  <div id="split2" class="splitter"></div>
  <div id="preview"><div id="pdfbar"><button id="zoom-out">−</button><span id="zoom-label">100%</span><button id="zoom-in">+</button><button id="zoom-fit">fit</button><button id="toggle-comments" style="margin-left:auto">comments</button></div><div id="pages"></div><div id="comments"></div><button id="comments-tab" title="show/hide comments">&#8249;</button></div>
<div id="composer"><div class="hint" id="composer-hint"></div><textarea id="composer-text" placeholder="Leave a comment on this highlight…"></textarea><div class="row"><button id="composer-cancel">Cancel</button><button id="composer-save" class="primary">Save</button></div></div>
</main>
<script>
const editor = document.getElementById('editor');
const boxes = [];
let serverVersion = null;
let pdfVersion = null;
let sendTimers = [];

function kindOf(text) {
  const head = text.trimStart().split('\\n')[0].replace(/^\\\\+/, '');
  if (head.startsWith('subsection')) return 'sub: ' + head.replace(/^subsection/, '').replace(/[{}*]/g, '');
  if (head.startsWith('section')) return 'sec: ' + head.replace(/^section/, '').replace(/[{}*]/g, '');
  if (head.startsWith('begin{figure}')) return 'figure';
  if (head.startsWith('begin{table}')) return 'table';
  if (head.startsWith('begin{equation}')) return 'equation';
  if (head.startsWith('documentclass') || head.startsWith('usepackage')) return 'preamble';
  return 'paragraph';
}

let scrollRestored = false;

function isPlumbing(text) {
  if (text.includes('caption{')) return false;
  const head = text.trimStart();
  if (head.startsWith('\\\\section') || head.startsWith('\\\\subsection') || head.startsWith('\\\\subsubsection')) return false;
  const lines = text.split('\\n').map(line => line.trim()).filter(Boolean);
  // a line is code only if it is nothing but LaTeX commands
  const bareCommand = line => /^(\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?\s*)+$/.test(line);
  const allCode = lines.every(line => line.startsWith('%') || bareCommand(line));
  let stripped = text.replace(/(^|[^\\\\])%.*/g, '$1');
  let previous;
  do {
    previous = stripped;
    stripped = stripped.replace(/\\\\[a-zA-Z]+\\*?(\\[[^\\]]*\\])?(\\{[^{}]*\\})?/g, ' ');
  } while (stripped !== previous);
  const proseWords = stripped.replace(/[{}\\[\\]$&]/g, ' ')
    .split(/\\s+/).filter(word => /[A-Za-z]/.test(word)).length;
  return allCode || proseWords < 8;
}

function render(chunks) {
  const keepScroll = editor.scrollTop;
  editor.innerHTML = '';
  boxes.length = 0;
  chunks.forEach((text, index) => {
    if (isPlumbing(text)) return;
    const box = document.createElement('div');
    box.className = 'box';
    const head = document.createElement('div');
    head.className = 'box-head';
    const lines = text.split('\\n').length;
    head.innerHTML = `<span class="kind">${kindOf(text)}</span><span>#${index}</span><span>${text.length} chars</span><span class="status">saved</span>`;
    const area = document.createElement('textarea');
    area.id = 'chunk-' + index;
    area.name = area.id;
    area.value = text;
    area.rows = Math.min(30, Math.max(2, lines));
    box.append(head, area);
    editor.append(box);
    boxes[index] = {box, area, status: head.querySelector('.status'), index, text};
    const draft = localStorage.getItem('draft-' + index);
    if (draft !== null) {
      try {
        const saved = JSON.parse(draft);
        if (saved.base === text) {            // the chunk is unchanged since the draft: restore it
          area.value = saved.value;
          box.classList.add('dirty');
          boxes[index].status.textContent = 'draft restored';
        } else {
          localStorage.removeItem('draft-' + index);   // stale draft: the file moved on
        }
      } catch (e) { localStorage.removeItem('draft-' + index); }
    }
    area.addEventListener('input', () => onInput(index));
    area.addEventListener('blur', () => onInput(index, true));
    area.addEventListener('dblclick', () => area.blur());
    area.addEventListener('focus', () => { area.rows = Math.min(30, Math.max(2, area.value.split('\\n').length)); if (suppressLocate) { suppressLocate = false; } else { locateParagraph(index); } });
    area.style.height = 'auto';
    area.style.height = area.scrollHeight + 'px';
  });
  buildSidebar();
  if (!scrollRestored) {
    scrollRestored = true;
    editor.scrollTop = Number(localStorage.getItem('editorScroll') || 0);
  } else {
    editor.scrollTop = keepScroll;
  }
}

function buildSidebar() {
  const nav = document.getElementById('sidebar');
  nav.innerHTML = '';
  boxes.forEach((entry, i) => {
    entry.text.split('\\n').forEach(line => {
      const head = line.trim().replace(/^\\\\+/, '');
      if (!(head.startsWith('subsection') || head.startsWith('section'))) return;
      let name = head.replace(/[{}*]/g, '').replace(/\\\\#/g, '#');
      name = name.startsWith('subsection') ? name.slice('subsection'.length) : name.slice('section'.length);
      name = name.trim();
      if (name.startsWith('\\\\')) name = 'Title';
      const link = document.createElement('a');
      link.textContent = name || 'section';
      link.dataset.index = i;
      link.addEventListener('click', () => entry.box.scrollIntoView({behavior: 'smooth', block: 'center'}));
      nav.append(link);
    });
  });
}

let scrollTimer;

function onScroll() {
  clearTimeout(scrollTimer);
  scrollTimer = setTimeout(() => {
    localStorage.setItem('editorScroll', editor.scrollTop);
    let active = null;
    boxes.forEach((entry, i) => { if (entry.box.offsetTop - 30 <= editor.scrollTop) active = i; });
    document.querySelectorAll('#sidebar a').forEach(link => link.classList.toggle('active', Number(link.dataset.index) === active));
  }, 120);
}

editor.addEventListener('scroll', onScroll);
window.addEventListener('beforeunload', () => localStorage.setItem('editorScroll', editor.scrollTop));

function makeSplitter(splitterId, leftId, key, min, max) {
  const splitter = document.getElementById(splitterId);
  const left = document.getElementById(leftId);
  const saved = localStorage.getItem(key);
  if (saved) { left.style.flex = 'none'; left.style.width = saved + 'px'; }
  splitter.addEventListener('mousedown', event => {
    event.preventDefault();
    splitter.classList.add('dragging');
    const startX = event.clientX;
    const startWidth = left.getBoundingClientRect().width;
    function move(e) {
      const width = Math.min(max, Math.max(min, startWidth + e.clientX - startX));
      left.style.flex = 'none';
      left.style.width = width + 'px';
    }
    function up() {
      localStorage.setItem(key, Math.round(left.getBoundingClientRect().width));
      splitter.classList.remove('dragging');
      document.removeEventListener('mousemove', move);
      document.removeEventListener('mouseup', up);
      document.body.style.userSelect = '';
    }
    document.body.style.userSelect = 'none';
    document.addEventListener('mousemove', move);
    document.addEventListener('mouseup', up);
  });
}

makeSplitter('split1', 'sidebar', 'sidebarWidth', 120, 400);
makeSplitter('split2', 'editor', 'editorWidth', 300, 1600);

function onInput(index, immediate) {
  const entry = boxes[index];
  localStorage.setItem('draft-' + index, JSON.stringify({base: entry.text, value: entry.area.value}));   // survives a wipe or reload
  entry.box.classList.add('dirty');
  entry.status.textContent = 'editing…';
  clearTimeout(sendTimers[index]);
  sendTimers[index] = setTimeout(() => send(index), immediate ? 0 : 500);
}

async function send(index) {
  const entry = boxes[index];
  entry.status.textContent = 'saving…';
  const res = await fetch('/api/chunk', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({index, text: entry.area.value, original: entry.text})});
  const data = await res.json();
  if (!data.ok) { entry.status.textContent = 'stale - reload'; return; }
  entry.text = entry.area.value;
  localStorage.removeItem('draft-' + index);
  entry.box.classList.remove('dirty');
  entry.status.textContent = data.changed ? 'saved ' + new Date().toLocaleTimeString() : 'unchanged';
}

const pagesEl = document.getElementById('pages');
let pdfScrollTimer;

pagesEl.addEventListener('scroll', () => {
  clearTimeout(pdfScrollTimer);
  pdfScrollTimer = setTimeout(() => localStorage.setItem('pdfScroll', pagesEl.scrollTop), 150);
});

let zoom = Number(localStorage.getItem('pdfZoom') || 1);

function applyZoom() {
  zoom = Math.min(3, Math.max(0.4, zoom));
  document.querySelectorAll('#pages .page').forEach(page => { page.style.width = (zoom * 100) + '%'; });
  document.getElementById('zoom-label').textContent = Math.round(zoom * 100) + '%';
  localStorage.setItem('pdfZoom', zoom);
}

document.getElementById('zoom-in').addEventListener('click', () => { zoom *= 1.25; applyZoom(); });
document.getElementById('zoom-out').addEventListener('click', () => { zoom /= 1.25; applyZoom(); });
document.getElementById('zoom-fit').addEventListener('click', () => { zoom = 1; applyZoom(); });

function loadWithRetry(img, url, attempt = 0) {
  img.onerror = () => {
    if (attempt >= 3) return;
    setTimeout(() => loadWithRetry(img, url, attempt + 1), 800 * (attempt + 1));
  };
  img.src = url + (attempt ? '&r=' + attempt : '');
}

async function loadPages(version) {
  const keep = pagesEl.scrollTop || Number(localStorage.getItem('pdfScroll') || 0);
  const res = await fetch('/api/pages');
  const data = await res.json();
  pagesEl.innerHTML = '';
  data.pages.forEach((name, index) => {
    const page = document.createElement('div');
    page.className = 'page';
    page.dataset.page = String(index + 1);
    const img = document.createElement('img');
    img.loading = 'lazy';
    loadWithRetry(img, '/api/page/' + name + '?v=' + version);
    const overlay = document.createElement('div');
    overlay.className = 'overlay';
    page.append(img, overlay);
    pagesEl.append(page);
  });
  applyZoom();
  renderHighlights();
  pagesEl.scrollTop = keep;
}

let suppressLocate = false;

function revealChunkAtPage(pageNumber) {
  fetch('/api/chunk-at-page?page=' + pageNumber)
    .then(res => res.json())
    .then(data => {
      if (data.index === null) return;
      const entry = boxes[data.index];
      if (!entry) return;
      entry.box.scrollIntoView({behavior: 'smooth', block: 'center'});
      suppressLocate = true;
      entry.area.focus({preventScroll: true});
    })
    .catch(() => {});
}

function locateParagraph(index) {
  fetch('/api/locate?index=' + index)
    .then(res => res.json())
    .then(data => {
      if (!data.page) return;
      const page = pagesEl.querySelector('.page[data-page="' + data.page + '"]');
      if (!page) return;
      const offset = page.getBoundingClientRect().top - pagesEl.getBoundingClientRect().top;
      pagesEl.scrollTo({top: pagesEl.scrollTop + offset - 8, behavior: 'smooth'});
    })
    .catch(() => {});
}

document.getElementById('normalize').addEventListener('click', async () => {
  const res = await fetch('/api/normalize', {method: 'POST'});
  const data = await res.json();
  if (data.changed) location.reload();
});

let pendingChunks = null;

document.addEventListener('focusout', event => {
  if (!pendingChunks || event.target.tagName !== 'TEXTAREA') return;
  setTimeout(() => {
    if (document.activeElement && document.activeElement.tagName === 'TEXTAREA') return;
    render(pendingChunks);
    pendingChunks = null;
  }, 0);
});

async function poll() {
  try {
    await pollOnce();
  } catch (error) {
    // The server may be restarting; keep polling instead of dying here.
  }
  setTimeout(poll, 1500);
}

async function pollOnce() {
  const res = await fetch('/api/state');
  if (!res.ok) throw new Error('HTTP ' + res.status);
  const data = await res.json();
  document.getElementById('version').textContent = 'v' + data.version;
  document.getElementById('log').textContent = data.log_count + ' snapshots';
  document.getElementById('saved').textContent = 'saved ' + (data.logged_at || '-');
  const chip = document.getElementById('compile');
  chip.className = 'chip ' + (data.compile_state === 'ok' ? 'ok' : data.compile_state === 'error' ? 'error' : data.compile_state === 'compiling' ? 'busy' : '');
  chip.textContent = data.compile_state === 'ok' ? 'pdf ' + data.compiled_at
    : data.compile_state === 'compiling' ? 'compiling…'
    : data.compile_state === 'error' ? 'compile error: ' + (data.compile_error || '')
    : 'compile pending';
  if (pdfVersion === null) {
    pdfVersion = data.pdf_version;
    loadPages(pdfVersion);
  } else if (data.pdf_version !== pdfVersion) {
    pdfVersion = data.pdf_version;
    loadPages(pdfVersion).then(() => {
      const area = document.activeElement;
      if (area && area.id && area.id.startsWith('chunk-')) locateParagraph(Number(area.id.slice(6)));
    });
  }
  if (serverVersion === null) {
    serverVersion = data.version;
    render(data.chunks);
  } else if (data.version !== serverVersion) {
    serverVersion = data.version;
    const focused = document.activeElement && document.activeElement.tagName === 'TEXTAREA';
    if (focused) pendingChunks = data.chunks; else render(data.chunks);
  }
}


const commentsEl = document.getElementById('comments');
const composer = document.getElementById('composer');
let comments = [];
let pendingComment = null;

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
}

async function loadComments() {
  try {
    const res = await fetch('/api/comments');
    const data = await res.json();
    comments = data.comments || [];
    renderComments();
    renderHighlights();
  } catch (error) {}
}

function renderComments() {
  commentsEl.innerHTML = '';
  if (!comments.length) {
    commentsEl.innerHTML = '<div class="empty">No comments yet. Drag a box on a page to add one.</div>';
    return;
  }
  comments.forEach(item => {
    const el = document.createElement('div');
    el.className = 'item';
    el.dataset.id = item.id;
    el.innerHTML = '<div class="meta"><span>p.' + item.page + '</span><span>' + escapeHtml(item.created || '') + '</span>'
      + '<button class="del" title="delete">delete</button></div>'
      + (item.quote ? '<div class="quote">' + escapeHtml(item.quote) + '</div>' : '')
      + '<div class="text">' + escapeHtml(item.comment) + '</div>';
    el.addEventListener('click', event => {
      if (event.target.classList.contains('del')) return;
      focusHighlight(item.id);
    });
    el.querySelector('.del').addEventListener('click', async event => {
      event.stopPropagation();
      const res = await fetch('/api/comments/' + item.id, {method: 'DELETE'});
      const data = await res.json();
      comments = data.comments || [];
      renderComments();
      renderHighlights();
    });
    commentsEl.append(el);
  });
}

function renderHighlights() {
  document.querySelectorAll('#pages .page').forEach(page => {
    const overlay = page.querySelector('.overlay');
    if (!overlay) return;
    overlay.querySelectorAll('.hl').forEach(el => el.remove());
    const pageNumber = Number(page.dataset.page);
    comments.filter(item => item.page === pageNumber).forEach(item => {
      const hl = document.createElement('div');
      hl.className = 'hl';
      hl.dataset.id = item.id;
      hl.title = item.comment;
      hl.style.left = (item.rect.x * 100) + '%';
      hl.style.top = (item.rect.y * 100) + '%';
      hl.style.width = (item.rect.w * 100) + '%';
      hl.style.height = (item.rect.h * 100) + '%';
      hl.addEventListener('click', () => { commentsEl.classList.add('open'); focusComment(item.id); });
      overlay.append(hl);
    });
  });
}

function focusComment(id) {
  const el = commentsEl.querySelector('.item[data-id="' + id + '"]');
  if (!el) return;
  el.scrollIntoView({block: 'center'});
  el.style.background = '#fff8c5';
  setTimeout(() => { el.style.background = ''; }, 1200);
}

function focusHighlight(id) {
  const hl = document.querySelector('.hl[data-id="' + id + '"]');
  if (!hl) return;
  hl.scrollIntoView({block: 'center'});
  hl.classList.add('flash');
  setTimeout(() => hl.classList.remove('flash'), 1600);
}

const commentsTab = document.getElementById('comments-tab');
function syncCommentsTab() {
  commentsTab.innerHTML = commentsEl.classList.contains('open') ? '&#8250;' : '&#8249;';
}
commentsTab.addEventListener('click', () => { commentsEl.classList.toggle('open'); syncCommentsTab(); });
document.getElementById('toggle-comments').addEventListener('click', () => { commentsEl.classList.toggle('open'); syncCommentsTab(); });

let dragState = null;

pagesEl.addEventListener('mousedown', event => {
  const overlay = event.target.closest('.overlay');
  if (!overlay || event.button !== 0 || event.target.closest('.hl')) return;
  const page = overlay.closest('.page');
  const box = page.getBoundingClientRect();
  const el = document.createElement('div');
  el.className = 'drag';
  overlay.append(el);
  dragState = {page, box, startX: event.clientX - box.left, startY: event.clientY - box.top, el};
  event.preventDefault();
});

document.addEventListener('mousemove', event => {
  if (!dragState) return;
  const {box, startX, startY, el} = dragState;
  const x = Math.max(0, Math.min(box.width, event.clientX - box.left));
  const y = Math.max(0, Math.min(box.height, event.clientY - box.top));
  el.style.left = Math.min(x, startX) + 'px';
  el.style.top = Math.min(y, startY) + 'px';
  el.style.width = Math.abs(x - startX) + 'px';
  el.style.height = Math.abs(y - startY) + 'px';
});

document.addEventListener('mouseup', event => {
  if (!dragState) return;
  const {page, box, startX, startY, el} = dragState;
  const x = Math.max(0, Math.min(box.width, event.clientX - box.left));
  const y = Math.max(0, Math.min(box.height, event.clientY - box.top));
  el.remove();
  dragState = null;
  const rect = {x: Math.min(x, startX) / box.width, y: Math.min(y, startY) / box.height,
                w: Math.abs(x - startX) / box.width, h: Math.abs(y - startY) / box.height};
  if (rect.w < 0.01 || rect.h < 0.005) {
    revealChunkAtPage(Number(page.dataset.page));
    return;
  }
  pendingComment = {page: Number(page.dataset.page), rect};
  document.getElementById('composer-hint').textContent = 'Page ' + pendingComment.page + ' · drag a comment for this highlight';
  document.getElementById('composer-text').value = '';
  composer.style.display = 'block';
  composer.style.left = Math.min(window.innerWidth - 302, event.clientX + 12) + 'px';
  composer.style.top = Math.min(window.innerHeight - 200, event.clientY + 12) + 'px';
  document.getElementById('composer-text').focus();
});

document.getElementById('composer-cancel').addEventListener('click', () => {
  composer.style.display = 'none';
  pendingComment = null;
});

document.getElementById('composer-text').addEventListener('keydown', event => {
  if (event.key !== 'Enter' || event.shiftKey) return;
  event.preventDefault();
  document.getElementById('composer-save').click();
});

document.getElementById('composer-save').addEventListener('click', async () => {
  const comment = document.getElementById('composer-text').value.trim();
  if (!pendingComment || !comment) return;
  const res = await fetch('/api/comments', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({page: pendingComment.page, rect: pendingComment.rect, comment})});
  const data = await res.json();
  if (!data.ok) return;
  comments.push(data.comment);
  composer.style.display = 'none';
  pendingComment = null;
  renderComments();
  renderHighlights();
  syncCommentsTab();
});

const themeButton = document.getElementById('theme');

function applyTheme(dark) {
  document.body.classList.toggle('dark', dark);
  themeButton.textContent = dark ? 'light' : 'dark';
  localStorage.setItem('theme', dark ? 'dark' : 'light');
}

applyTheme(localStorage.getItem('theme') === 'dark');
themeButton.addEventListener('click', () => applyTheme(!document.body.classList.contains('dark')));

document.addEventListener('keydown', event => {
  if (event.key !== 'Escape') return;
  if (composer.style.display !== 'none') {
    composer.style.display = 'none';
    pendingComment = null;
    event.preventDefault();
    return;
  }
  commentsEl.classList.remove('open');
});

loadComments();

poll();
</script>
</body>
</html>
"""


WORD_CACHE = {}


def load_comments():
    if not COMMENTS.exists():
        return []
    return json.loads(COMMENTS.read_text())


def save_comments(items):
    COMMENTS.parent.mkdir(parents=True, exist_ok=True)
    COMMENTS.write_text(json.dumps(items, indent=1, ensure_ascii=False))


def page_words(page_number):
    """Word boxes for one PDF page, in points, from pdftotext -bbox."""
    try:
        mtime = PDF.stat().st_mtime
    except FileNotFoundError:
        return 612.0, 792.0, []
    key = (page_number, mtime)
    if key in WORD_CACHE:
        return WORD_CACHE[key]
    out = subprocess.run(
        ["pdftotext", "-bbox", "-f", str(page_number), "-l", str(page_number), str(PDF), "-"],
        capture_output=True, text=True).stdout
    page = re.search(r'<page width="([\d.]+)" height="([\d.]+)">', out)
    width, height = (float(page.group(1)), float(page.group(2))) if page else (612.0, 792.0)
    words = []
    for word in re.finditer(
            r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>', out):
        x0, y0, x1, y1, text = word.groups()
        words.append((float(x0), float(y0), float(x1), float(y1), html.unescape(text)))
    WORD_CACHE[key] = (width, height, words)
    return WORD_CACHE[key]


def quote_in_rect(page_number, rect):
    width, height, words = page_words(page_number)
    x0, y0 = rect["x"] * width, rect["y"] * height
    x1, y1 = (rect["x"] + rect["w"]) * width, (rect["y"] + rect["h"]) * height
    picked = []
    for xmin, ymin, xmax, ymax, text in words:
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            picked.append(text)
    return " ".join(picked)[:600]


def add_comment(payload):
    page_number = max(1, int(payload.get("page", 1)))
    rect = {key: min(1.0, max(0.0, float(payload["rect"][key]))) for key in ("x", "y", "w", "h")}
    comment = str(payload.get("comment", "")).strip()
    if not comment:
        return {"ok": False, "error": "empty comment"}, 400
    item = {
        "id": uuid.uuid4().hex[:8],
        "page": page_number,
        "rect": rect,
        "quote": quote_in_rect(page_number, rect),
        "comment": comment,
        "created": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
    }
    with lock:
        items = load_comments()
        items.append(item)
        save_comments(items)
    return {"ok": True, "comment": item}, 200


def delete_comment(comment_id):
    with lock:
        items = [item for item in load_comments() if item["id"] != comment_id]
        save_comments(items)
    return {"ok": True, "comments": items}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/state":
            if check_external_change():
                schedule_compile()
            self.send_json(snapshot())
            return
        if path == "/api/comments":
            self.send_json({"comments": load_comments()})
            return
        if path == "/api/chunk-at-page":
            query = parse_qs(urlparse(self.path).query)
            try:
                page_number = int(query.get("page", ["0"])[0])
            except ValueError:
                page_number = 0
            self.send_json({"index": chunk_at_page(page_number)})
            return
        if path == "/api/locate":
            query = parse_qs(urlparse(self.path).query)
            try:
                index = int(query.get("index", ["-1"])[0])
            except ValueError:
                index = -1
            self.send_json({"page": locate_page(index)})
            return
        if path == "/api/pages":
            names = sorted(item.name for item in PAGES.glob("*.png")) if PAGES.exists() else []
            self.send_json({"pages": names})
            return
        if path.startswith("/api/page/"):
            name = path[len("/api/page/"):]
            file = PAGES / name
            if "/" in name or not file.exists():
                self.send_json({"ok": False, "error": "no such page"}, 404)
                return
            data = file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/api/pdf":
            try:
                data = PDF.read_bytes()
            except FileNotFoundError:
                self.send_json({"ok": False, "error": "no pdf yet"}, 404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_json({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/normalize":
            self.send_json(normalize())
            return
        if path == "/api/comments":
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            result, status = add_comment(payload)
            self.send_json(result, status)
            return
        if path != "/api/chunk":
            self.send_json({"ok": False, "error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        self.send_json(save_chunk(int(payload["index"]), str(payload["text"]), payload.get("original")))


    def do_DELETE(self):
        path = self.path.split("?")[0]
        prefix = "/api/comments/"
        if path.startswith(prefix):
            self.send_json(delete_comment(path[len(prefix):]))
            return
        self.send_json({"ok": False, "error": "not found"}, 404)


def main():
    load_document()
    if PDF.exists():
        render_pages()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"editor on http://127.0.0.1:{PORT}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
