"""Flask web UI and API for the Simple RAG project.  Run:  python app.py"""
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from rag import RAG, SUPPORTED_EXTENSIONS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

_rag = None
_rag_lock = threading.Lock()


def get_rag() -> RAG:
    global _rag
    with _rag_lock:
        if _rag is None:
            _rag = RAG(allow_empty=True)
        return _rag


def _resolve_doc_path(docs_dir: Path, filename: str) -> Path | None:
    safe_name = secure_filename(filename or "")
    if not safe_name or Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        return None
    base = docs_dir.resolve()
    target = (base / safe_name).resolve()
    if target.parent != base:
        return None
    return target


PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>Simple RAG | Document Q&amp;A</title>
  <style>
    :root {
      --bg-light: #f8fafc;
      --surface-light: #ffffff;
      --surface-muted-light: #f1f5f9;
      --text-light: #0f172a;
      --text-muted-light: #475569;
      --border-light: #cbd5e1;
      --accent-light: #1d4ed8;
      --accent-text-light: #ffffff;
      --danger-light: #b91c1c;
      --danger-bg-light: #fef2f2;

      --bg-dark: #0f172a;
      --surface-dark: #1e293b;
      --surface-muted-dark: #0b1220;
      --text-dark: #f1f5f9;
      --text-muted-dark: #94a3b8;
      --border-dark: #334155;
      --accent-dark: #60a5fa;
      --accent-text-dark: #0b1220;
      --danger-dark: #fca5a5;
      --danger-bg-dark: #450a0a;

      --bg: var(--bg-light);
      --surface: var(--surface-light);
      --surface-muted: var(--surface-muted-light);
      --text: var(--text-light);
      --text-muted: var(--text-muted-light);
      --border: var(--border-light);
      --accent: var(--accent-light);
      --accent-text: var(--accent-text-light);
      --danger: var(--danger-light);
      --danger-bg: var(--danger-bg-light);

      color-scheme: light dark;
      accent-color: var(--accent);
    }

    @media (prefers-color-scheme: dark) {
      :root {
        --bg: var(--bg-dark);
        --surface: var(--surface-dark);
        --surface-muted: var(--surface-muted-dark);
        --text: var(--text-dark);
        --text-muted: var(--text-muted-dark);
        --border: var(--border-dark);
        --accent: var(--accent-dark);
        --accent-text: var(--accent-text-dark);
        --danger: var(--danger-dark);
        --danger-bg: var(--danger-bg-dark);
      }
    }

    @supports (color: light-dark(white, black)) {
      :root {
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --surface: light-dark(var(--surface-light), var(--surface-dark));
        --surface-muted: light-dark(var(--surface-muted-light), var(--surface-muted-dark));
        --text: light-dark(var(--text-light), var(--text-dark));
        --text-muted: light-dark(var(--text-muted-light), var(--text-muted-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --accent: light-dark(var(--accent-light), var(--accent-dark));
        --accent-text: light-dark(var(--accent-text-light), var(--accent-text-dark));
        --danger: light-dark(var(--danger-light), var(--danger-dark));
        --danger-bg: light-dark(var(--danger-bg-light), var(--danger-bg-dark));
      }
    }

    *, *::before, *::after { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      line-height: 1.5;
      background: var(--bg);
      color: var(--text);
    }

    .visually-hidden:where(:not(:focus-within, :active)) {
      position: absolute !important;
      clip-path: inset(50%) !important;
      overflow: hidden !important;
      width: 1px !important;
      height: 1px !important;
      margin: -1px !important;
      padding: 0 !important;
      border: 0 !important;
      white-space: nowrap !important;
    }

    .skip-link:focus {
      position: fixed;
      top: 0.75rem;
      left: 0.75rem;
      z-index: 100;
      padding: 0.625rem 1rem;
      border-radius: 0.5rem;
      background: var(--accent);
      color: var(--accent-text);
      font-weight: 600;
      text-decoration: none;
    }

    :where(a:any-link, button, input, textarea, summary):focus-visible {
      outline: 3px solid var(--accent);
      outline-offset: 2px;
    }

    .shell {
      max-width: 1040px;
      margin: 0 auto;
      padding: 1.5rem 1rem 3rem;
    }

    header {
      margin-block-end: 1.5rem;
      border-bottom: 1px solid var(--border);
      padding-block-end: 1rem;
    }

    header h1 {
      margin: 0 0 0.25rem;
      font-size: 1.75rem;
    }

    .sub {
      margin: 0;
      color: var(--text-muted);
    }

    .layout {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 310px;
      gap: 1.5rem;
      align-items: start;
    }

    @media (max-width: 820px) {
      .layout { grid-template-columns: 1fr; }
    }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0.75rem;
      padding: 1.25rem;
    }

    .field {
      display: flex;
      flex-direction: column;
      gap: 0.375rem;
      margin-block-end: 0.75rem;
    }

    label {
      font-weight: 600;
    }

    .hint {
      font-size: 0.875rem;
      color: var(--text-muted);
    }

    textarea, input[type="file"] {
      font: inherit;
      font-size: max(1rem, 1em);
      color: var(--text);
      background: var(--surface-muted);
      border: 1px solid var(--border);
      border-radius: 0.5rem;
      padding: 0.75rem;
      width: 100%;
    }

    textarea {
      min-height: 5.5rem;
      resize: vertical;
    }

    textarea:user-invalid, input:user-invalid, [aria-invalid="true"] {
      border-color: var(--danger);
    }

    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      align-items: center;
    }

    button {
      font: inherit;
      min-height: 44px;
      padding: 0.625rem 1rem;
      border-radius: 0.5rem;
      border: 1px solid transparent;
      cursor: pointer;
      font-weight: 600;
    }

    button.primary {
      background: var(--accent);
      color: var(--accent-text);
    }

    button.secondary {
      background: var(--surface-muted);
      color: var(--text);
      border-color: var(--border);
    }

    button.danger-btn {
      background: transparent;
      color: var(--danger);
      border-color: var(--border);
      min-height: 36px;
      padding: 0.25rem 0.625rem;
      font-size: 0.875rem;
    }

    button:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }

    .status-region {
      min-height: 1.5rem;
      margin-block-start: 0.75rem;
      font-size: 0.925rem;
      color: var(--text-muted);
    }

    .alert {
      margin-block-start: 0.75rem;
      padding: 0.75rem 1rem;
      border-radius: 0.5rem;
      border: 1px solid var(--danger);
      background: var(--danger-bg);
      color: var(--danger);
    }

    .history {
      display: flex;
      flex-direction: column;
      gap: 1rem;
      margin-block-start: 1.25rem;
    }

    .qa-item {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0.75rem;
      padding: 1rem 1.25rem;
    }

    .qa-question {
      font-weight: 600;
      margin-block-end: 0.5rem;
    }

    .qa-answer {
      white-space: pre-wrap;
      margin-block-end: 0.75rem;
    }

    details.sources summary {
      cursor: pointer;
      font-size: 0.9rem;
      color: var(--text-muted);
      font-weight: 600;
      padding-block: 0.25rem;
    }

    .src {
      font-size: 0.875rem;
      color: var(--text-muted);
      margin-block-start: 0.625rem;
      border-inline-start: 3px solid var(--accent);
      padding-inline-start: 0.75rem;
      white-space: pre-wrap;
    }

    .src strong {
      color: var(--text);
    }

    aside h2 {
      margin-top: 0;
      font-size: 1.125rem;
    }

    .doc-list {
      list-style: none;
      padding: 0;
      margin: 0.75rem 0 1rem;
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
    }

    .doc-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.5rem;
      padding: 0.5rem 0.625rem;
      background: var(--surface-muted);
      border: 1px solid var(--border);
      border-radius: 0.5rem;
      font-size: 0.9rem;
    }

    .doc-meta {
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .doc-name {
      display: block;
      font-weight: 600;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .doc-sub {
      color: var(--text-muted);
      font-size: 0.8rem;
    }

    .divider {
      border: 0;
      border-top: 1px solid var(--border);
      margin: 1rem 0;
    }
  </style>
</head>
<body>
  <div class="shell">
    <a href="#q" class="skip-link visually-hidden">Skip to question input</a>
    <header>
      <h1>Simple RAG</h1>
      <p class="sub">Ask questions grounded in your indexed documents (.pdf, .txt, .md).</p>
    </header>

    <div class="layout">
      <main id="main-content">
        <section class="card" aria-labelledby="ask-heading">
          <h2 id="ask-heading" class="visually-hidden">Ask a question</h2>
          <form id="ask-form" aria-labelledby="ask-heading" novalidate>
            <div class="field">
              <label for="q">Question</label>
              <span id="q-hint" class="hint">Press Enter to submit, or Shift+Enter for a new line.</span>
              <textarea id="q" name="question" required aria-describedby="q-hint" placeholder="e.g. What is a list in Python?"></textarea>
            </div>
            <div class="actions">
              <button type="submit" id="go" class="primary">Ask</button>
              <button type="button" id="clear-btn" class="secondary">Clear history</button>
            </div>
          </form>
          <div id="status-msg" class="status-region" role="status" aria-live="polite"></div>
          <div id="error-msg" class="alert" role="alert" hidden></div>
        </section>

        <div id="history" class="history" aria-label="Conversation history"></div>
      </main>

      <aside class="card" aria-labelledby="docs-heading">
        <h2 id="docs-heading">Documents</h2>
        <p id="index-summary" class="hint">Loading index...</p>
        <ul id="doc-list" class="doc-list"></ul>
        <div class="actions">
          <button type="button" id="reindex-btn" class="secondary">Reindex folder</button>
        </div>

        <hr class="divider">

        <form id="upload-form" aria-labelledby="upload-heading" novalidate>
          <h3 id="upload-heading" style="margin:0 0 0.5rem;font-size:1rem">Add a document</h3>
          <div class="field">
            <label for="doc-file">Choose .pdf, .txt, or .md file</label>
            <input type="file" id="doc-file" name="file" accept=".pdf,.txt,.md" required>
          </div>
          <button type="submit" id="upload-btn" class="primary">Upload &amp; Index</button>
        </form>
      </aside>
    </div>
  </div>

  <script>
    const askForm = document.getElementById('ask-form');
    const qInput = document.getElementById('q');
    const goBtn = document.getElementById('go');
    const clearBtn = document.getElementById('clear-btn');
    const historyEl = document.getElementById('history');
    const statusEl = document.getElementById('status-msg');
    const errorEl = document.getElementById('error-msg');
    const docListEl = document.getElementById('doc-list');
    const indexSummaryEl = document.getElementById('index-summary');
    const reindexBtn = document.getElementById('reindex-btn');
    const uploadForm = document.getElementById('upload-form');
    const docFileInput = document.getElementById('doc-file');
    const uploadBtn = document.getElementById('upload-btn');

    const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));

    function showError(msg) {
      errorEl.textContent = msg;
      errorEl.hidden = !msg;
    }

    function setStatus(msg) {
      statusEl.textContent = msg;
    }

    function renderDocs(data) {
      const docs = data.documents || [];
      indexSummaryEl.textContent = docs.length
        ? `${docs.length} document(s), ${data.chunks} indexed chunk(s)`
        : 'No documents indexed yet.';

      if (!docs.length) {
        docListEl.innerHTML = '<li class="hint">Upload a file below or add files to documents/.</li>';
        return;
      }

      docListEl.innerHTML = docs.map((d) => `
        <li class="doc-item">
          <div class="doc-meta">
            <span class="doc-name" title="${esc(d.name)}">${esc(d.name)}</span>
            <span class="doc-sub">${d.chunks} chunk(s) &middot; ${Math.max(1, Math.round(d.size / 1024))} KB</span>
          </div>
          <button type="button" class="danger-btn" data-delete="${esc(d.name)}" aria-label="Delete ${esc(d.name)}">Delete</button>
        </li>
      `).join('');
    }

    async function loadDocuments() {
      try {
        const res = await fetch('/documents');
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Could not load documents.');
        renderDocs(data);
      } catch (err) {
        indexSummaryEl.textContent = 'Failed to load document list.';
      }
    }

    qInput.addEventListener('input', () => {
      qInput.removeAttribute('aria-invalid');
      showError('');
    });

    qInput.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        if (event.isComposing || event.keyCode === 229) return;
        askForm.requestSubmit();
      }
    });

    askForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      showError('');
      const question = qInput.value.trim();
      if (!question) {
        qInput.setAttribute('aria-invalid', 'true');
        showError('Please enter a question.');
        qInput.focus();
        return;
      }

      goBtn.disabled = true;
      setStatus('Searching documents and generating answer...');
      try {
        const res = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Request failed.');

        const sourcesHtml = (data.sources || []).length
          ? `<details class="sources">
              <summary>Sources (${data.sources.length})</summary>
              ${data.sources.map((s) => {
                const snippet = s.text.length > 300 ? s.text.slice(0, 300) + '...' : s.text;
                return `<div class="src"><strong>${esc(s.source)}</strong> (score ${Number(s.score).toFixed(3)})\n${esc(snippet)}</div>`;
              }).join('')}
            </details>`
          : '';

        const item = document.createElement('article');
        item.className = 'qa-item';
        item.innerHTML = `
          <div class="qa-question">Q: ${esc(question)}</div>
          <div class="qa-answer">${esc(data.answer)}</div>
          ${sourcesHtml}
        `;
        historyEl.prepend(item);
        qInput.value = '';
        setStatus('Answer ready.');
      } catch (err) {
        showError(err.message);
        setStatus('');
      } finally {
        goBtn.disabled = false;
      }
    });

    clearBtn.addEventListener('click', () => {
      historyEl.innerHTML = '';
      showError('');
      setStatus('Conversation history cleared.');
      qInput.focus();
    });

    reindexBtn.addEventListener('click', async () => {
      showError('');
      reindexBtn.disabled = true;
      setStatus('Reindexing documents...');
      try {
        const res = await fetch('/reindex', { method: 'POST' });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Reindex failed.');
        renderDocs(data);
        setStatus(`Reindexed ${data.chunks} chunk(s).`);
      } catch (err) {
        showError(err.message);
        setStatus('');
      } finally {
        reindexBtn.disabled = false;
      }
    });

    uploadForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      showError('');
      const file = docFileInput.files && docFileInput.files[0];
      if (!file) {
        docFileInput.setAttribute('aria-invalid', 'true');
        showError('Please choose a .pdf, .txt, or .md file to upload.');
        docFileInput.focus();
        return;
      }

      const formData = new FormData();
      formData.append('file', file);
      uploadBtn.disabled = true;
      setStatus(`Uploading and indexing ${file.name}...`);
      try {
        const res = await fetch('/documents', { method: 'POST', body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Upload failed.');
        renderDocs(data);
        uploadForm.reset();
        setStatus(`Uploaded ${file.name} (${data.chunks} total chunks).`);
      } catch (err) {
        showError(err.message);
        setStatus('');
      } finally {
        uploadBtn.disabled = false;
      }
    });

    docFileInput.addEventListener('change', () => {
      docFileInput.removeAttribute('aria-invalid');
      showError('');
    });

    docListEl.addEventListener('click', async (event) => {
      const btn = event.target.closest('button[data-delete]');
      if (!btn) return;
      const name = btn.getAttribute('data-delete');
      showError('');
      btn.disabled = true;
      setStatus(`Removing ${name}...`);
      try {
        const res = await fetch(`/documents/${encodeURIComponent(name)}`, { method: 'DELETE' });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Delete failed.');
        renderDocs(data);
        setStatus(`Removed ${name}.`);
      } catch (err) {
        showError(err.message);
        setStatus('');
        btn.disabled = false;
      }
    });

    loadDocuments();
  </script>
</body>
</html>
"""


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    return jsonify(error="Uploaded file exceeds the 16 MB limit."), 413


@app.get("/")
def home():
    return render_template_string(PAGE)


@app.get("/health")
def health():
    try:
        instance = get_rag()
        docs = instance.list_documents()
        return jsonify(status="ok", documents=len(docs), chunks=len(instance.items))
    except Exception as e:
        return jsonify(status="error", error=str(e)), 500


@app.get("/documents")
def list_docs():
    try:
        instance = get_rag()
        return jsonify(documents=instance.list_documents(), chunks=len(instance.items))
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.post("/documents")
def upload_doc():
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify(error="Please select a file to upload."), 400
    try:
        instance = get_rag()
        instance.docs_dir.mkdir(parents=True, exist_ok=True)
        target = _resolve_doc_path(instance.docs_dir, file.filename)
        if target is None:
            return jsonify(error="Only .pdf, .txt, and .md files are supported."), 400
        file.save(target)
        chunks = instance.reload()
        return jsonify(documents=instance.list_documents(), chunks=chunks), 201
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.delete("/documents/<path:filename>")
def delete_doc(filename: str):
    try:
        instance = get_rag()
        target = _resolve_doc_path(instance.docs_dir, filename)
        if target is None:
            return jsonify(error="Invalid document name."), 400
        if not target.exists() or not target.is_file():
            return jsonify(error="Document not found."), 404
        target.unlink()
        chunks = instance.reload()
        return jsonify(documents=instance.list_documents(), chunks=chunks)
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.post("/reindex")
def reindex():
    try:
        instance = get_rag()
        chunks = instance.reload()
        return jsonify(documents=instance.list_documents(), chunks=chunks)
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.post("/ask")
def ask():
    question = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not question:
        return jsonify(error="Please enter a question."), 400
    try:
        answer, sources = get_rag().ask(question)
        return jsonify(answer=answer, sources=sources)
    except Exception as e:
        return jsonify(error=str(e)), 500


if __name__ == "__main__":
    get_rag()  # build the index at startup so errors show immediately
    app.run(debug=False, port=5000)
