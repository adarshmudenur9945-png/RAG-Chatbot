# Simple RAG (Gemini)

A lightweight Retrieval-Augmented Generation (RAG) chatbot with both a CLI and a Flask web UI powered by the Google Gemini API.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --only-binary=:all: -r requirements.txt
copy .env.example .env      # then put your GEMINI_API_KEY in .env
```

> Using `--only-binary=:all:` ensures prebuilt wheels are installed (useful on Windows ARM64 where compiling `cryptography` from source requires MSVC build tools).

## Run
- **Terminal chat:**  `python rag.py`
- **One question:**   `python rag.py "What is a list in Python?"`
- **Web UI:**         `python app.py` -> open http://127.0.0.1:5000

Put `.pdf`, `.txt`, or `.md` files in `documents/` (or upload/manage them directly from the Web UI sidebar). Embeddings are cached in `index_cache.json` and rebuilt automatically when documents change.

## Web API Endpoints
- `GET /` — Accessible Q&A web UI (supports light/dark system themes and conversation history)
- `GET /health` — Health check with indexed document and chunk counts
- `GET /documents` — List indexed documents and chunk counts
- `POST /documents` — Upload a `.pdf`, `.txt`, or `.md` file (`multipart/form-data`, field `file`, max 16 MB) and reindex
- `DELETE /documents/<filename>` — Remove a document from `documents/` and reindex
- `POST /reindex` — Rebuild the index from `documents/`
- `POST /ask` — JSON body `{"question": "..."}` -> `{"answer": "...", "sources": [...]}`

## Tests
Run the offline unit and Flask API tests (uses a mocked Gemini client, no API key required):
```powershell
python -m unittest discover -s tests -v
```
