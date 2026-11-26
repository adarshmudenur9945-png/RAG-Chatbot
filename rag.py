"""Simple RAG: load documents -> chunk -> embed (Gemini) -> retrieve -> answer.

Usage:
    python rag.py                 # interactive chat in the terminal
    python rag.py "your question" # one-shot question
"""
import hashlib
import json
import math
import os
import sys
import threading
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "documents"
CACHE_FILE = BASE_DIR / "index_cache.json"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
# Tried in order; the first one that works is used. Override with GEN_MODEL in .env
GEN_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks
TOP_K = 4
EMBED_BATCH = 50

load_dotenv(BASE_DIR / ".env")
load_dotenv(DOCS_DIR / ".env")  # your old .env location still works


# ----------------------------------------------------------------- loading
def read_file(path: Path) -> str:
    """Read .pdf/.txt/.md. A .pdf that is really plain text is handled too."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        with open(path, "rb") as f:
            is_real_pdf = f.read(5) == b"%PDF-"
        if is_real_pdf:
            reader = PdfReader(str(path))
            return "\n".join((p.extract_text() or "") for p in reader.pages)
        # Not a real PDF (e.g. a text file renamed to .pdf) -> read as text
        return path.read_text(encoding="utf-8", errors="ignore")
    return path.read_text(encoding="utf-8", errors="ignore")


def load_documents(docs_dir: Path = DOCS_DIR, allow_empty: bool = False) -> dict:
    if not docs_dir.exists():
        if allow_empty:
            docs_dir.mkdir(parents=True, exist_ok=True)
            return {}
        raise FileNotFoundError(f"Documents folder not found: {docs_dir}")
    docs = {}
    for path in sorted(docs_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                text = read_file(path).strip()
            except Exception as e:  # keep going if one file is bad
                print(f"[warn] could not read {path.name}: {e}")
                continue
            if text:
                docs[path.name] = text
    if not docs and not allow_empty:
        raise FileNotFoundError(f"No readable .pdf/.txt/.md files in {docs_dir}")
    return docs


# ---------------------------------------------------------------- chunking
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    if size <= 0:
        raise ValueError("Chunk size must be positive.")
    overlap = max(0, min(overlap, size - 1))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\n" not in text:
        text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # try to break on a sentence/line boundary
            cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# --------------------------------------------------------------- embedding
def get_client():
    from google import genai
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY not set. Put it in a .env file next to rag.py "
            "(see .env.example)."
        )
    return genai.Client(api_key=key)


def _normalize(vec):
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def embed_texts(client, texts, task_type):
    from google.genai import types
    if not texts:
        return []
    out = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        resp = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type, output_dimensionality=EMBED_DIM
            ),
        )
        out.extend(_normalize(list(e.values)) for e in resp.embeddings)
    return out


# ------------------------------------------------------------------- index
def _docs_fingerprint(docs: dict) -> str:
    h = hashlib.sha256()
    h.update(f"{EMBED_MODEL}|{EMBED_DIM}|{CHUNK_SIZE}|{CHUNK_OVERLAP}".encode())
    for name, text in docs.items():
        h.update(name.encode())
        h.update(text.encode())
    return h.hexdigest()


class RAG:
    def __init__(
        self,
        docs_dir: Path = DOCS_DIR,
        cache_file: Path = CACHE_FILE,
        client=None,
        allow_empty: bool = False,
    ):
        self.docs_dir = Path(docs_dir)
        self.cache_file = Path(cache_file)
        self.allow_empty = allow_empty
        self.client = client if client is not None else get_client()
        self._lock = threading.RLock()
        self.items = []  # [{"source", "text", "vec"}]
        self.build_index()

    def build_index(self) -> int:
        with self._lock:
            docs = load_documents(self.docs_dir, allow_empty=self.allow_empty)
            if not docs:
                self.items = []
                if self.cache_file.exists():
                    self.cache_file.unlink()
                return 0

            fp = _docs_fingerprint(docs)
            if self.cache_file.exists():
                try:
                    cached = json.loads(self.cache_file.read_text(encoding="utf-8"))
                    if cached.get("fingerprint") == fp:
                        self.items = cached["items"]
                        print(f"Loaded {len(self.items)} chunks from cache.")
                        return len(self.items)
                except Exception:
                    pass

            items = []
            for name, text in docs.items():
                for chunk in chunk_text(text):
                    items.append({"source": name, "text": chunk})
            print(f"Embedding {len(items)} chunks from {len(docs)} document(s)...")
            vecs = embed_texts(
                self.client, [i["text"] for i in items], "RETRIEVAL_DOCUMENT"
            )
            for item, vec in zip(items, vecs):
                item["vec"] = vec
            self.items = items
            self.cache_file.write_text(
                json.dumps({"fingerprint": fp, "items": items}), encoding="utf-8"
            )
            return len(self.items)

    def reload(self) -> int:
        return self.build_index()

    def list_documents(self) -> list[dict]:
        with self._lock:
            chunk_counts = {}
            for item in self.items:
                src = item["source"]
                chunk_counts[src] = chunk_counts.get(src, 0) + 1
            if not self.docs_dir.exists():
                return []
            docs = []
            for path in sorted(self.docs_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    docs.append({
                        "name": path.name,
                        "size": path.stat().st_size,
                        "chunks": chunk_counts.get(path.name, 0),
                    })
            return docs

    def retrieve(self, question: str, k: int = TOP_K):
        with self._lock:
            items = list(self.items)
        if not items or k <= 0:
            return []
        qvec = embed_texts(self.client, [question], "RETRIEVAL_QUERY")[0]
        scored = [
            (sum(a * b for a, b in zip(qvec, it["vec"])), it) for it in items
        ]
        scored.sort(key=lambda s: s[0], reverse=True)
        return scored[:k]

    def generate(self, prompt: str) -> str:
        env_model = (os.getenv("GEN_MODEL") or "").strip()
        models = ([env_model] if env_model else []) + [
            m for m in GEN_MODELS if m != env_model
        ]
        errors = []
        for model in models:
            try:
                resp = self.client.models.generate_content(model=model, contents=prompt)
                if resp.text and resp.text.strip():
                    return resp.text.strip()
                errors.append(f"{model}: empty response")
            except Exception as e:
                errors.append(f"{model}: {e}")
        raise RuntimeError(f"All generation models failed: {'; '.join(errors)}")

    def ask(self, question: str):
        hits = self.retrieve(question)
        if not hits:
            return (
                "No documents are currently indexed. Add .pdf, .txt, or .md files "
                "to the documents folder and reindex.",
                [],
            )
        context = "\n\n".join(
            f"[{i + 1}] (from {it['source']})\n{it['text']}"
            for i, (_, it) in enumerate(hits)
        )
        prompt = (
            "You are a helpful assistant. Answer the question using ONLY the "
            "context below. If the answer is not in the context, say you don't "
            "know based on the documents.\n\n"
            f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER:"
        )
        answer = self.generate(prompt)
        sources = [
            {"source": it["source"], "score": round(s, 3), "text": it["text"]}
            for s, it in hits
        ]
        return answer, sources


# --------------------------------------------------------------------- CLI
def main():
    rag = RAG()
    if len(sys.argv) > 1:
        answer, sources = rag.ask(" ".join(sys.argv[1:]))
        print("\n" + answer)
        if sources:
            print("Sources:", ", ".join(sorted({s["source"] for s in sources})))
        return
    print("Ask questions about your documents (type 'exit' to quit).")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit", ""}:
            break
        answer, sources = rag.ask(q)
        print(f"\nAnswer: {answer}")
        if sources:
            print("Sources:", ", ".join(sorted({s["source"] for s in sources})))


if __name__ == "__main__":
    main()
