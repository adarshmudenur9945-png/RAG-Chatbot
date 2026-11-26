"""Unit and Flask API tests for Simple RAG (offline, mocked Gemini client)."""
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import app as flask_app
import rag


class FakeModels:
    def __init__(self, responses=None):
        self.embed_calls = []
        self.generate_calls = []
        self._responses = list(responses or [])

    def embed_content(self, model, contents, config):
        self.embed_calls.append((model, list(contents), config.task_type))
        embeddings = []
        for text in contents:
            lower = text.lower()
            # Simple deterministic 3D semantic signature for tests
            vec = [
                1.0 if ("python" in lower or "list" in lower) else 0.1,
                1.0 if ("flask" in lower or "web" in lower) else 0.1,
                1.0 if ("test" in lower or "cache" in lower) else 0.1,
            ]
            embeddings.append(SimpleNamespace(values=vec))
        return SimpleNamespace(embeddings=embeddings)

    def generate_content(self, model, contents):
        self.generate_calls.append((model, contents))
        if self._responses:
            nxt = self._responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return SimpleNamespace(text=nxt)
        return SimpleNamespace(text="Mocked grounded answer.")


class FakeClient:
    def __init__(self, responses=None):
        self.models = FakeModels(responses=responses)


class TestChunkAndLoad(unittest.TestCase):
    def test_chunk_text_overlap_and_crlf(self):
        text = "First sentence here.\r\nSecond sentence here.\r\nThird sentence here."
        chunks = rag.chunk_text(text, size=35, overlap=10)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all("\r" not in c for c in chunks))

    def test_chunk_text_invalid_size(self):
        with self.assertRaises(ValueError):
            rag.chunk_text("hello", size=0)

    def test_load_documents_filters_extensions_and_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "note.txt").write_text("Python notes", encoding="utf-8")
            (root / "guide.md").write_text("# Guide\nDetails", encoding="utf-8")
            (root / "fake.pdf").write_text("Plain text pdf fallback", encoding="utf-8")
            (root / "ignored.csv").write_text("a,b,c", encoding="utf-8")
            (root / "subdir.txt").mkdir()

            docs = rag.load_documents(root)
            self.assertEqual(sorted(docs.keys()), ["fake.pdf", "guide.md", "note.txt"])

    def test_load_documents_empty_behavior(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                rag.load_documents(root, allow_empty=False)
            self.assertEqual(rag.load_documents(root, allow_empty=True), {})


class TestRAGPipeline(unittest.TestCase):
    def test_index_caching_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            docs_dir.mkdir()
            cache_file = Path(tmp) / "index_cache.json"
            (docs_dir / "a.txt").write_text("Python lists are mutable.", encoding="utf-8")

            client1 = FakeClient()
            r1 = rag.RAG(docs_dir=docs_dir, cache_file=cache_file, client=client1)
            self.assertEqual(len(r1.items), 1)
            self.assertEqual(len(client1.models.embed_calls), 1)
            self.assertTrue(cache_file.exists())

            # Second instantiation with unchanged docs uses cache without calling embed_content
            client2 = FakeClient()
            r2 = rag.RAG(docs_dir=docs_dir, cache_file=cache_file, client=client2)
            self.assertEqual(len(r2.items), 1)
            self.assertEqual(len(client2.models.embed_calls), 0)

            # Updating docs invalidates cache and re-embeds
            (docs_dir / "b.md").write_text("Flask builds web apps.", encoding="utf-8")
            r2.reload()
            self.assertEqual(len(r2.items), 2)
            self.assertEqual(len(client2.models.embed_calls), 1)

    def test_retrieve_and_ask_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            docs_dir.mkdir()
            cache_file = Path(tmp) / "index_cache.json"
            (docs_dir / "python.txt").write_text("Python list example.", encoding="utf-8")
            (docs_dir / "flask.txt").write_text("Flask web framework.", encoding="utf-8")

            client = FakeClient(responses=["A list is a Python collection."])
            instance = rag.RAG(docs_dir=docs_dir, cache_file=cache_file, client=client)

            answer, sources = instance.ask("What is a Python list?")
            self.assertEqual(answer, "A list is a Python collection.")
            self.assertEqual(sources[0]["source"], "python.txt")

    def test_generate_fallback_and_empty_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            docs_dir.mkdir()
            cache_file = Path(tmp) / "index_cache.json"
            (docs_dir / "doc.txt").write_text("Python info.", encoding="utf-8")

            client = FakeClient(responses=["", RuntimeError("rate limit"), "Fallback worked"])
            instance = rag.RAG(docs_dir=docs_dir, cache_file=cache_file, client=client)
            with patch.dict(os.environ, {"GEN_MODEL": "custom-model"}):
                result = instance.generate("Test prompt")
            self.assertEqual(result, "Fallback worked")
            self.assertEqual(len(client.models.generate_calls), 3)

    def test_empty_index_ask(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            cache_file = Path(tmp) / "index_cache.json"
            client = FakeClient()
            instance = rag.RAG(
                docs_dir=docs_dir,
                cache_file=cache_file,
                client=client,
                allow_empty=True,
            )
            answer, sources = instance.ask("Anything?")
            self.assertIn("No documents are currently indexed", answer)
            self.assertEqual(sources, [])


class TestFlaskAPI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.docs_dir = Path(self.tmp.name) / "docs"
        self.docs_dir.mkdir()
        (self.docs_dir / "notes.txt").write_text("Python uses indentation.", encoding="utf-8")
        self.cache_file = Path(self.tmp.name) / "index_cache.json"
        self.fake_client = FakeClient()
        self.rag_instance = rag.RAG(
            docs_dir=self.docs_dir,
            cache_file=self.cache_file,
            client=self.fake_client,
            allow_empty=True,
        )
        self._orig_rag = flask_app._rag
        flask_app._rag = self.rag_instance
        self.client = flask_app.app.test_client()

    def tearDown(self):
        flask_app._rag = self._orig_rag
        self.tmp.cleanup()

    def test_home_and_health(self):
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn(b"Simple RAG", r_home.data)

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.get_json(), {"status": "ok", "documents": 1, "chunks": 1})

    def test_ask_validation_and_success(self):
        r_bad = self.client.post("/ask", json={"question": "   "})
        self.assertEqual(r_bad.status_code, 400)

        r_ok = self.client.post("/ask", json={"question": "How does Python use indentation?"})
        self.assertEqual(r_ok.status_code, 200)
        payload = r_ok.get_json()
        self.assertEqual(payload["answer"], "Mocked grounded answer.")
        self.assertEqual(len(payload["sources"]), 1)

    def test_upload_list_reindex_and_delete_document(self):
        # Reject unsupported extension
        r_bad = self.client.post(
            "/documents",
            data={"file": (io.BytesIO(b"bad"), "script.exe")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_bad.status_code, 400)

        # Upload valid markdown file
        r_up = self.client.post(
            "/documents",
            data={"file": (io.BytesIO(b"# Flask\nWeb framework."), "flask_guide.md")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_up.status_code, 201)
        data = r_up.get_json()
        self.assertEqual(data["chunks"], 2)
        names = [d["name"] for d in data["documents"]]
        self.assertIn("flask_guide.md", names)

        # Reindex
        r_re = self.client.post("/reindex")
        self.assertEqual(r_re.status_code, 200)
        self.assertEqual(r_re.get_json()["chunks"], 2)

        # Delete uploaded file
        r_del = self.client.delete("/documents/flask_guide.md")
        self.assertEqual(r_del.status_code, 200)
        self.assertEqual(r_del.get_json()["chunks"], 1)

        # Deleting missing file returns 404
        r_missing = self.client.delete("/documents/flask_guide.md")
        self.assertEqual(r_missing.status_code, 404)

        # Path traversal attempt is rejected
        r_trav = self.client.delete("/documents/../../rag.py")
        self.assertEqual(r_trav.status_code, 400)


if __name__ == "__main__":
    unittest.main()
