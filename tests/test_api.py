import tempfile
import os
import httpx
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import fitz
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from api import limits, server
from core import agent, config, ingest, retriever, storage


def pdf(text):
    with fitz.open() as doc:
        doc.new_page().insert_text((50, 60), text)
        return doc.tobytes()


class LocalEmbeddings(Embeddings):
    def __init__(self, **kwargs):
        pass

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, float("first" in text)]


class ApiTests(unittest.TestCase):
    def test_archive_restart_two_users(self):
        from core import archive
        root = Path.cwd() / "bucket"
        root.mkdir()
        (root / "analyst-version").write_text("analyst-v1")
        self.enterContext(patch.object(config, "ARCHIVE_DIR", root))

        def restart(n):
            for attr in ("DB_DIR", "PAPERS_DIR"):
                self.enterContext(patch.object(config, attr, Path.cwd() / f"{attr}{n}"))
            config.DB_DIR.mkdir()
            config.PAPERS_DIR.mkdir()
            with patch.object(LocalEmbeddings, "embed_documents", side_effect=AssertionError):
                archive.restore()

        restart(0)
        a, b = ({"Authorization": "Bearer " + str(uuid4())} for _ in range(2))
        data = pdf("first study")
        def upload_as(h, content):
            res = self.client.post("/ingest", headers=h, files={"file": ("study.pdf", content)})
            res.raise_for_status()
            return res.json()["paper_id"]

        first = upload_as(a, data)
        second = upload_as(b, pdf("second study"))
        def vectors():
            rows = storage.get_client().get_collection("papers").get(
                ids=[first + ":0", second + ":0"], include=["embeddings"])
            return dict(zip(rows["ids"], rows["embeddings"].tolist()))
        before = vectors()
        restart(1)
        self.assertEqual(vectors(), before)
        self.assertEqual((config.PAPERS_DIR / f"{first}.pdf").read_bytes(), data)
        for h, own, other in [(a, first, second), (b, second, first)]:
            self.assertEqual(self.client.get("/papers", headers=h).json()["papers"], [own])
            denied = self.client.post("/ask", headers=h, json={"paper_id": other, "question": "what?"})
            self.assertEqual(denied.status_code, 404)
            self.assertEqual(self.client.delete("/papers/" + other, headers=h).status_code, 404)
        self.assertEqual(retriever.retrieve_chunks("first", first)[0].page_content, "first study")
        self.assertEqual(upload_as(b, data), first)
        self.client.delete("/papers/" + first, headers=a).raise_for_status()
        restart(2)
        self.assertEqual(self.client.get("/papers", headers=a).json()["papers"], [])
        self.assertEqual(sorted(self.client.get("/papers", headers=b).json()["papers"]), sorted([first, second]))
        self.client.delete("/papers/" + first, headers=b).raise_for_status()
        restart(3)
        self.assertFalse(retriever.retrieve_chunks("first", first))
        self.assertTrue(retriever.retrieve_chunks("second", second))

    def test_unavailable_archive_rejects_upload(self):
        with patch.object(config, "ARCHIVE_DIR", Path("missing")):
            self.assertEqual(self.upload(pdf("first study")).status_code, 503)
            self.assertEqual(self.client.get("/papers").json()["papers"], [])

    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(directory))
        self.enterContext(patch.object(config, "DB_DIR", Path(directory) / "db"))
        self.enterContext(patch.object(config, "PAPERS_DIR", Path(directory) / "papers"))
        self.enterContext(patch.object(config, "ARCHIVE_DIR", None))
        Path("papers").mkdir()
        Path("db").mkdir()
        for queue in limits.events.values():
            queue.clear()
        self.enterContext(patch.dict(storage._clients, clear=True))
        for module in (ingest, retriever):
            self.enterContext(patch.object(module, "GoogleGenerativeAIEmbeddings", LocalEmbeddings))
        self.model = self.enterContext(patch.object(agent, "get_llm")).return_value
        self.model.invoke.return_value = AIMessage(
            content='{"claims":[{"text":"First","page":1,"excerpt":"first study"}]}')
        self.enterContext(patch.dict(server.chat_histories, clear=True))
        self.enterContext(patch.dict(os.environ, SUPABASE_URL="https://test.supabase.co",
                                     SUPABASE_PUBLISHABLE_KEY="sb_publishable_test"))

        def verify(url, *, headers):
            self.assertEqual(url, "https://test.supabase.co/auth/v1/user")
            self.assertEqual(headers["apikey"], "sb_publishable_test")
            return httpx.Response(200, request=httpx.Request("GET", url), json={
                "id": headers["Authorization"].split()[1], "app_metadata": {"provider": "google"}})

        self.verify = self.enterContext(patch("api.auth.httpx.AsyncClient.get", side_effect=verify))
        self.client = self.enterContext(TestClient(server.app, headers={"Authorization": "Bearer " + str(uuid4())}))

    def upload(self, data, name="paper.PDF"):
        return self.client.post("/ingest", files={"file": (name, data)})

    def test_comparison_manual_retry_keeps_content_private(self):
        import json
        from core.overview import QUESTION

        ids = [self.upload(pdf(t)).json()["paper_id"] for t in ("first study", "second study")]
        payload = {"question": QUESTION, "paper_ids": ids}
        entry = dict(source=1, page=1, text="first study", excerpt="first study", additional=[], presentation="answer")
        row = dict(topic="Methods", evidence=[dict(source=1, passage_id="A1", text="first study")], comparison="")
        self.model.invoke.side_effect = [
            AIMessage(content="private broken output"),
            AIMessage(content=json.dumps({"findings": [row]})),
        ]
        with self.assertLogs("core.comparison", level="INFO") as captured:
            self.assertEqual(self.client.post("/compare", json=payload).status_code, 502)
            self.model.invoke.assert_called_once()
            result = self.client.post("/compare", json=payload)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["findings"][1]["evidence"], [entry])
        self.assertEqual(self.model.invoke.call_count, 2)
        logs = " ".join(captured.output)
        self.assertIn("invalid_json", logs)
        self.assertIn("accepted=1", logs)
        for secret in ("private broken output", "first study", QUESTION, *ids):
            self.assertNotIn(secret, logs)

    def test_unusable_overview_is_not_a_successful_empty_report(self):
        from core.overview import QUESTION
        ids = [self.upload(pdf(t)).json()["paper_id"] for t in ("first study", "second study")]
        self.model.invoke.return_value = AIMessage(content='{"findings":[]}')
        result = self.client.post("/compare", json={"question": QUESTION, "paper_ids": ids})
        self.assertEqual(result.status_code, 502)
        self.model.invoke.assert_called_once()
        self.assertFalse(server.in_flight)

    def test_groq_cooldown_rejects_repeat_before_embedding(self):
        from groq import RateLimitError
        from core import comparison_limits

        ids = [self.upload(pdf(t)).json()["paper_id"] for t in ("first study", "second study")]
        payload = {"question": "Compare", "paper_ids": ids}
        response = httpx.Response(429, headers={"Retry-After": "17.5"},
                                  request=httpx.Request("POST", "https://example.org"))
        self.model.invoke.side_effect = RateLimitError("private", response=response, body=None)
        with patch.object(comparison_limits, "_until", 0), patch.object(
                comparison_limits, "time") as clock:
            clock.monotonic.return_value = 10
            first = self.client.post("/compare", json=payload)
            self.assertEqual(first.status_code, 429)
            self.assertEqual(first.headers["retry-after"], "18")
            self.assertNotIn("private", first.text)
            clock.monotonic.return_value = 15
            with patch.object(retriever, "get_vectorstore", side_effect=AssertionError):
                second = self.client.post("/compare", json=payload)
            self.assertEqual(second.status_code, 429)
            self.assertEqual(second.headers["retry-after"], "13")
            self.model.invoke.assert_called_once()
            clock.monotonic.return_value = 29
            comparison_limits.check_cooldown()
        self.assertFalse(server.in_flight)

    def test_compare_scoped_same_page_and_filename(self):
        import json
        ids = [self.upload(pdf(t)).json()["paper_id"] for t in ("first study", "second study")]
        row = {"topic": "Results", "comparison": "A and B differ.",
               "evidence": [{"source": i, "text": text, "page": 1, "excerpt": text, "additional": [], "presentation": "answer"}
                            for i, text in enumerate(["first study", "second study"], 1)]}
        payload = {"question": "Compare studies", "paper_ids": ids}
        draft = dict(row, evidence=[dict(source=1, passage_id="A1", text="first study"),
                                    dict(source=2, passage_id="B1", text="second study")])
        self.model.invoke.return_value = AIMessage(content=json.dumps({"findings": [draft]}))
        result = self.client.post("/compare", json=payload)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["findings"], [row])
        self.assertEqual(result.json()["sources"], [
            {"paper_id": pid, "pages_searched": [1]} for pid in ids])
        self.model.invoke.assert_called_once()
        draft["evidence"][1]["passage_id"] = "A1"
        self.model.invoke.return_value = AIMessage(content=json.dumps({"findings": [draft]}))
        partial = self.client.post("/compare", json=payload).json()["findings"][0]
        self.assertEqual(partial["comparison"], "")
        self.assertEqual(partial["evidence"], row["evidence"][:1])
        self.assertFalse(server.in_flight)

    def test_compare_denies_mixed_ownership_before_search(self):
        a = self.upload(pdf("first study")).json()["paper_id"]
        self.client.headers["Authorization"] = "Bearer " + str(uuid4())
        b = self.upload(pdf("second study")).json()["paper_id"]
        with patch("core.retriever.get_vectorstore") as store:
            for ids, status in [([b, a], 404), ([b, b], 400), ([a], 422),
                                ([a] * 5, 422), ([a, "bad"], 422)]:
                r = self.client.post("/compare", json={"question": "Compare", "paper_ids": ids})
                self.assertEqual(r.status_code, status)
            store.assert_not_called()
            self.model.invoke.assert_not_called()
        del self.client.headers["Authorization"]
        self.assertEqual(self.client.post("/compare", json={}).status_code, 401)

    def test_same_filename_and_duplicate_content(self):
        data = pdf("first study")
        first = self.upload(data).json()["paper_id"]
        second = self.upload(pdf("second study")).json()["paper_id"]
        self.assertNotEqual(first, second)
        self.assertEqual(first, self.upload(data, "another.pdf").json()["paper_id"])
        self.assertEqual(self.client.get("/papers").json()["count"], 2)
        for key, text in [(first, "first study"), (second, "second study")]:
            chunks = retriever.retrieve_chunks("first", key)
            self.assertEqual([c.page_content for c in chunks], [text])
        self.assertEqual(len(list(Path("papers").iterdir())), 2)

    def test_delete_shared_paper_and_last_copy(self):
        data = pdf("first study")
        pid = self.upload(data).json()["paper_id"]
        other = self.upload(pdf("second study")).json()["paper_id"]
        url = "/papers/" + pid
        second = {"Authorization": "Bearer " + str(uuid4())}
        self.assertEqual(self.client.delete(url, headers=second).status_code, 404)
        self.client.post("/ingest", headers=second, files={"file": ("shared.pdf", data)}).raise_for_status()
        self.client.delete(url).raise_for_status()
        self.assertEqual(self.client.get("/papers").json()["papers"], [other])
        self.assertTrue(retriever.retrieve_chunks("first", pid))
        self.client.delete(url, headers=second).raise_for_status()
        self.assertFalse((config.PAPERS_DIR / f"{pid}.pdf").exists())
        self.assertFalse(retriever.retrieve_chunks("first", pid))
        self.assertTrue(retriever.retrieve_chunks("second", other))
        self.assertEqual(self.client.delete(url, headers=second).status_code, 404)

    def test_invalid_uploads_leave_no_files(self):
        for data in (b"", b"bad", b"%PDF-broken", pdf("")):
            self.assertEqual(self.upload(data).status_code, 422)
        self.assertEqual(self.upload(b"bad", "paper.txt").status_code, 400)
        with patch("core.config.MAX_BYTES", 10):
            self.assertEqual(self.upload(pdf("test")).status_code, 413)
        self.assertFalse(list(Path("papers").iterdir()))

    def test_conversation_scope_and_clear(self):
        a, b = ({"X-Chat-Key": str(uuid4())} for _ in range(2))
        first = self.upload(pdf("first study")).json()["paper_id"]
        other = self.upload(pdf("second study")).json()["paper_id"]

        def ask(headers, paper=first, session="shared"):
            response = self.client.post("/ask", headers=headers, json={
                "question": "first?", "paper_id": paper, "session_id": session
            })
            self.assertEqual(response.status_code, 200)
            if paper == first:
                self.assertEqual(response.json()["claims"], [
                    {"page": 1, "text": "First", "excerpt": "first study"}])
            return len(self.model.invoke.call_args.args[0])

        self.assertEqual(ask(a), 1)
        self.assertEqual(ask(b), 1)
        self.assertEqual(ask(a, other), 1)
        self.assertEqual(ask(a, session="new"), 1)
        self.assertEqual(self.client.delete("/chat/shared", headers=b).status_code, 200)
        self.assertEqual(ask(a), 3)
        self.assertEqual(ask(b), 1)
        self.assertEqual(ask({}), 1)
        self.assertEqual(ask({}), 1)
        self.assertEqual(self.client.delete("/chat/shared").status_code, 403)

    def test_health_and_backpressure_during_inference(self):
        from threading import Event, Thread

        started, release = Event(), Event()

        def slow(*args, **kwargs):
            started.set()
            release.wait(4)
            return dict(answer="ok", pages_searched=[1], chat_history=[])

        headers = {"X-Chat-Key": str(uuid4())}
        paper = self.upload(pdf("sample")).json()["paper_id"]
        body = dict(paper_id=paper, session_id="session", question="test")
        with patch.object(agent, "ask", slow):
            thread = Thread(target=self.client.post, args=("/ask",),
                            kwargs=dict(json=body, headers=headers))
            thread.start()
            try:
                self.assertTrue(started.wait(2))
                self.assertEqual(self.client.get("/health").status_code, 200)
                self.assertEqual(self.client.post("/ask", json=body, headers=headers).status_code, 409)
                self.assertEqual(self.client.delete("/chat/session", headers=headers).status_code, 409)
            finally:
                release.set()
                thread.join()

    def test_timeout_and_embedding_budget(self):
        from core.embeddings import TimedEmbeddings

        config = TimedEmbeddings.model_construct(task_type="RETRIEVAL_QUERY")._build_config()
        self.assertEqual(config.http_options.timeout, 15000)
        with patch.object(agent, "ask", side_effect=TimeoutError):
            key = self.upload(pdf("sample")).json()["paper_id"]
            result = self.client.post("/ask", json={"question": "q", "paper_id": key})
            self.assertEqual(result.status_code, 504)

    def test_library_access_requires_upload(self):
        other = {"Authorization": "Bearer " + str(uuid4())}
        data = pdf("private")
        key = self.upload(data).json()["paper_id"]
        self.assertEqual(self.client.get("/papers", headers=other).json()["papers"], [])
        denied = self.client.post("/ask", headers=other, json={"question": "test", "paper_id": key})
        self.assertEqual(denied.status_code, 404)
        self.model.invoke.assert_not_called()
        self.client.post("/ingest", headers=other, files={"file": ("second.pdf", data)})
        self.assertEqual(self.client.get("/papers", headers=other).json()["names"], {key: "second.pdf"})
        self.assertEqual(self.client.get("/papers").json()["names"], {key: "paper.PDF"})
        del self.client.headers["Authorization"]
        self.assertEqual(self.client.get("/papers").status_code, 401)

    def test_limits_apply_across_rotated_keys(self):
        with patch.dict(limits.LIMITS, {"/papers": (1, 5)}):
            self.assertEqual(self.client.get("/papers").status_code, 200)
            response = self.client.get("/papers", headers={"Authorization": "Bearer " + str(uuid4())})
            self.assertEqual(response.status_code, 429)
            self.assertIn("Retry-After", response.headers)
            self.assertEqual(self.client.get("/health").status_code, 200)

    def test_readiness_and_error_redaction(self):
        import os
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.client.get("/ready").status_code, 503)
            self.assertEqual(self.client.get("/health").status_code, 200)
        with patch.dict(os.environ, GOOGLE_API_KEY="dummy", GROQ_API_KEY="dummy"):
            self.assertEqual(self.client.get("/ready").status_code, 200)
            with patch("core.storage.get_client", side_effect=RuntimeError("private")):
                failed = self.client.get("/ready")
                self.assertEqual(failed.status_code, 503)
                self.assertNotIn("private", failed.text)
        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            response = self.client.get("/papers", headers={"Authorization": "sensitive"})
        self.assertEqual(response.status_code, 401)
        self.assertIn(response.headers["X-Request-ID"], str(logs.output))
        self.assertNotIn("sensitive", response.text + str(logs.output))

    def test_google_user_survives_token_rotation(self):
        user = {"id": str(uuid4()), "app_metadata": {"provider": "google"}}
        self.verify.side_effect = None
        self.verify.return_value = httpx.Response(200, request=httpx.Request("GET", "https://test.supabase.co"), json=user)
        pid = self.upload(pdf("test")).json()["paper_id"]
        self.client.headers["Authorization"] = "Bearer refreshed"
        self.assertEqual(self.client.get("/papers").json()["papers"], [pid])
        user["app_metadata"]["provider"] = "email"
        self.verify.return_value = httpx.Response(200, request=httpx.Request("GET", "https://test.supabase.co"), json=user)
        self.assertEqual(self.client.get("/papers").status_code, 401)

        user["email_confirmed_at"] = "2026-01-01T00:00:00Z"

        def authenticate():
            self.verify.return_value = httpx.Response(
                200, request=httpx.Request("GET", "https://test.supabase.co"), json=user)

        authenticate()
        self.assertEqual(self.client.get("/papers").json()["papers"], [pid])
        user["id"] = str(uuid4())
        authenticate()
        self.assertEqual(self.client.get("/papers").json()["papers"], [])
        self.assertEqual(self.client.post("/ask", json={"paper_id": pid, "question": "test"}).status_code, 404)
        self.assertEqual(self.client.delete("/papers/" + pid).status_code, 404)
        user["is_anonymous"] = True
        authenticate()
        self.assertEqual(self.client.get("/papers").status_code, 401)

    def test_auth_rejections(self):
        self.verify.side_effect = None
        self.verify.return_value = httpx.Response(401)
        self.assertEqual(self.client.get("/papers").status_code, 401)
        self.verify.side_effect = httpx.ReadTimeout("timeout")
        self.assertEqual(self.client.get("/papers").status_code, 503)
        del self.client.headers["Authorization"]
        self.assertEqual(self.client.delete("/chat/session", headers={"X-Library-Key": str(uuid4())}).status_code, 401)

    def test_browser_origins(self):
        from core.config import ORIGINS
        for origin in (ORIGINS[0], "https://untrusted.invalid"):
            response = self.client.options("/ask", headers={
                "Origin": origin, "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization,X-Chat-Key,Content-Type"})
            self.assertEqual(response.status_code, 200 if origin in ORIGINS else 400)

    def test_embedded_http_client_gets_timeout(self):
        import httpx
        from core.embeddings import TimedEmbeddings

        def mock_google(client, request, **kwargs):
            self.assertEqual(request.extensions["timeout"]["read"], 15)
            return httpx.Response(200, request=request, json={"embeddings": [{"values": [0.1, 0.2]}]})

        with patch.object(httpx.Client, "send", mock_google):
            embeddings = TimedEmbeddings(model="gemini-embedding-001", api_key="dummy")
            self.assertEqual(embeddings.embed_query("sample"), [0.1, 0.2])
