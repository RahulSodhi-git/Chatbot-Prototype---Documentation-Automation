import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chromadb
from fastapi.testclient import TestClient

import chatbot
from document_layout import Element, reading_order
from index_storage import read_manifest, rebuild
from retrieval_quality import AnswerVerdict, EvidenceVerdict, GroundedAnswer, validate_citations


class BackendTests(unittest.TestCase):
    def test_column_order(self):
        left = [Element("paragraph", "left " * 20, 1, (20, y, 275, y + 20)) for y in (70, 130)]
        right = [Element("paragraph", "right " * 20, 1, (315, y, 565, y + 20)) for y in (70, 130)]
        title = Element("heading", "Title", 1, (20, 25, 560, 55))
        self.assertEqual(reading_order([right[0], left[0], title, left[1], right[1]], 600),
                         [title, *left, *right])

    def test_incremental_rebuild_keeps_previous_snapshot_on_failure(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            client = chromadb.PersistentClient(path=str(root / "chroma"))
            manifest = root / "index.json"
            first, second = root / "first.pdf", root / "second.pdf"
            first.write_text("first")
            second.write_text("second")
            processed = []

            def extract(path, digest):
                processed.append(path.name)
                return [path.read_text()], [{"file": str(path)}], [digest]

            embed = lambda documents: [[1.0, 0.0] for _ in documents]
            config = {"version": 1}
            initial = rebuild(client, manifest, [first, second], config, extract, embed)
            self.assertEqual(initial["pdfs_changed"], 2)
            processed.clear()
            second.write_text("second changed")
            report = rebuild(client, manifest, [first, second], config, extract, embed)
            self.assertEqual((report["pdfs_reused"], processed), (1, ["second.pdf"]))
            active = read_manifest(manifest)
            first.write_text("first changed")
            with self.assertRaises(RuntimeError):
                rebuild(client, manifest, [first, second], config, extract, lambda _: [])
            self.assertEqual(read_manifest(manifest), active)
            self.assertEqual(client.get_collection(active["collection"]).count(), 2)

    def test_citations_require_real_source_and_quote(self):
        evidence = [chatbot.SearchResult("An exact supporting sentence.", "source.pdf", 1, 1.0)]
        answer = GroundedAnswer.model_validate({"claims": [{
            "text": "Claim.", "citations": [{"source": 1, "quote": "exact supporting sentence"}],
        }]})
        self.assertTrue(validate_citations(answer, evidence))
        answer.claims[0].citations[0].source = 2
        self.assertFalse(validate_citations(answer, evidence))
        answer.claims[0].citations[0].source = 1
        answer.claims[0].citations[0].quote = "     "
        self.assertFalse(validate_citations(answer, evidence))

    def test_api_auth_and_principal_isolation(self):
        users = {"alice": "a" * 24, "bob": "b" * 24}
        with patch.dict("os.environ", {"CHATBOT_API_KEYS": json.dumps(users), "CHATBOT_API_MODELS": "{}"}):
            with TestClient(chatbot.create_app()) as api, patch.object(chatbot, "ask_chatbot") as ask:
                ask.return_value = {"status": "retrieved"}
                request = {"question": "What is in the index?", "thread_id": "shared"}
                self.assertEqual(api.post("/chat", json=request).status_code, 401)
                for user, token in users.items():
                    headers = {"Authorization": f"Bearer {token}"}
                    self.assertEqual(api.post("/chat", json=request, headers=headers).status_code, 200)
                    self.assertEqual(ask.call_args.kwargs["principal"], user)
                    self.assertEqual(api.post("/index", headers=headers).status_code, 403)
                    self.assertEqual(api.post(
                        "/chat", json={**request, "provider": "llama_cpp", "model": "/some/file"},
                        headers=headers,
                    ).status_code, 403)

    def test_graph_revises_invalid_citations_and_reopens_session(self):
        source = chatbot.SearchResult("An exact supporting sentence.", "source.pdf", 1, 1.0, relevance=0.9)
        requests = []
        plans = []

        def gather(collection, question, plan):
            plans.append(plan)
            return [source], [0.9]

        def model(provider, model_name, schema, stage, scope, payload, instruction):
            if schema is EvidenceVerdict:
                return EvidenceVerdict(sufficient=True)
            if schema is AnswerVerdict:
                return AnswerVerdict(supported=True)
            requests.append(stage)
            return GroundedAnswer.model_validate({"claims": [{
                "text": "The evidence contains the supporting sentence.",
                "citations": [{"source": 2 if len(requests) == 1 else 1, "quote": "exact supporting sentence"}],
            }]})

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder)
            with (
                patch.object(chatbot, "CHROMA_FOLDER", path / "chroma"),
                patch.object(chatbot, "threshold", return_value=0.5),
                patch.object(chatbot, "gather_evidence", side_effect=gather),
                patch.object(chatbot, "invoke_structured", side_effect=model),
            ):
                chatbot.build_graph.cache_clear()
                answer = chatbot.ask_chatbot("Explain the controller", "ollama", "mock", "session", principal="alice")
                self.assertEqual(answer["status"], "answered")
                self.assertEqual(requests, ["answer", "answer"])
                chatbot.checkpoint_store(path / "conversations.sqlite3").conn.close()
                chatbot.checkpoint_store.cache_clear()
                chatbot.build_graph.cache_clear()
                chatbot.ask_chatbot("How does it work?", "ollama", "mock", "session", principal="alice")
                self.assertIn("Explain the controller", plans[-1].queries[0].text)
                chatbot.ask_chatbot("How does it work?", "ollama", "mock", "session", principal="bob")
                self.assertNotIn("Explain the controller", plans[-1].queries[0].text)
                chatbot.checkpoint_store(path / "conversations.sqlite3").conn.close()
                chatbot.checkpoint_store.cache_clear()
                chatbot.build_graph.cache_clear()

    def test_model_fallback_uses_configured_privacy_boundary(self):
        attempts = []

        def call(provider, *args):
            attempts.append(provider)
            if provider == "ollama":
                raise TimeoutError
            return EvidenceVerdict(sufficient=True)

        options = {"CHATBOT_FALLBACK_PROVIDER": "openrouter", "CHATBOT_FALLBACK_MODEL": "remote"}
        with patch.object(chatbot, "model_json", side_effect=call):
            with patch.dict("os.environ", {**options, "CHATBOT_ALLOW_HOSTED_FALLBACK": "0"}):
                result = chatbot.invoke_structured("ollama", "local", EvidenceVerdict, "judge", "scope", {}, "")
                self.assertIsNone(result)
                self.assertEqual(attempts, ["ollama", "ollama"])
            attempts.clear()
            with patch.dict("os.environ", {**options, "CHATBOT_ALLOW_HOSTED_FALLBACK": "1"}):
                result = chatbot.invoke_structured("ollama", "local", EvidenceVerdict, "judge", "scope", {}, "")
                self.assertTrue(result.sufficient)
                self.assertEqual(attempts, ["ollama", "ollama", "openrouter"])


if __name__ == "__main__":
    unittest.main()
