import json
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import chromadb
from fastapi.testclient import TestClient

import chatbot
from document_layout import Element, reading_order
from index_storage import read_manifest, rebuild
from local_llm import local_completion
from retrieval_quality import AnswerVerdict, EvidenceVerdict, GroundedAnswer, SearchPlan, SearchQuery, validate_citations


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

        def gather(collection, question, plan, *, baseline_plan=None):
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

    def test_nemotron_stages_can_select_separate_local_models(self):
        variables = {
            "CHATBOT_PLANNER_MODEL": "bolt",
            "CHATBOT_RETRIEVAL_AGENT_MODEL": "bolt",
            "CHATBOT_RETRIEVAL_EVALUATOR_MODEL": "ultra",
        }
        with patch.dict("os.environ", variables, clear=True):
            self.assertEqual(chatbot.stage_model("planner", "llama_server", "answer"), ("llama_server", "bolt"))
            self.assertEqual(chatbot.stage_model("retrieval_retry", "llama_server", "answer"), ("llama_server", "bolt"))
            self.assertEqual(
                chatbot.stage_model("retrieval_evaluation", "llama_server", "answer"),
                ("llama_server", "ultra"),
            )
            self.assertEqual(chatbot.stage_model("answer_evaluation", "llama_server", "answer"), ("llama_server", "answer"))

    def test_agent_rewrite_keeps_original_evidence_and_confidence(self):
        baseline = chatbot.SearchResult("Original evidence", "source.pdf", 1, 1, chunk_id="gold", relevance=0.9)
        extra = chatbot.SearchResult("Rewrite result", "other.pdf", 1, 1, chunk_id="other", relevance=0.1)
        plan = SearchPlan(queries=[SearchQuery(text="Unfocused rewrite")])
        with (
            patch.object(chatbot, "ranked_search", side_effect=[[baseline], [extra]]) as search,
            patch.object(chatbot, "rerank", return_value=[extra, baseline]) as reranker,
        ):
            hits, coverage = chatbot.gather_evidence("collection", "Original question?", plan, limit=1)
        self.assertEqual([call.args[1] for call in search.call_args_list], ["Original question?", "Unfocused rewrite"])
        self.assertEqual(reranker.call_args.args[0], "Original question?")
        self.assertEqual([hit.chunk_id for hit in hits], ["gold"])
        self.assertEqual(coverage, [0.9])

    def test_local_model_cannot_redirect_evidence_off_host(self):
        with patch.dict("os.environ", {"CHATBOT_LLAMA_EVALUATOR_URL": "http://example.test:8081"}):
            with self.assertRaisesRegex(ValueError, "loopback"):
                local_completion("ultra", EvidenceVerdict, "retrieval_evaluation", "system", "payload")

    def test_local_evaluator_verifies_the_model_served(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body_length = int(self.headers["Content-Length"])
                requests.append(json.loads(self.rfile.read(body_length)))
                body = json.dumps({
                    "model": "bolt", "choices": [{"message": {"content": '{"sufficient":true}'}}],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                address = f"http://127.0.0.1:{server.server_port}"
                with patch.dict("os.environ", {"CHATBOT_LLAMA_EVALUATOR_URL": address}):
                    with self.assertRaisesRegex(ValueError, "requested model"):
                        local_completion("ultra", EvidenceVerdict, "retrieval_evaluation", "system", "payload")
                    answer, _ = local_completion("bolt", EvidenceVerdict, "retrieval_evaluation", "system", "payload")
            finally:
                server.shutdown()
                worker.join()
        self.assertTrue(EvidenceVerdict.model_validate_json(answer).sufficient)
        self.assertEqual(requests[0]["model"], "ultra")
        self.assertEqual(requests[1]["response_format"]["type"], "json_schema")


if __name__ == "__main__":
    unittest.main()
