"""Stage 2 tests: routing, cloud streaming, fallback, rate-limit cooldown, config safety.
Run:  .\\.venv\\Scripts\\python -m unittest discover -s tests -v
No real network or Ollama needed (fake servers on 127.0.0.1)."""
from __future__ import annotations

import http.server
import json
import threading
import unittest

from urja.brain import Brain
from urja.brain.cloud import CloudBrain
from urja.brain.router import choose_route
from urja.config import Settings


class FakeLocal:
    def __init__(self):
        self.calls = 0

    def stream(self, messages, cancel):
        self.calls += 1
        yield from ["Local ", "answer."]

    def warmup(self):
        pass


def fake_server(handler_fn):
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            handler_fn(self)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    srv._urja_thread = th  # type: ignore[attr-defined]
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def cloud_settings(url, **kw):
    return Settings(cloud_base_url=url, cloud_api_key="mock-cloud-SECRET", cloud_model="m",
                    cloud_first_token_timeout=2, cloud_connect_timeout=1, **kw)


class RouterTests(unittest.TestCase):
    def test_short_goes_local(self):
        self.assertEqual(choose_route("what time is it", True)[0], "local")

    def test_hard_goes_cloud(self):
        self.assertEqual(choose_route("explain how a transformer model works", True)[:2], ("cloud", "hard"))

    def test_long_goes_cloud(self):
        self.assertEqual(choose_route("word " * 20, True)[1], "long")

    def test_no_cloud_forces_local(self):
        self.assertEqual(choose_route("explain quantum tunnelling in detail please", False)[0], "local")

    def test_explain_openers_go_cloud(self):
        for q in ["how does wifi work", "How do planes fly?", "why is the sky blue",
                  "what is inflation", "What's a black hole", "what are vitamins",
                  "Hey Urja, why do cats purr"]:
            self.assertEqual(choose_route(q, True)[:2], ("cloud", "explain-question"), q)

    def test_explain_openers_stay_local_without_cloud(self):
        self.assertEqual(choose_route("why is the sky blue", False)[0], "local")

    def test_simple_stays_local(self):
        for q in ["hello", "open chrome", "thanks urja", "what time is it", "whatever"]:
            self.assertEqual(choose_route(q, True)[0], "local", q)

    def test_overrides(self):
        self.assertEqual(choose_route("/cloud hi", True), ("cloud", "forced", "hi"))
        self.assertEqual(choose_route("/local explain everything about life", True), ("local", "forced", "explain everything about life"))


class CloudTests(unittest.TestCase):
    def setUp(self):
        self._servers: list[http.server.ThreadingHTTPServer] = []

    def tearDown(self):
        for srv in self._servers:
            srv.shutdown()
            srv.server_close()
            th = getattr(srv, "_urja_thread", None)
            if th is not None and th.is_alive():
                th.join(timeout=2.0)

    def _start_server(self, handler_fn):
        srv, url = fake_server(handler_fn)
        self._servers.append(srv)
        return srv, url

    def test_sse_stream_and_auth_header(self):
        seen = {}

        def h(req):
            seen["auth"] = req.headers.get("Authorization")
            req.send_response(200)
            req.send_header("Content-Type", "text/event-stream")
            req.end_headers()
            for tok in ["Hello", " cloud"]:
                req.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': tok}}]})}\n\n".encode())
            req.wfile.write(b"data: [DONE]\n\n")

        _srv, url = self._start_server(h)
        brain = Brain(cloud_settings(url), local=FakeLocal())
        evs = list(brain.ask("/cloud hi"))
        text = "".join(e.data["text"] for e in evs if e.kind == "token")
        self.assertEqual(text, "Hello cloud")
        self.assertEqual(evs[-1].data["route"], "cloud")
        self.assertEqual(seen["auth"], "Bearer mock-cloud-SECRET")

    def test_unreachable_falls_back_to_local_and_goes_offline(self):
        local = FakeLocal()
        brain = Brain(cloud_settings("http://127.0.0.1:9/v1"), local=local)  # closed port
        kinds = [e.kind for e in brain.ask("/cloud hi")]
        self.assertIn("offline", kinds)
        self.assertIn("fallback", kinds)
        self.assertEqual(local.calls, 1)

    def test_429_sets_cooldown_and_skips_cloud(self):
        hits = {"n": 0}

        def h(req):
            hits["n"] += 1
            req.send_response(429)
            req.send_header("Retry-After", "30")
            req.end_headers()

        _srv, url = self._start_server(h)
        local = FakeLocal()
        brain = Brain(cloud_settings(url), local=local)
        list(brain.ask("/cloud hi"))
        self.assertFalse(brain.cloud.available)
        self.assertGreater(brain.cloud.cooldown_left(), 20)
        evs = list(brain.ask("explain in detail how rainbows form"))   # would be cloud
        self.assertEqual(evs[0].data["route"], "local")
        self.assertEqual(hits["n"], 1)                                 # no second cloud hit

    def test_errors_never_leak_key(self):
        def h(req):
            req.send_response(500)
            req.end_headers()
            req.wfile.write(b"boom mock-cloud-SECRET")

        _srv, url = self._start_server(h)
        brain = Brain(cloud_settings(url), local=FakeLocal())
        for e in brain.ask("/cloud hi"):
            self.assertNotIn("SECRET", json.dumps(e.data))


class ConfigTests(unittest.TestCase):
    def test_num_predict_from_env(self):
        import tempfile, pathlib
        from unittest import mock
        from urja import config
        with tempfile.TemporaryDirectory() as d:
            pathlib.Path(d, ".env").write_text("LOCAL_NUM_PREDICT=300\n")
            with mock.patch.object(config, "app_dir", return_value=pathlib.Path(d)), \
                 mock.patch.object(config, "user_dir", return_value=pathlib.Path(d, "none")):
                self.assertEqual(config.load_settings().local_num_predict, 300)
        self.assertEqual(Settings().local_num_predict, 250)

    def test_ollama_must_be_loopback(self):
        with self.assertRaises(ValueError):
            Settings(ollama_url="http://192.168.1.5:11434")

    def test_cloud_requires_https(self):
        with self.assertRaises(ValueError):
            Settings(cloud_base_url="http://api.example.com/v1")

    def test_key_not_in_repr(self):
        self.assertNotIn("SECRET", repr(cloud_settings("https://x.example/v1")))


if __name__ == "__main__":
    unittest.main()
