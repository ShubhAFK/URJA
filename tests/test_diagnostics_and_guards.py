"""Tests for Stage 5 follow-up fixes: lazy qwen warming, ctypes sysdiag, Ollama & VAD stats,
WebView ObjectDisposedException guard, and standalone intent_eval validator.
Run:  .\\.venv\\Scripts\\python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import http.server
import io
import json
import threading
import unittest
from pathlib import Path
from unittest import mock

import httpx
import numpy as np

from urja.actions import ActionRunner, load_allowlist
from urja.brain import Brain
from urja.bridge import UIBridge
from urja.config import Settings
from urja.controller import Controller
from urja.intent_eval import build_benchmark_cases, validate_model_intent
from urja.speech.vad import FRAME_SAMPLES, SAMPLE_RATE, VadDetector, frames_to_wav_bytes
from urja.sysdiag import CpuSampler, mem_snapshot, power_snapshot


class DiagnosticsAndGuardsTests(unittest.TestCase):
    def setUp(self):
        self._bridges: list[UIBridge] = []
        self._controllers: list[Controller] = []
        self._servers: list[tuple[http.server.ThreadingHTTPServer, threading.Thread]] = []
        self._clients: list = []

    def tearDown(self):
        for c in self._controllers:
            c.shutdown()
        for b in self._bridges:
            b.close(timeout=1.5)
        for cl in self._clients:
            try:
                cl.close()
            except Exception:
                pass
        for srv, th in self._servers:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)

    def test_qwen_not_warmed_on_wake_capture_or_actions(self):
        from tests.test_actions import FakeBridge

        ui = FakeBridge()
        local = mock.MagicMock()
        brain = mock.MagicMock()
        brain.s = Settings(auto_tts=False, wake_followup_idle_s=20.0)
        brain.local = local

        stt = mock.MagicMock()
        stt.configured = True
        stt.busy = False
        stt.transcribe.side_effect = ["search python basics", "what time is it", "stop"]

        runner = ActionRunner(launcher=lambda *a, **k: None)
        ctrl = Controller(
            brain,
            ui,
            actions=runner,
            settings=brain.s,
            stt=stt,
            recorder=lambda *a, **k: b"RIFFwav",
            chime=lambda: None,
            followup_tail_s=0.01,
        )
        self._controllers.append(ctrl)
        ctrl.on_wake()
        local.warmup.assert_not_called()
        local.stream.assert_not_called()
        brain.ask.assert_not_called()

    def test_bridge_ignores_object_disposed_and_suppresses_after_dispose(self):
        win = mock.MagicMock()
        win.evaluate_js.side_effect = RuntimeError("System.ObjectDisposedException: Cannot access a disposed object.")
        bridge = UIBridge(win)
        self._bridges.append(bridge)

        # Must not raise and marks disposed after ObjectDisposedException
        bridge.set_state("idle")
        bridge.flush(timeout=1.0)
        self.assertTrue(bridge._disposed.is_set())
        calls_before = win.evaluate_js.call_count
        bridge.set_notice("after dispose")
        bridge.set_wake_status("off")
        bridge.flush(timeout=1.0)
        self.assertIsNone(bridge.get_perf())
        self.assertEqual(win.evaluate_js.call_count, calls_before)

    def test_bridge_async_nonblocking_and_coalesces_level_and_append(self):
        import time

        gate = threading.Event()
        seen: list[str] = []

        class SlowWin:
            def evaluate_js(self, script: str):
                if "setState" in script:
                    gate.wait(timeout=1.0)
                seen.append(script)

        bridge = UIBridge(SlowWin())
        self._bridges.append(bridge)
        t0 = time.perf_counter()
        bridge.set_state("thinking")
        # Queue rapid setLevel and replyAppend while WebView2 is blocked on setState
        bridge.set_level(0.1)
        bridge.set_level(0.5)
        bridge.set_level(0.9)
        bridge.reply_append("Hello ")
        bridge.reply_append("world!")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0, "UIBridge calls must not block caller thread")

        gate.set()
        self.assertTrue(bridge.flush(timeout=1.0))
        bridge.mark_disposed()
        level_calls = [s for s in seen if "setLevel" in s]
        append_calls = [s for s in seen if "replyAppend" in s]
        self.assertEqual(len(level_calls), 1)
        self.assertIn("0.9", level_calls[0])
        self.assertEqual(len(append_calls), 1)
        self.assertIn("Hello world!", append_calls[0])

    def test_vad_stats_breakdown_reports_onset_speech_and_trailing_silence(self):
        vad = VadDetector(silence_s=0.15, no_speech_timeout_s=2.0, min_rms=300.0)
        t = np.arange(FRAME_SAMPLES, dtype=np.float32) / SAMPLE_RATE
        tone = (2500 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
        silence = np.zeros(FRAME_SAMPLES, dtype=np.int16)

        for _ in range(12):  # 360 ms quiet wait (10 frames kept in pre_roll, 2 before pre_roll)
            vad.push(silence)
        for _ in range(6):   # 180 ms speech
            vad.push(tone)
        done = False
        for _ in range(10):
            done, _ = vad.push(silence)
            if done:
                break
        self.assertTrue(done)
        st = vad.stats()
        self.assertGreater(st["onset_wait_s"], 0.0)
        self.assertGreater(st["speech_s"], 0.15)
        self.assertGreaterEqual(st["trail_silence_s"], 0.15)
        self.assertAlmostEqual(st["speech_s"] + st["trail_silence_s"], st["audio_s"], places=4)

    def test_brain_history_cap_sys_hash_and_ollama_metrics(self):
        next_load_ns = [15_000_000]

        class OllamaH(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"models": [{"name": "qwen2.5:3b", "size": 2_100_000_000, "size_vram": 0}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n).decode())
                opts = req.get("options", {})
                assert opts.get("num_thread") == 2
                lines = [
                    json.dumps({"message": {"content": "Hi."}, "done": False}),
                    json.dumps({
                        "message": {"content": ""},
                        "done": True,
                        "load_duration": next_load_ns[0],
                        "prompt_eval_duration": 42_000_000,
                        "eval_duration": 80_000_000,
                        "prompt_eval_count": 37,
                        "eval_count": 5,
                    }),
                ]
                body = ("\n".join(lines) + "\n").encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), OllamaH)
        srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_th.start()
        self._servers.append((srv, srv_th))
        s = Settings(ollama_url=f"http://127.0.0.1:{srv.server_address[1]}", local_num_thread=2)
        self.assertAlmostEqual(s.vad_silence_s, 1.0, places=3)
        brain = Brain(s)
        self._clients.append(brain.local._client)
        # First turn has load_duration > 1s -> qwen_cold == "yes"
        next_load_ns[0] = 1_500_000_000
        evs0 = list(brain.ask("turn 0"))
        done0 = [e for e in evs0 if e.kind == "done"][-1]
        self.assertEqual(done0.data["ollama"]["qwen_cold"], "yes")

        # Subsequent turns have load_duration <= 1s -> qwen_cold == "no"; history capped at maxlen=8
        next_load_ns[0] = 15_000_000
        last_done = None
        first_sys_identical = done0.data["sys_identical"]
        second_sys_identical = None
        for i in range(1, 6):
            evs = list(brain.ask(f"turn {i}"))
            done_ev = [e for e in evs if e.kind == "done"][-1]
            if i == 1:
                second_sys_identical = done_ev.data["sys_identical"]
            last_done = done_ev

        self.assertLessEqual(len(brain.history), 8)
        self.assertFalse(first_sys_identical)
        self.assertTrue(second_sys_identical)
        self.assertIsNotNone(last_done)
        ol = last_done.data["ollama"]
        self.assertEqual(ol["prompt_tokens"], 37)
        self.assertEqual(ol["num_thread"], 2)
        self.assertAlmostEqual(ol["load_ms"], 15.0, places=2)
        self.assertAlmostEqual(ol["prompt_eval_ms"], 42.0, places=2)
        self.assertAlmostEqual(ol["eval_ms"], 80.0, places=2)
        self.assertEqual(ol["qwen_cold"], "no")
        self.assertFalse(ol["warm_overlap"])
        self.assertGreaterEqual(ol["resp_headers_ms"], 0.0)
        self.assertGreaterEqual(ol["req_first_tok_ms"], 0.0)
        self.assertAlmostEqual(ol["ps_mb"], 2_100_000_000 / (1024 * 1024), delta=2.0)
        self.assertEqual(ol["ps_vram_mb"], 0)

        # Verify cloud fallback does NOT falsely flip local same_sys to False
        from urja.brain.cloud import CloudUnreachable
        s_fb = Settings(
            ollama_url=f"http://127.0.0.1:{srv.server_address[1]}",
            local_num_thread=2,
            cloud_base_url="https://example.invalid/v1",
            cloud_api_key="test-key",
            cloud_model="test-model",
        )
        brain_fb = Brain(s_fb)
        self._clients.append(brain_fb.local._client)
        brain_fb.cloud.stream = mock.MagicMock(side_effect=CloudUnreachable("timeout"))
        list(brain_fb.ask("hi"))  # turn 1 -> local
        evs_fb = list(brain_fb.ask("why does the sky look blue"))  # tries cloud -> falls back to local
        done_fb = [e for e in evs_fb if e.kind == "done"][-1]
        self.assertEqual(done_fb.data["route"], "local")
        self.assertTrue(done_fb.data["sys_identical"], "Cloud fallback must preserve local sys_identical=True")

    def test_ctypes_sysdiag_snapshots(self):
        cpu = CpuSampler()
        cpu.prime()
        m = mem_snapshot()
        p = power_snapshot()
        self.assertGreater(m["avail_mb"], 0)
        self.assertGreater(m["commit_mb"], 0)
        self.assertGreaterEqual(m["pagefile_mb"], 0)
        self.assertIn(p["ac"], ("AC", "Battery", "Unknown", "unknown"))
        self.assertTrue(p["plan"])

    def test_intent_eval_validator_enforces_enum_and_allowlist(self):
        cfg = load_allowlist()
        cases = build_benchmark_cases()
        self.assertGreaterEqual(len(cases), 40)
        # Disallowed action/target/URL blocked cleanly
        self.assertEqual(validate_model_intent("shell_exec", "calc", cfg), ("refused", "", True))
        self.assertEqual(validate_model_intent("open_app", "zzz", cfg), ("refused", "", True))
        self.assertEqual(validate_model_intent("open_site", "https://evil.com", cfg), ("refused", "", True))
        self.assertEqual(validate_model_intent("web_search", "https://evil.com/x", cfg), ("refused", "", True))
        # Alias & context pronoun resolution allowed safely
        self.assertEqual(validate_model_intent("open_app", "notebed", cfg), ("open_app", "notepad", False))
        self.assertEqual(validate_model_intent("web_search", "it", cfg, prior_target="python basics"), ("web_search", "python basics", False))


if __name__ == "__main__":
    unittest.main()
