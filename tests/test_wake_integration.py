"""Stage 5 integration tests: Controller wake flow, pause while speaking, shared STT lock,
confirm timeout, missing refs fallback, global Ctrl+Alt+U hotkey, and UI wake status.
Run:  .\\.venv\\Scripts\\python -m unittest discover -s tests -v
"""
from __future__ import annotations

import http.server
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from urja.actions import ActionRunner
from urja.brain import Event
from urja.config import Settings
from urja.controller import Controller
from urja.hotkey import GlobalHotkey, WM_HOTKEY, WM_QUIT
from urja.speech.lwake_engine import SAMPLE_RATE, save_wav_16k_mono
from urja.speech.stt import WhisperBusyError, WhisperServer
from urja.speech.wake_listener import WakeService


class _WakeBridgeStub:
    def __init__(self):
        self.events: list[tuple] = []
        self.wake_statuses: list[str] = []

    def set_state(self, s):
        self.events.append(("state", s))

    def set_brain(self, b):
        self.events.append(("brain", b))

    def set_transcript(self, who, text):
        self.events.append(("transcript", who, text))

    def set_notice(self, text):
        self.events.append(("notice", text))

    def set_level(self, lvl):
        self.events.append(("level", round(float(lvl), 3)))

    def set_offline(self, v):
        self.events.append(("offline", v))

    def set_speech_ready(self, v):
        self.events.append(("speech_ready", v))

    def set_visible(self, v):
        self.events.append(("visible", bool(v)))

    def set_wake_status(self, st):
        self.wake_statuses.append(st)
        self.events.append(("wake", st))

    def reply_begin(self):
        self.events.append(("reply_begin",))

    def reply_append(self, t):
        self.events.append(("reply_append", t))

    def reply_end(self):
        self.events.append(("reply_end",))

    def reply_discard(self):
        self.events.append(("reply_discard",))


class ControllerWakeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._controllers: list[Controller] = []
        self._services: list[WakeService] = []
        self._hotkeys: list[GlobalHotkey] = []
        self._servers: list[tuple] = []
        self._clients: list = []
        self._streams: list = []

    def tearDown(self):
        for c in self._controllers:
            c.shutdown()
        for svc in self._services:
            svc.stop()
        for hk in self._hotkeys:
            hk.stop()
        for st in self._streams:
            try:
                st._stop.set()
                if st._th is not None and st._th.is_alive():
                    st._th.join(timeout=1.5)
            except Exception:
                pass
        for cl in self._clients:
            try:
                cl.close()
            except Exception:
                pass
        for srv, th in self._servers:
            srv.shutdown()
            srv.server_close()
            if th.is_alive():
                th.join(timeout=2.0)

    def test_config_stage5_defaults_no_hey_lydia(self):
        s = Settings()
        phrases = [p.strip() for p in s.wake_phrases.split(",") if p.strip()]
        self.assertTrue(s.wake_enabled)
        self.assertEqual(s.wake_engine, "lwake")
        self.assertEqual(s.lwake_threshold, 0.16)
        self.assertEqual(s.lwake_consensus, "2")
        self.assertEqual(s.wake_cooldown_s, 3.0)
        self.assertEqual(s.wake_confirm_timeout_s, 5.0)
        self.assertEqual(s.wake_prompt_hint, "Urja.")
        self.assertEqual(s.wake_bypass_min_refs, 4)
        self.assertEqual(s.wake_bypass_best2, 0.115)
        self.assertEqual(s.wake_timeout_fallback_min_refs, 4)
        self.assertEqual(s.wake_timeout_fallback_best2, 0.130)
        self.assertEqual(s.wake_timeout_fallback_min_rms, 0.10)
        self.assertFalse(s.wake_log_transcripts)
        self.assertNotIn("hey lydia", phrases)
        self.assertNotIn("hilda", phrases)
        for p in (
            "hey urja", "hey urge", "hey erja", "hey orja",
            "hey luzha", "hey luja", "hey luvja",
            "hi urja", "hey uja",
        ):
            self.assertIn(p, phrases)

        # Verify .env overrides for timeout, bypass, timeout-fallback, and transcript opt-in
        from urja.config import load_settings
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".env").write_text(
                "WAKE_CONFIRM_TIMEOUT_S=7.5\n"
                "WAKE_BYPASS_MIN_REFS=5\n"
                "WAKE_BYPASS_BEST2=0.110\n"
                "WAKE_TIMEOUT_FALLBACK_MIN_REFS=5\n"
                "WAKE_TIMEOUT_FALLBACK_BEST2=0.125\n"
                "WAKE_TIMEOUT_FALLBACK_MIN_RMS=0.12\n"
                "WAKE_LOG_TRANSCRIPTS=1\n",
                encoding="utf-8",
            )
            with (
                mock.patch("urja.config.app_dir", return_value=root),
                mock.patch("urja.config.user_dir", return_value=root / "u"),
            ):
                loaded = load_settings()
        self.assertEqual(loaded.wake_confirm_timeout_s, 7.5)
        self.assertEqual(loaded.wake_bypass_min_refs, 5)
        self.assertEqual(loaded.wake_bypass_best2, 0.110)
        self.assertEqual(loaded.wake_timeout_fallback_min_refs, 5)
        self.assertEqual(loaded.wake_timeout_fallback_best2, 0.125)
        self.assertEqual(loaded.wake_timeout_fallback_min_rms, 0.12)
        self.assertTrue(loaded.wake_log_transcripts)

    def test_wake_flow_silence_ends_followup_and_logs_timing(self):
        import contextlib
        import datetime
        import io

        ui = _WakeBridgeStub()
        brain = mock.MagicMock()
        brain.s = Settings(auto_tts=True, wake_followup_idle_s=20.0)
        brain.local.is_loaded.return_value = False
        brain.ask.return_value = iter([
            Event("route", {"route": "local", "reason": "short"}),
            Event("token", {"text": "Systems online."}),
            Event("done", {"route": "local", "text": "Systems online."}),
        ])
        stt = mock.MagicMock()
        stt.configured = True
        stt.busy = False
        stt.transcribe.return_value = "status check"

        order: list[str] = []
        shown = threading.Event()
        idle_cb = threading.Event()
        mic_open = False
        record_timeouts: list[float] = []

        class FakeWake:
            def __init__(self):
                self.paused = False
                self.last_confirm_ms = 412.0

            def pause(self):
                self.paused = True
                order.append("wake_pause")
                ui.set_wake_status("paused")

            def resume(self):
                self.paused = False
                order.append("wake_resume")
                ui.set_wake_status("listening")

            def stop(self):
                pass

        wake = FakeWake()
        tts = mock.MagicMock()
        tts.configured = True

        def fake_speak(text, cancel, on_level=None):
            self.assertTrue(wake.paused, "wake MUST stay paused while Piper is speaking")
            self.assertFalse(mic_open, "VAD mic MUST stay closed while Piper speaks")
            order.append("tts_speak")
            if on_level:
                on_level(0.6)
                on_level(0.0)

        tts.speak.side_effect = fake_speak

        def fake_record(stop_ev, on_level=None, **kw):
            nonlocal mic_open
            self.assertTrue(wake.paused, "wake mic MUST be stopped before VAD capture starts")
            mic_open = True
            try:
                record_timeouts.append(float(kw.get("no_speech_timeout_s", 0.0)))
                order.append("vad_record")
                # Turn 1 captures speech; Turn 2 (follow-up window) sees no speech and returns b""
                return b"RIFFfake" if len(record_timeouts) == 1 else b""
            finally:
                mic_open = False

        ctrl = Controller(
            brain,
            ui,
            actions=ActionRunner(allowlist_file=Path("nonexistent.json"), now_fn=lambda: datetime.datetime(2026, 12, 18, 15, 15)),
            settings=brain.s,
            stt=stt,
            tts=tts,
            recorder=fake_record,
            chime=lambda: order.append("chime"),
            wake=wake,
            hotkey=mock.MagicMock(),
            on_show_window=shown.set,
            on_idle_timeout=idle_cb.set,
            followup_tail_s=0.02,
        )

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ctrl.on_wake()
        out = buf.getvalue()

        self.assertTrue(shown.is_set())
        self.assertTrue(idle_cb.is_set())
        self.assertEqual(len(record_timeouts), 2)
        self.assertGreater(record_timeouts[1], 19.0)  # full 20s follow-up window
        self.assertLess(order.index("wake_pause"), order.index("vad_record"))
        self.assertLess(order.index("tts_speak"), order.index("wake_resume"))
        # While follow-up listened, UI showed listening and WAKE was PAUSED; after silence -> IDLE & LISTENING
        self.assertEqual(ui.wake_statuses[-1], "listening")
        states = [e[1] for e in ui.events if e[0] == "state"]
        self.assertEqual(states[-1], "idle")
        self.assertIn("speaking", states)
        # Single timing log line present with all required fields
        self.assertIn("[urja-timing]", out)
        for field in ("wake_confirm=412ms", "capture=", "stt=", "route=", "first_tok=", "first_audio=", "total=", "brain=LOCAL", "qwen_cold="):
            self.assertIn(field, out, out)
        ctrl.shutdown()

    def test_followup_multiturn_clock_without_wake_and_stop_phrase(self):
        import contextlib
        import datetime
        import io

        ui = _WakeBridgeStub()
        brain = mock.MagicMock()
        brain.s = Settings(auto_tts=True, wake_followup_idle_s=20.0)
        brain.local.is_loaded.return_value = True
        brain.ask.return_value = iter([
            Event("route", {"route": "cloud", "reason": "long"}),
            Event("token", {"text": "Answer one."}),
            Event("done", {"route": "cloud", "text": "Answer one."}),
        ])
        stt = mock.MagicMock()
        stt.configured = True
        stt.busy = False
        stt.transcribe.side_effect = ["tell me why the sky is blue", "what time is it", "stop"]

        wake = mock.MagicMock()
        wake.last_confirm_ms = 250.0
        mic_open = False
        tts_calls: list[str] = []
        tts = mock.MagicMock()
        tts.configured = True

        def fake_speak(text, cancel, on_level=None):
            self.assertFalse(mic_open, "mic must remain closed during every Piper TTS turn")
            tts_calls.append(text)
            if on_level:
                on_level(0.5)
                on_level(0.0)

        tts.speak.side_effect = fake_speak

        rec_calls = 0

        def fake_record(stop_ev, on_level=None, **kw):
            nonlocal mic_open, rec_calls
            mic_open = True
            rec_calls += 1
            try:
                return b"RIFFwav"
            finally:
                mic_open = False

        chimes: list[int] = []
        idle_cb = threading.Event()
        ctrl = Controller(
            brain,
            ui,
            actions=ActionRunner(allowlist_file=Path("nonexistent.json"), now_fn=lambda: datetime.datetime(2026, 12, 18, 15, 15)),
            settings=brain.s,
            stt=stt,
            tts=tts,
            recorder=fake_record,
            chime=lambda: chimes.append(1),
            wake=wake,
            hotkey=mock.MagicMock(),
            on_idle_timeout=idle_cb.set,
            followup_tail_s=0.02,
        )

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ctrl.on_wake()
        out = buf.getvalue()

        # 3 VAD captures (initial wake turn + 2 follow-ups without wake), chime played ONLY once on wake
        self.assertEqual(rec_calls, 3)
        self.assertEqual(len(chimes), 1)
        # Brain called ONCE (turn 1 only); clock and "stop" NEVER went to brain
        brain.ask.assert_called_once()
        self.assertIn("Answer one.", tts_calls)
        self.assertIn("It's 3:15 PM.", tts_calls)
        # "stop" ended the window cleanly, returned to idle, and resumed wake
        self.assertTrue(idle_cb.is_set())
        self.assertEqual(wake.pause.call_count, 3)   # initial voice + 2 tts entries
        self.assertEqual(wake.resume.call_count, 1)  # resumed once when the entire window exited
        self.assertIn("brain=CLOUD", out)
        self.assertIn("brain=LOCAL", out)
        ctrl.shutdown()

    def test_wake_paused_while_piper_speaks_on_text_ask(self):
        ui = _WakeBridgeStub()
        brain = mock.MagicMock()
        brain.s = Settings(auto_tts=True, wake_followup_idle_s=10.0)
        brain.ask.return_value = iter([
            Event("route", {"route": "local", "reason": "short"}),
            Event("token", {"text": "Hello sir."}),
            Event("done", {"route": "local", "text": "Hello sir."}),
        ])
        wake = mock.MagicMock()
        tts = mock.MagicMock()
        tts.configured = True
        was_paused_during_tts = []

        def fake_speak(text, cancel, on_level=None):
            # Confirm wake.pause() happened before tts.speak() and resume() has not happened yet
            was_paused_during_tts.append((wake.pause.call_count, wake.resume.call_count))

        tts.speak.side_effect = fake_speak

        ctrl = Controller(
            brain,
            ui,
            actions=ActionRunner(allowlist_file=Path("nonexistent.json")),
            settings=brain.s,
            stt=mock.MagicMock(),
            tts=tts,
            wake=wake,
            hotkey=mock.MagicMock(),
        )
        ctrl._run("hi", threading.Event())
        self.assertEqual(was_paused_during_tts, [(1, 0)])
        self.assertEqual(wake.resume.call_count, 1)
        ctrl.shutdown()

    def test_missing_refs_and_disabled_fall_back_gracefully_and_keep_ptt(self):
        with tempfile.TemporaryDirectory() as d:
            empty_refs = Path(d) / "no_refs"
            empty_refs.mkdir()

            # 1) Missing refs -> wake status "off", UI notice emitted, PTT still works
            ui = _WakeBridgeStub()
            brain = mock.MagicMock()
            brain.s = Settings(wake_enabled=True, wake_ref_dir=str(empty_refs), auto_tts=False)
            stt = mock.MagicMock()
            stt.configured = True
            stt.busy = False
            stt.transcribe.return_value = "hi"
            ctrl = Controller(
                brain,
                ui,
                actions=ActionRunner(allowlist_file=Path("nonexistent.json")),
                settings=brain.s,
                stt=stt,
                tts=mock.MagicMock(configured=False),
                recorder=lambda *a, **k: b"RIFF",
                chime=lambda: None,
                hotkey=mock.MagicMock(),
            )
            ws = WakeService(brain.s, stt, on_wake=ctrl.on_wake, on_status=ui.set_wake_status, on_notice=ui.set_notice)
            started = ws.start()
            self.assertFalse(started)
            self.assertEqual(ws.status, "off")
            self.assertEqual(ui.wake_statuses[-1], "off")
            self.assertTrue(any(e[0] == "notice" and "Wake off" in e[1] for e in ui.events))

            # PTT still runs normally despite missing wake refs
            ctrl._listen_and_ask(threading.Event(), threading.Event())
            stt.transcribe.assert_called_once()
            ctrl.shutdown()

            # 2) WAKE_ENABLED=0 -> cleanly off without loading detector
            ui2 = _WakeBridgeStub()
            s_off = Settings(wake_enabled=False)
            ws2 = WakeService(s_off, stt, on_wake=lambda: None, on_status=ui2.set_wake_status)
            self.assertFalse(ws2.start())
            self.assertEqual(ui2.wake_statuses[-1], "off")

    def test_wake_service_skips_confirm_when_real_stt_busy_and_handles_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            ref_dir = Path(d)
            n_samp = int(1.2 * SAMPLE_RATE)
            t = np.arange(n_samp, dtype=np.float32) / SAMPLE_RATE
            env = np.where(t < 0.45, np.sin(np.pi * t / 0.45), np.where(t > 0.55, np.sin(np.pi * (t - 0.55) / 0.65), 0.05))
            clip = (env * (0.35 * np.sin(2 * np.pi * (220 + 180 * t) * t) + 0.18 * np.sin(2 * np.pi * 680 * t))).astype(np.float32)
            save_wav_16k_mono(ref_dir / "ref-01.wav", clip)
            save_wav_16k_mono(ref_dir / "ref-02.wav", clip)

            rng = np.random.default_rng(3)
            quiet = rng.normal(0.0, 0.004, 800).astype(np.float32)
            feed_chunks = [quiet] * 25 + [clip[i : i + 800] for i in range(0, clip.size, 800)] + [quiet] * 8

            class _FakeStream:
                def __init__(self, *, samplerate, channels, dtype, blocksize, callback):
                    self._cb = callback
                    self._stop = threading.Event()
                    self._th = None

                def __enter__(self):
                    def _run():
                        for ch in feed_chunks:
                            if self._stop.is_set():
                                break
                            self._cb(ch[:, None], ch.size, None, None)
                            time.sleep(0.002)
                        while not self._stop.is_set():
                            time.sleep(0.01)

                    self._th = threading.Thread(target=_run, daemon=True)
                    self._th.start()
                    return self

                def __exit__(self, *a):
                    self._stop.set()
                    if self._th is not None:
                        self._th.join(timeout=1.0)

            fake_sd = types.SimpleNamespace(InputStream=_FakeStream)

            # A) Real STT lock held -> WhisperServer(..., skip_if_busy=True) raises WhisperBusyError without blocking
            import httpx

            class SlowH(http.server.BaseHTTPRequestHandler):
                def do_POST(self):
                    self.rfile.read(int(self.headers.get("Content-Length", 0)))
                    time.sleep(0.45)
                    try:
                        payload = json.dumps({"text": "Hey Urja."}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                    except OSError:
                        pass

                def log_message(self, *a):
                    pass

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SlowH)
            srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_th.start()
            self._servers.append((srv, srv_th))
            ws = WhisperServer("x.exe", "m.bin")
            ws._proc = mock.MagicMock()
            ws._proc.poll.return_value = None
            ws._client = httpx.Client(base_url=f"http://127.0.0.1:{srv.server_address[1]}", trust_env=False)
            self._clients.append(ws._client)
            try:
                # Hold _req_lock as if real STT is active -> skip_if_busy must fail immediately (<50ms)
                ws._req_lock.acquire()
                t0 = time.perf_counter()
                with self.assertRaises(WhisperBusyError):
                    ws.transcribe(b"RIFFdata", timeout_s=2.0, skip_if_busy=True)
                self.assertLess(time.perf_counter() - t0, 0.05)
                ws._req_lock.release()

                # B) Run WakeService live against slow HTTP -> timeout counts as not confirmed, zero crash
                s = Settings(
                    wake_enabled=True,
                    wake_ref_dir=str(ref_dir),
                    lwake_threshold=0.25,
                    lwake_consensus="2",
                    wake_cooldown_s=1.0,
                    wake_confirm_timeout_s=0.12,
                )
                statuses: list[str] = []
                fired = threading.Event()
                service = WakeService(s, ws, on_wake=fired.set, on_status=statuses.append)
                self._services.append(service)
                with mock.patch.dict(sys.modules, {"sounddevice": fake_sd}):
                    self.assertTrue(service.start())
                    deadline = time.monotonic() + 2.0
                    while "confirming" not in statuses and time.monotonic() < deadline:
                        time.sleep(0.02)
                    # Wait for confirming -> listening transition after 0.12s timeout
                    time.sleep(0.30)
                    service.stop()

                self.assertIn("listening", statuses)
                self.assertIn("confirming", statuses)
                self.assertEqual(statuses[-1], "off")
                self.assertFalse(fired.is_set())
            finally:
                ws._client.close()
                srv.shutdown()
                srv.server_close()

    def test_global_hotkey_triggers_and_handles_registration_failure(self):
        # 1) Registration succeeds and WM_HOTKEY invokes callback; stop unregisters
        fired = threading.Event()

        class FakeUser32:
            def __init__(self, succeed: bool):
                self.succeed = succeed
                self.calls = 0
                self.unregistered = False
                self.quit_posted = False

            def RegisterHotKey(self, hwnd, hid, mod, vk):
                return 1 if self.succeed else 0

            def GetMessageW(self, msg_ptr, hwnd, fmin, fmax):
                self.calls += 1
                if self.calls == 1:
                    # ctypes pointer wrapper -> populate .contents
                    msg = msg_ptr._obj
                    msg.message = WM_HOTKEY
                    msg.wParam = 1
                    return 1
                while not self.quit_posted:
                    time.sleep(0.01)
                msg_ptr._obj.message = WM_QUIT
                return 0

            def PostThreadMessageW(self, tid, msg, wp, lp):
                self.quit_posted = True
                return 1

            def UnregisterHotKey(self, hwnd, hid):
                self.unregistered = True
                return 1

        k32 = mock.MagicMock()
        k32.GetCurrentThreadId.return_value = 999
        u_ok = FakeUser32(succeed=True)
        hk = GlobalHotkey(fired.set, user32=u_ok, kernel32=k32)
        self._hotkeys.append(hk)
        self.assertTrue(hk.start())
        self.assertTrue(fired.wait(timeout=1.0))
        hk.stop()
        self.assertTrue(u_ok.quit_posted)
        self.assertTrue(u_ok.unregistered)

        # 2) Registration fails -> clean False return and on_error notification
        errs: list[str] = []
        u_fail = FakeUser32(succeed=False)
        hk_fail = GlobalHotkey(lambda: None, on_error=errs.append, user32=u_fail, kernel32=k32)
        self._hotkeys.append(hk_fail)
        self.assertFalse(hk_fail.start())
        self.assertEqual(len(errs), 1)
        hk_fail.stop()

    def test_wake_timeout_fallback_strict_bypass_whisper_wins_and_logging(self):
        import contextlib
        import io
        import tempfile
        import types
        import numpy as np
        from urja.logging_utils import close_file_logger, configure_file_logger
        from urja.speech.lwake_engine import LWakeDetector, SlideResult
        from urja.speech.stt import WhisperError
        from urja.speech.wake_listener import WakeService

        def _run_case(
            slide_res: SlideResult,
            *,
            whisper_text: str | None = None,
            whisper_exc: Exception | None = None,
            log_transcripts: bool = False,
            on_wake_cb=None,
        ):
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                ref_dir = tmp_p / "ref"
                log_dir = tmp_p / "logs"
                ref_dir.mkdir(parents=True, exist_ok=True)
                log_file = configure_file_logger(log_dir, max_bytes=65536, backup_count=2)
                try:
                    rng = np.random.default_rng(7)
                    clip = (
                        0.3 * np.sin(np.linspace(0, 140 * np.pi, int(1.6 * 16000)))
                        + 0.02 * rng.standard_normal(int(1.6 * 16000))
                    ).astype(np.float32)
                    for idx in range(1, 6):
                        save_wav_16k_mono(ref_dir / f"hey-urja-0{idx}.wav", clip)

                    quiet = np.zeros(800, dtype=np.float32)
                    feed_chunks = [quiet] * 25 + [clip[i : i + 800] for i in range(0, clip.size, 800)] + [quiet] * 10

                    class _FakeStream:
                        def __init__(self, *, samplerate, channels, dtype, blocksize, callback):
                            self._cb = callback
                            self._stop = threading.Event()
                            self._th = None

                        def __enter__(self):
                            def _run():
                                for ch in feed_chunks:
                                    if self._stop.is_set():
                                        break
                                    self._cb(ch[:, None], ch.size, None, None)
                                    time.sleep(0.002)
                                while not self._stop.is_set():
                                    time.sleep(0.01)

                            self._th = threading.Thread(target=_run, daemon=True)
                            self._th.start()
                            return self

                        def __exit__(self, *a):
                            self._stop.set()
                            if self._th is not None:
                                self._th.join(timeout=1.0)

                    fake_sd = types.SimpleNamespace(InputStream=_FakeStream)
                    s = Settings(
                        wake_enabled=True,
                        wake_ref_dir=str(ref_dir),
                        lwake_threshold=0.16,
                        lwake_consensus="2",
                        wake_cooldown_s=1.0,
                        wake_post_ms=0,
                        wake_log_transcripts=log_transcripts,
                    )
                    calls = [0]

                    def fake_push(slide):
                        calls[0] += 1
                        if calls[0] == 1:
                            return slide_res
                        return SlideResult(
                            hit=None,
                            best_ref="hey-urja-01.wav",
                            best_dist=0.50,
                            gated=True,
                            window_ms=0.2,
                            speech_rms=0.01,
                            window_rms=0.01,
                            under_count=0,
                            best2_mean=0.50,
                        )

                    stt = mock.MagicMock()
                    stt.busy = False
                    if whisper_exc is not None:
                        stt.transcribe.side_effect = whisper_exc
                    else:
                        stt.transcribe.return_value = whisper_text or ""
                    fired = threading.Event()

                    def _fired():
                        if on_wake_cb is not None:
                            on_wake_cb(service)
                        fired.set()

                    det = LWakeDetector(ref_dir=ref_dir, threshold=0.16, consensus="2")
                    det.push_slide = fake_push  # type: ignore[method-assign]
                    service = WakeService(s, stt, on_wake=_fired)
                    service._detector = det
                    self._services.append(service)

                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        with mock.patch.dict(sys.modules, {"sounddevice": fake_sd}):
                            self.assertTrue(service.start())
                            deadline = time.monotonic() + 2.5
                            while service.stats_candidates < 1 and time.monotonic() < deadline:
                                time.sleep(0.02)
                            if service.stats_confirmed >= 1:
                                fired.wait(timeout=1.5)
                            service.stop()
                    file_text = log_file.read_text(encoding="utf-8")
                    return fired.is_set(), stt, service, buf.getvalue(), file_text
                finally:
                    close_file_logger()

        # 1) Strict immediate bypass UNCHANGED (under=5/5, best2=0.1041 <= 0.115) -> outcome=bypass, no Whisper
        fired1, stt1, svc1, out1, log1 = _run_case(
            SlideResult(
                hit="hey-urja-01.wav", best_ref="hey-urja-01.wav", best_dist=0.1022,
                gated=False, window_ms=1.0, speech_rms=0.080, window_rms=0.050,
                under_count=5, best2_mean=0.1041,
            ),
            whisper_text="unrelated",
        )
        self.assertTrue(fired1, out1)
        stt1.transcribe.assert_not_called()
        self.assertEqual(svc1.stats_bypassed, 1)
        self.assertIn("outcome=bypass", log1)
        self.assertNotIn("transcript=", log1)

        # 2) Whisper TIMEOUT + strong Stage A (under=4/5, best2=0.1281 <= 0.130, speech_rms=0.14 >= 0.10)
        #    -> outcome=timeout-fallback-yes; also simulate no-speech follow-up tracking!
        def _sim_no_speech(svc):
            svc.record_wake_turn_result(had_speech=False)

        fired2, stt2, svc2, out2, log2 = _run_case(
            SlideResult(
                hit="hey-urja-01.wav", best_ref="hey-urja-01.wav", best_dist=0.1240,
                gated=False, window_ms=1.0, speech_rms=0.140, window_rms=0.090,
                under_count=4, best2_mean=0.1281,
            ),
            whisper_exc=WhisperError("whisper-server request failed: timed out"),
            on_wake_cb=_sim_no_speech,
        )
        self.assertTrue(fired2, out2)
        stt2.transcribe.assert_called_once()
        self.assertEqual(stt2.transcribe.call_args.kwargs.get("timeout_s"), 5.0)
        self.assertEqual(stt2.transcribe.call_args.kwargs.get("prompt"), "Urja.")
        self.assertEqual(svc2.stats_timeout_fallbacks, 1)
        self.assertEqual(svc2.stats_timeout_fallback_no_speech, 1)
        self.assertIn("outcome=timeout-fallback-yes", log2)
        self.assertIn("timeout_fallbacks=1", log2)
        self.assertIn("timeout_fallback_no_speech=1", log2)

        # 3) Whisper TIMEOUT + fails fallback (a: under=3/5, b: best2=0.140, c: speech_rms=0.08 < 0.10)
        #    -> outcome=timeout-fallback-no
        for bad_slide in (
            SlideResult(hit="hey-urja-01.wav", best_ref="hey-urja-01.wav", best_dist=0.105, gated=False, window_ms=1.0, speech_rms=0.18, window_rms=0.10, under_count=3, best2_mean=0.110),
            SlideResult(hit="hey-urja-01.wav", best_ref="hey-urja-01.wav", best_dist=0.132, gated=False, window_ms=1.0, speech_rms=0.18, window_rms=0.10, under_count=5, best2_mean=0.140),
            SlideResult(hit="hey-urja-01.wav", best_ref="hey-urja-01.wav", best_dist=0.118, gated=False, window_ms=1.0, speech_rms=0.08, window_rms=0.05, under_count=5, best2_mean=0.120),
        ):
            f_no, _, s_no, o_no, l_no = _run_case(
                bad_slide,
                whisper_exc=WhisperError("whisper-server request failed: timed out"),
            )
            self.assertFalse(f_no, o_no)
            self.assertEqual(s_no.stats_timeout_fallback_rejected, 1)
            self.assertIn("outcome=timeout-fallback-no", l_no)

        # 4) Whisper ANSWERS and REJECTS a fallback-eligible candidate (under=4/5, best2=0.125, rms=0.20)
        #    -> Whisper verdict STILL WINS (rejected-whisper), shadow counter increments, transcript NOT logged by default!
        fired4, stt4, svc4, out4, log4 = _run_case(
            SlideResult(
                hit="hey-urja-01.wav", best_ref="hey-urja-01.wav", best_dist=0.120,
                gated=False, window_ms=1.0, speech_rms=0.200, window_rms=0.130,
                under_count=4, best2_mean=0.125,
            ),
            whisper_text="private family conversation",
            log_transcripts=False,
        )
        self.assertFalse(fired4, out4)
        self.assertEqual(svc4.stats_rejected, 1)
        self.assertEqual(svc4.stats_would_bypass, 1)
        self.assertEqual(svc4.stats_bypass_whisper_rejected, 1)
        self.assertEqual(svc4.stats_timeout_fallbacks, 0)
        self.assertIn("outcome=rejected-whisper", log4)
        self.assertIn("would_bypass_whisper_rejected=1", log4)
        self.assertNotIn("private family conversation", out4)
        self.assertNotIn("private family conversation", log4)
        self.assertNotIn("transcript=", log4)

        # 5) Strong Stage A (dist=0.120 < 0.14, under=4/5) + Whisper "Hiyuja." with WAKE_LOG_TRANSCRIPTS=1
        #    -> confirmed via fused rule AND transcript logged; "Hi Hilda." is strictly rejected!
        fired5, stt5, svc5, out5, log5 = _run_case(
            SlideResult(
                hit="hey-urja-01.wav", best_ref="hey-urja-01.wav", best_dist=0.120,
                gated=False, window_ms=1.0, speech_rms=0.150, window_rms=0.090,
                under_count=4, best2_mean=0.125,
            ),
            whisper_text="Hiyuja.",
            log_transcripts=True,
        )
        self.assertTrue(fired5, out5)
        self.assertIn("outcome=confirmed-whisper", log5)
        self.assertIn("transcript='Hiyuja.'", log5)

        fired6, _, svc6, out6, log6 = _run_case(
            SlideResult(
                hit="hey-urja-01.wav", best_ref="hey-urja-01.wav", best_dist=0.120,
                gated=False, window_ms=1.0, speech_rms=0.150, window_rms=0.090,
                under_count=4, best2_mean=0.125,
            ),
            whisper_text="Hi Hilda.",
            log_transcripts=True,
        )
        self.assertFalse(fired6, out6)
        self.assertIn("outcome=rejected-whisper", log6)
        self.assertIn("transcript='Hi Hilda.'", log6)

    def test_controller_tracks_timeout_fallback_followed_by_no_speech(self):
        ui = _WakeBridgeStub()
        brain = mock.MagicMock()
        brain.s = Settings(auto_tts=False)
        stt = mock.MagicMock()
        stt.configured = True
        stt.busy = False

        class _FallbackWakeStub:
            def __init__(self):
                self.paused = False
                self.last_confirm_ms = 5000.0
                self.results: list[bool] = []

            def pause(self):
                self.paused = True

            def resume(self):
                self.paused = False

            def record_wake_turn_result(self, had_speech: bool):
                self.results.append(had_speech)

        wake = _FallbackWakeStub()
        # Recorder returns empty bytes (silence -> no speech after fallback wake)
        ctrl = Controller(
            brain, ui, settings=brain.s, stt=stt, tts=mock.MagicMock(configured=False),
            recorder=lambda *a, **kw: b"", chime=lambda: None, wake=wake, followup_tail_s=0.0,
        )
        ctrl.on_wake()
        self.assertEqual(wake.results, [False])

    def test_persistent_log_rotation_bounds_files(self):
        from urja.logging_utils import close_file_logger, configure_file_logger, log_line

        with tempfile.TemporaryDirectory() as td:
            ld = Path(td) / "logs"
            try:
                log_file = configure_file_logger(ld, max_bytes=400, backup_count=2)
                for i in range(40):
                    log_line(f"[urja-test] line={i:03d} payload={'x' * 50}", also_print=False)
                files = sorted(p.name for p in ld.iterdir())
                self.assertIn("urja.log", files)
                self.assertIn("urja.log.1", files)
                self.assertIn("urja.log.2", files)
                self.assertNotIn("urja.log.3", files)
                self.assertLessEqual(len(files), 3)
                self.assertTrue(log_file.read_text(encoding="utf-8").strip())
            finally:
                close_file_logger()


if __name__ == "__main__":
    unittest.main()
