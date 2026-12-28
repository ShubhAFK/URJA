"""Stage 4 tests: VAD, whisper-server client/args, Piper TTS & controller voice flow.
Run:  .\\.venv\\Scripts\\python -m unittest discover -s tests -v
"""
from __future__ import annotations

import http.server
import io
import json
import threading
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from urja.actions import ActionRunner
from urja.brain import Event
from urja.config import Settings
from urja.controller import Controller
from urja.speech.stt import WhisperServer
from urja.speech.vad import (
    FRAME_SAMPLES,
    PRE_ROLL_MS,
    SAMPLE_RATE,
    VadDetector,
    float32_chunks_to_vad_frames,
    frames_to_wav_bytes,
    pcm_rms_level,
    record_utterance,
)


class FakeBridge:
    def __init__(self):
        self.events: list[tuple] = []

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

    def reply_begin(self):
        self.events.append(("reply_begin",))

    def reply_append(self, t):
        self.events.append(("reply_append", t))

    def reply_end(self):
        self.events.append(("reply_end",))

    def reply_discard(self):
        self.events.append(("reply_discard",))


class VadTests(unittest.TestCase):
    def setUp(self):
        self._stop_events: list[threading.Event] = []
        self._threads: list[threading.Thread] = []

    def tearDown(self):
        for ev in self._stop_events:
            ev.set()
        for th in self._threads:
            if th.is_alive():
                th.join(timeout=2.0)

    def _tone(self, amp: int) -> np.ndarray:
        t = np.arange(FRAME_SAMPLES, dtype=np.float32) / SAMPLE_RATE
        return (amp * np.sin(2 * np.pi * 440 * t)).astype(np.int16)

    def _silence(self) -> np.ndarray:
        return np.zeros(FRAME_SAMPLES, dtype=np.int16)

    def test_ignores_single_click_and_times_out_on_silence(self):
        vad = VadDetector(silence_s=0.3, no_speech_timeout_s=0.6, min_rms=300.0)
        vad.push(self._tone(2000))  # 1 frame = 30 ms click, not speech
        done = False
        for _ in range(30):
            done, _ = vad.push(self._silence())
            if done:
                break
        self.assertTrue(done)
        self.assertEqual(vad.wav_bytes(), b"")

    def test_captures_speech_and_stops_after_silence(self):
        vad = VadDetector(silence_s=0.3, no_speech_timeout_s=2.0, min_rms=300.0)
        # 2 silent frames (pre-roll), 10 speech frames, then silence until done
        for _ in range(2):
            done, lvl = vad.push(self._silence())
            self.assertFalse(done)
            self.assertEqual(lvl, 0.0)
        for _ in range(10):
            done, lvl = vad.push(self._tone(2500))
            self.assertFalse(done)
            self.assertGreater(lvl, 0.1)
        done = False
        for _ in range(20):
            done, _ = vad.push(self._silence())
            if done:
                break
        self.assertTrue(done)
        wav = vad.wav_bytes()
        self.assertTrue(wav.startswith(b"RIFF"))
        with wave.open(io.BytesIO(wav), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getframerate(), SAMPLE_RATE)
            self.assertGreater(wf.getnframes(), FRAME_SAMPLES * 10)

    def test_pcm_rms_bounds(self):
        self.assertEqual(pcm_rms_level(np.zeros(100, dtype=np.int16)), 0.0)
        self.assertEqual(pcm_rms_level(np.full(100, 32000, dtype=np.int16)), 1.0)

    def test_preroll_600ms_recovers_clipped_start_and_flags_speech_at_open(self):
        # 15 frames (450 ms) of speech already happening BEFORE capture opened
        pre_frames = [self._tone(2400) for _ in range(15)]

        # Without pre-roll: only live frames after open are captured (first 450 ms lost)
        vad_before = VadDetector(silence_s=0.3, no_speech_timeout_s=2.0, min_rms=300.0, pre_roll_ms=300)
        for _ in range(10):
            vad_before.push(self._tone(2400))
        for _ in range(15):
            done, _ = vad_before.push(self._silence())
            if done:
                break
        st_before = vad_before.stats()
        self.assertTrue(st_before["speech_at_open"])
        self.assertEqual(st_before["preroll_s"], 0.0)

        # With 600 ms RAM pre-roll seeded before open: full start of utterance is recovered
        vad_after = VadDetector(silence_s=0.3, no_speech_timeout_s=2.0, min_rms=300.0, pre_roll_ms=PRE_ROLL_MS)
        vad_after.seed_pre_roll(pre_frames)
        for _ in range(10):
            vad_after.push(self._tone(2400))
        for _ in range(15):
            done, _ = vad_after.push(self._silence())
            if done:
                break
        st_after = vad_after.stats()
        self.assertTrue(st_after["speech_at_open"])
        self.assertGreaterEqual(st_after["preroll_s"], 0.42)
        self.assertGreater(st_after["speech_s"], st_before["speech_s"] + 0.40)

        # Pre-roll alone with live silence MUST NOT false-trigger
        vad_sil = VadDetector(silence_s=0.3, no_speech_timeout_s=0.6, min_rms=300.0, pre_roll_ms=PRE_ROLL_MS)
        vad_sil.seed_pre_roll(pre_frames)
        for _ in range(25):
            done, _ = vad_sil.push(self._silence())
            if done:
                break
        self.assertEqual(vad_sil.wav_bytes(), b"")
        self.assertFalse(vad_sil.stats()["speech_at_open"])

        # float32_chunks_to_vad_frames caps to <= PRE_ROLL_MS in RAM
        chunks = [np.full(800, 0.2, dtype=np.float32) for _ in range(30)]  # 1.5s
        converted = float32_chunks_to_vad_frames(chunks, max_ms=PRE_ROLL_MS)
        self.assertEqual(len(converted), 20)
        self.assertEqual(converted[0].dtype, np.int16)
        self.assertEqual(converted[0].size, FRAME_SAMPLES)

    def test_record_utterance_before_capture_buffers_chime_window_in_ram(self):
        # Mock InputStream so callback pumps chime-window audio during before_capture,
        # and then a producer thread feeds the post-chime live speech + silence frames.
        tone = self._tone(2600).reshape(-1, 1)
        sil = self._silence().reshape(-1, 1)
        order: list[str] = []
        chime_done = threading.Event()
        stream_stop = threading.Event()
        self._stop_events.append(stream_stop)

        class _FakeStream:
            def __init__(self, callback):
                self._cb = callback
                self._th: threading.Thread | None = None

            def __enter__(self):
                order.append("stream_open")
                # Deliver one initial frame immediately so stream is ready
                self._cb(sil, FRAME_SAMPLES, None, None)

                def _pump_after_chime():
                    if not chime_done.wait(timeout=2.0):
                        return
                    for _ in range(8):
                        if stream_stop.is_set():
                            return
                        self._cb(tone, FRAME_SAMPLES, None, None)
                    for _ in range(14):
                        if stream_stop.is_set():
                            return
                        self._cb(sil, FRAME_SAMPLES, None, None)

                self._th = threading.Thread(target=_pump_after_chime, daemon=True)
                self._th.start()
                return self

            def __exit__(self, *a):
                stream_stop.set()
                if self._th is not None:
                    self._th.join(timeout=1.5)
                order.append("stream_close")
                return False

        stream_holder: list[_FakeStream] = []

        def fake_open(_sd, *, callback=None, **kw):  # noqa: ARG001
            st = _FakeStream(callback)
            stream_holder.append(st)
            return st

        def fake_chime():
            order.append("chime")
            # Simulate user starting speech during the last 300ms (10 frames) of the chime
            cb = stream_holder[0]._cb
            for _ in range(10):
                cb(tone, FRAME_SAMPLES, None, None)
            chime_done.set()

        stats: dict = {}
        with mock.patch("urja.speech.audio.open_input_stream_resilient", side_effect=fake_open):
            wav = record_utterance(
                threading.Event(),
                silence_s=0.3,
                no_speech_timeout_s=2.0,
                min_rms=300.0,
                stats_out=stats,
                before_capture=fake_chime,
                stall_timeout_s=1.0,
            )
        self.assertEqual(order[:2], ["stream_open", "chime"])
        self.assertEqual(order[-1], "stream_close")
        self.assertTrue(wav.startswith(b"RIFF"))
        self.assertIn("chime_to_cap_ms", stats)
        self.assertLess(stats["chime_to_cap_ms"], 50.0)
        self.assertTrue(stats["speech_at_open"])
        self.assertGreaterEqual(stats["preroll_s"], 0.30)
        self.assertGreaterEqual(stats["speech_s"], 0.50)

    def test_record_utterance_exits_cleanly_on_stalled_stream(self):
        # If a mic stream stops delivering callbacks (e.g. Bluetooth drop), never hang forever
        class _StalledStream:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        stats: dict = {}
        with mock.patch("urja.speech.audio.open_input_stream_resilient", return_value=_StalledStream()):
            wav = record_utterance(
                threading.Event(),
                silence_s=0.3,
                no_speech_timeout_s=4.5,
                min_rms=300.0,
                stats_out=stats,
                stall_timeout_s=0.15,
            )
        self.assertEqual(wav, b"")


class WhisperServerTests(unittest.TestCase):
    def setUp(self):
        self._servers: list[tuple[http.server.ThreadingHTTPServer, threading.Thread]] = []
        self._clients: list = []

    def tearDown(self):
        for c in self._clients:
            try:
                c.close()
            except Exception:
                pass
        for srv, th in self._servers:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)

    def test_command_binds_loopback_and_shell_false(self):
        srv = WhisperServer("bin/whisper/Release/whisper-server.exe", "models/whisper/ggml-base.en.bin", threads=4)
        cmd = srv.build_command(12345)
        self.assertIn("--host", cmd)
        self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
        self.assertEqual(cmd[cmd.index("--port") + 1], "12345")
        self.assertIn("-ng", cmd)

    def test_transcribe_strips_blank_audio_in_memory(self):
        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"text": "  hello   urja [BLANK_AUDIO] "}).encode())

            def log_message(self, *a):
                pass

        http_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        srv_th = threading.Thread(target=http_srv.serve_forever, daemon=True)
        srv_th.start()
        self._servers.append((http_srv, srv_th))

        import httpx
        ws = WhisperServer("x.exe", "m.bin")
        ws._proc = mock.MagicMock()
        ws._proc.poll.return_value = None
        ws._client = httpx.Client(base_url=f"http://127.0.0.1:{http_srv.server_address[1]}", trust_env=False)
        self._clients.append(ws._client)
        wav = frames_to_wav_bytes([np.ones(FRAME_SAMPLES, dtype=np.int16)])
        self.assertEqual(ws.transcribe(wav), "hello urja")


class ControllerSpeechFlowTests(unittest.TestCase):
    def setUp(self):
        self._controllers: list[Controller] = []

    def tearDown(self):
        for c in self._controllers:
            c.shutdown()

    def test_ptt_pipeline_drives_states_and_levels(self):
        ui = FakeBridge()
        brain = mock.MagicMock()
        brain.s = Settings(auto_tts=True)
        brain.ask.return_value = iter([
            Event("route", {"route": "local", "reason": "short"}),
            Event("token", {"text": "Hello there."}),
            Event("done", {"route": "local", "text": "Hello there."}),
        ])
        stt = mock.MagicMock()
        stt.configured = True
        stt.transcribe.return_value = "hi urja"

        tts = mock.MagicMock()
        tts.configured = True

        def fake_speak(text, cancel, on_level=None):
            if on_level:
                on_level(0.7)
                on_level(0.0)

        tts.speak.side_effect = fake_speak

        def fake_record(stop_ev, on_level=None, **kw):
            if on_level:
                on_level(0.5)
                on_level(0.0)
            return b"RIFFfakewav"

        ctrl = Controller(
            brain,
            ui,
            actions=ActionRunner(allowlist_file=Path("nonexistent.json")),
            settings=brain.s,
            stt=stt,
            tts=tts,
            recorder=fake_record,
            chime=lambda: None,
        )
        self._controllers.append(ctrl)
        ctrl._listen_and_ask(threading.Event(), threading.Event())

        states = [e[1] for e in ui.events if e[0] == "state"]
        self.assertEqual(states, ["listening", "thinking", "thinking", "speaking", "idle"])
        levels = [e[1] for e in ui.events if e[0] == "level"]
        self.assertIn(0.5, levels)
        self.assertIn(0.7, levels)
        self.assertEqual(levels[-1], 0.0)
        tts.speak.assert_called_once()


if __name__ == "__main__":
    unittest.main()
