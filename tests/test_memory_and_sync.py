"""Tests for personal memory recall/prompting, voice-synced chat reveal, and 2D Aurora UI.
Run:  .\\.venv\\Scripts\\python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from urja.actions import ActionRunner
from urja.brain import Brain, Event
from urja.config import Settings
from urja.controller import Controller
from urja.memory import UserMemory, load_memory
from urja.speech.tts import PiperTTS


class _OrderRecordingBridge:
    def __init__(self, log: list[str]):
        self.log = log

    def set_state(self, s):
        self.log.append(f"state:{s}")

    def set_brain(self, b):
        self.log.append(f"brain:{b}")

    def set_transcript(self, who, text):
        self.log.append(f"transcript:{who}:{text}")

    def set_notice(self, text):
        self.log.append(f"notice:{text}")

    def set_level(self, lvl):
        pass

    def set_offline(self, v):
        pass

    def set_speech_ready(self, v):
        pass

    def reply_begin(self):
        self.log.append("reply_begin")

    def reply_append(self, t):
        self.log.append(f"reply_append:{t}")

    def reply_end(self):
        self.log.append("reply_end")

    def reply_discard(self):
        self.log.append("reply_discard")


class MemoryAndSyncTests(unittest.TestCase):
    def setUp(self):
        self._controllers: list[Controller] = []
        self._threads: list[threading.Thread] = []

    def tearDown(self):
        for c in self._controllers:
            c.shutdown()
        for th in self._threads:
            if th.is_alive():
                th.join(timeout=2.0)

    def test_load_memory_and_deterministic_recall(self):
        with tempfile.TemporaryDirectory() as d:
            mf = Path(d) / "memory.json"
            mf.write_text(json.dumps({
                "creator_name": "Alex Mercer",
                "creator_dob": "14 March 1995",
                "notes": ["Prefers concise answers"],
            }), encoding="utf-8")
            mem = load_memory(mf)
            self.assertEqual(mem.creator_name, "Alex Mercer")
            self.assertEqual(mem.creator_dob, "14 March 1995")
            self.assertIn("Alex Mercer", mem.local_prompt_line())
            self.assertIn("14 March 1995", mem.local_prompt_line())
            self.assertIn("Alex Mercer", mem.cloud_prompt_line())
            self.assertNotIn("1995", mem.cloud_prompt_line())

            runner = ActionRunner(allowlist_file=Path("nonexistent.json"), memory=mem)
            for q in ("who made you?", "Hey Urja, who created you?", "tell me who built you"):
                res = runner.try_handle(q)
                self.assertTrue(res.handled and res.ok, q)
                self.assertEqual(res.kind, "memory")
                self.assertIn("Alex Mercer", res.message)

            for q in ("what is my name?", "who am i"):
                res = runner.try_handle(q)
                self.assertTrue(res.handled and res.ok, q)
                self.assertEqual(res.kind, "memory")
                self.assertIn("Alex Mercer", res.message)

            for q in (
                "what is his date of birth?",
                "what is my date of birth",
                "when was Alex Mercer born?",
                "when was Alex born?",
                "when is my birthday?",
                "what's his dob?",
            ):
                res = runner.try_handle(q)
                self.assertTrue(res.handled and res.ok, q)
                self.assertEqual(res.kind, "memory")
                self.assertIn("14 March 1995", res.message)

            # Negative guards must still go to the brain
            for q in (
                "who made the Python programming language?",
                "what is Albert Einstein's date of birth?",
                "when were you born?",
            ):
                res = runner.try_handle(q)
                self.assertFalse(res.handled, f"Expected brain fallback for {q!r}, got {res}")

    def test_brain_prompt_includes_memory_and_keeps_same_sys_hash(self):
        mem = UserMemory(creator_name="Alex Mercer", creator_dob="14 March 1995")
        seen_msgs: list[list[dict]] = []

        class FakeLocal:
            last_stats = {"qwen_cold": "no"}

            def stream(self, messages, cancel):
                seen_msgs.append(messages)
                yield "Hello Alex."

        brain = Brain(Settings(), local=FakeLocal(), memory=mem)
        evs1 = list(brain.ask("hello"))
        evs2 = list(brain.ask("how are you"))
        done1 = [e for e in evs1 if e.kind == "done"][-1]
        done2 = [e for e in evs2 if e.kind == "done"][-1]
        self.assertIn("Alex Mercer", seen_msgs[0][0]["content"])
        self.assertIn("14 March 1995", seen_msgs[0][0]["content"])
        self.assertFalse(done1.data["sys_identical"])
        self.assertTrue(done2.data["sys_identical"])

    def test_chat_reply_reveals_in_sync_with_piper_playback_start(self):
        order: list[str] = []
        ui = _OrderRecordingBridge(order)

        class _FakeOutStream:
            def __init__(self, samplerate=22050, channels=1, dtype="int16"):
                pass

            def start(self):
                order.append("audio_stream_start")

            def write(self, data):
                if "audio_first_write" not in order:
                    order.append("audio_first_write")

            def stop(self):
                pass

            def close(self):
                pass

        fake_sd = types.SimpleNamespace(OutputStream=_FakeOutStream)

        tts = PiperTTS("fake.onnx")
        # Mark configured via property override on instance
        with mock.patch.object(PiperTTS, "configured", new_callable=mock.PropertyMock, return_value=True):
            def fake_synth(text):
                order.append(f"synth:{text}")
                yield 22050, np.full(1024, 1000, dtype=np.int16)

            tts.synthesize_chunks = fake_synth  # type: ignore[method-assign]

            brain = mock.MagicMock()
            brain.s = Settings(auto_tts=True)
            brain.ask.return_value = iter([
                Event("route", {"route": "local", "reason": "short"}),
                Event("token", {"text": "First sentence."}),
                Event("token", {"text": " Second sentence."}),
                Event("done", {"route": "local", "text": "First sentence. Second sentence."}),
            ])
            ctrl = Controller(
                brain,
                ui,
                actions=ActionRunner(allowlist_file=Path("nonexistent.json"), memory=UserMemory()),
                settings=brain.s,
                tts=tts,
            )
            with mock.patch.dict(sys.modules, {"sounddevice": fake_sd}):
                ctrl._run("say two sentences", threading.Event())

        # Synthesis must complete AND OutputStream must start BEFORE chat text appears
        self.assertIn("synth:First sentence.", order)
        self.assertIn("audio_stream_start", order)
        self.assertIn("reply_append:First sentence.", order)
        self.assertIn("audio_first_write", order)
        self.assertLess(order.index("synth:First sentence."), order.index("reply_append:First sentence."))
        self.assertLess(order.index("audio_stream_start"), order.index("reply_append:First sentence."))
        self.assertLess(order.index("reply_append:First sentence."), order.index("audio_first_write"))

    def test_aurora_ui_is_zero_webgl_and_exposes_bridge_api(self):
        ui_dir = Path(__file__).resolve().parents[1] / "urja" / "ui"
        html = (ui_dir / "index.html").read_text(encoding="utf-8")
        js = (ui_dir / "scene.js").read_text(encoding="utf-8")
        self.assertNotIn("three.module", js)
        self.assertNotIn("WebGLRenderer", js)
        self.assertIn("getContext('2d'", js)
        for fn in (
            "setState", "setOffline", "setBrain", "setLevel", "setTranscript",
            "setVisible", "replyBegin", "replyAppend", "replyEnd", "replyDiscard",
            "setNotice", "setSpeechReady", "setWakeStatus", "getPerf",
        ):
            self.assertIn(fn, js)
        self.assertIn('id="stage"', html)

    def test_audio_output_resilient_fallback_to_native_rate_and_stereo(self):
        from urja.speech.audio import adapt_pcm16, open_output_stream_resilient

        calls: list[tuple[int, int]] = []
        reinit_count = [0]

        class _FakeStream:
            def __init__(self, sr, ch):
                self.sr = sr
                self.ch = ch
                self.started = False

            def start(self):
                self.started = True

        def fake_output_stream(*, samplerate, channels, dtype):
            calls.append((int(samplerate), int(channels)))
            if int(samplerate) == 22050:
                raise RuntimeError("Invalid sample rate / Bluetooth HFP busy")
            return _FakeStream(samplerate, channels)

        fake_sd = types.SimpleNamespace(
            OutputStream=fake_output_stream,
            _terminate=lambda: reinit_count.__setitem__(0, reinit_count[0] + 1),
            _initialize=lambda: None,
            query_devices=lambda kind=None: {"name": "Headphones (BT)", "default_samplerate": 48000.0, "max_output_channels": 2},
        )
        st, sr, ch = open_output_stream_resilient(fake_sd, samplerate=22050, channels=1, retry_delay_s=0.0)
        self.assertTrue(st.started)
        self.assertEqual((sr, ch), (48000, 2))
        self.assertEqual(reinit_count[0], 1)
        self.assertEqual(calls, [(22050, 1), (22050, 1), (48000, 2)])

        mono = np.full(2205, 1000, dtype=np.int16)
        adapted = adapt_pcm16(mono, 22050, 48000, 2)
        self.assertEqual(adapted.shape[1], 2)
        self.assertAlmostEqual(adapted.shape[0], 4800, delta=2)

    def test_pipelined_tts_error_does_not_deadlock_and_flushes_reply(self):
        from urja.speech.tts import TTSError

        order: list[str] = []
        ui = _OrderRecordingBridge(order)
        tts = PiperTTS("fake.onnx")
        with mock.patch.object(PiperTTS, "configured", new_callable=mock.PropertyMock, return_value=True):
            tts.synthesize_chunks = lambda text: [(22050, np.full(512, 1000, dtype=np.int16))]  # type: ignore[method-assign]

            def failing_play(*a, **kw):
                raise TTSError("Audio playback failed: device busy")

            tts.play_audio_stream = failing_play  # type: ignore[method-assign]
            brain = mock.MagicMock()
            brain.s = Settings(auto_tts=True)
            # 6 sentences (> play_q maxsize=4) to verify _synth_worker never deadlocks
            sents = [f"Sentence number {i} here." for i in range(1, 7)]
            brain.ask.return_value = iter(
                [Event("route", {"route": "local", "reason": "short"})]
                + [Event("token", {"text": (" " if i else "") + s}) for i, s in enumerate(sents)]
                + [Event("done", {"route": "local", "text": " ".join(sents)})]
            )
            ctrl = Controller(
                brain,
                ui,
                actions=ActionRunner(allowlist_file=Path("nonexistent.json"), memory=UserMemory()),
                settings=brain.s,
                tts=tts,
            )
            self._controllers.append(ctrl)
            done_ev = threading.Event()

            def _go():
                ctrl._run("tell me six sentences", threading.Event())
                done_ev.set()

            th = threading.Thread(target=_go, daemon=True)
            self._threads.append(th)
            th.start()
            self.assertTrue(done_ev.wait(timeout=3.0), "Pipelined TTS deadlocked after TTSError")
            self.assertTrue(any("Audio playback failed" in x for x in order), order)
            self.assertTrue(any("Sentence number 1 here." in x for x in order), order)

    def test_tts_speech_normalizer_and_safe_sentence_splitter(self):
        from urja.controller import split_tts_buffer
        from urja.speech.tts import _for_speech

        # Markdown, UTC offsets, times, dates, units, abbreviations, URLs, and proper names
        self.assertEqual(
            _for_speech("New York uses **EST (UTC-5)** or **EDT (UTC-4)** — `live`."),
            "New York uses EST (UTC minus 5) or EDT (UTC minus 4), live.",
        )
        self.assertEqual(_for_speech("It's 3:05 PM and 12:00 AM."), "It's 3 oh 5 PM and 12 AM.")
        self.assertEqual(
            _for_speech("Alex Mercer was born on 14 Mar 1995. Ask URJA!"),
            "Alex Mercer was born on 14 March 1995. Ask Oorja!",
        )
        self.assertEqual(
            _for_speech("Speed is 50 km/h at 25°C, e.g. on roads vs. rails (https://example.com/a)."),
            "Speed is 50 kilometers per hour at 25 degrees Celsius, for example, on roads versus rails (example.com).",
        )
        self.assertEqual(_for_speech("snake_case and/or 24/7"), "snake case and or 24 7")

        # Sentence splitter must NOT chop abbreviations, domains, or bare trailing '.'
        ready, tail = split_tts_buffer("Visit google.")
        self.assertEqual((ready, tail), ([], "Visit google."))
        ready, tail = split_tts_buffer("In the U.S. Dr. Vance said e.g. Python works. Next one")
        self.assertEqual(ready, ["In the U.S. Dr. Vance said e.g. Python works."])
        self.assertEqual(tail, "Next one")
        ready, tail = split_tts_buffer("Are you sure?")
        self.assertEqual(ready, ["Are you sure?"])
        self.assertEqual(tail, "")


if __name__ == "__main__":
    unittest.main()
