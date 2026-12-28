"""Unit tests for voice-to-Notepad note writer (all model & launcher calls mocked).

Run:  .\\.venv\\Scripts\\python -m unittest discover -s tests -v
"""
from __future__ import annotations

import datetime
import json
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from urja.actions import ActionRunner
from urja.brain.cloud import CloudRateLimited
from urja.config import Settings
from urja.controller import Controller
from urja.logging_utils import close_file_logger, configure_file_logger
from urja.notes import (
    ALLOWED_EXTENSIONS,
    BLOCKED_EXTENSIONS,
    NoteWriter,
    build_note_messages,
    clean_generated_text,
    create_note_file,
    detect_repetition,
    infer_extension,
    looks_like_restart,
    parse_write_intent,
    rename_to_partial,
    sanitize_slug,
    trim_overlap,
    verify_contained,
)


class _UIStub:
    def __init__(self):
        self.events: list[tuple] = []
        self.progress: list[tuple[float, int]] = []

    def set_state(self, s):
        self.events.append(("state", s))

    def set_brain(self, b):
        self.events.append(("brain", b))

    def set_transcript(self, who, text):
        self.events.append(("transcript", who, text))

    def set_notice(self, text):
        self.events.append(("notice", text))

    def set_level(self, lvl):
        pass

    def set_offline(self, v):
        pass

    def set_speech_ready(self, v):
        pass

    def set_wake_status(self, st):
        self.events.append(("wake", st))

    def set_writing_progress(self, sec, chars):
        self.progress.append((sec, chars))

    def reply_begin(self):
        pass

    def reply_append(self, t):
        self.events.append(("reply_append", t))

    def reply_end(self):
        pass

    def reply_discard(self):
        pass


class _FakeCloud:
    def __init__(self, rounds=None, exc=None, available=True):
        self.available = available
        self._rounds = list(rounds or [])
        self._exc = exc
        self.calls: list[dict] = []

    def generate_round(self, messages, cancel, *, max_tokens=1500, round_timeout_s=45.0, temperature=0.4, on_chunk=None):
        self.calls.append({"messages": messages, "max_tokens": max_tokens, "timeout": round_timeout_s})
        if self._exc is not None:
            raise self._exc
        idx = len(self.calls) - 1
        txt, fr = self._rounds[idx] if idx < len(self._rounds) else ("", "stop")
        if on_chunk and txt:
            on_chunk(txt)
        return txt, fr


class _FakeLocal:
    def __init__(self, rounds=None, exc=None):
        self._rounds = list(rounds or [])
        self._exc = exc
        self.calls: list[dict] = []

    def generate_round(self, messages, cancel, *, num_ctx=4096, num_predict=1500, round_timeout_s=120.0, temperature=0.4, on_chunk=None):
        self.calls.append({"messages": messages, "num_ctx": num_ctx, "num_predict": num_predict})
        if self._exc is not None:
            raise self._exc
        idx = len(self.calls) - 1
        txt, dr = self._rounds[idx] if idx < len(self._rounds) else ("", "stop")
        if on_chunk and txt:
            on_chunk(txt)
        return txt, dr


class NoteIntentAndSafetyTests(unittest.TestCase):
    def test_intent_phrases_and_near_misses(self):
        # Positive writing requests
        w1 = parse_write_intent("can you please write a C program for adding two numbers")
        self.assertIsNotNone(w1)
        assert w1 is not None
        self.assertEqual((w1.kind, w1.ext, w1.needs_clarification, w1.force_local), ("code", ".c", False, False))

        w2 = parse_write_intent("make a schedule for tomorrow: gym at 6, classes 9 to 3")
        self.assertIsNotNone(w2)
        assert w2 is not None
        self.assertEqual((w2.kind, w2.ext, w2.needs_clarification), ("schedule", ".txt", False))

        w3 = parse_write_intent("plan my day")
        self.assertIsNotNone(w3)
        assert w3 is not None
        self.assertEqual(w3.kind, "schedule")
        self.assertTrue(w3.needs_clarification)
        self.assertIn("tasks and times", w3.clarification_question.lower())

        w4 = parse_write_intent("write a leave application")
        self.assertIsNotNone(w4)
        assert w4 is not None
        self.assertEqual((w4.kind, w4.ext, w4.needs_clarification), ("letter", ".txt", False))

        w5 = parse_write_intent("draft a shopping list in notepad")
        self.assertIsNotNone(w5)
        assert w5 is not None
        self.assertEqual(w5.ext, ".txt")

        w6 = parse_write_intent("write a python script privately to sort numbers")
        self.assertIsNotNone(w6)
        assert w6 is not None
        self.assertTrue(w6.force_local)
        self.assertEqual(w6.ext, ".py")

        # Near-misses and plain questions MUST NOT match
        for non_write in (
            "what is a pointer",
            "how do I write a C program",
            "make it louder",
            "make it quieter",
            "make sense",
            "make sure you listen",
            "write down my wake word",
            "open notepad",
            "create an alarm for 6 am",
            "make a phone call",
        ):
            self.assertIsNone(parse_write_intent(non_write), f"Should NOT match write intent: {non_write!r}")

    def test_extension_mapping_and_blocked_extensions(self):
        cases = {
            "write a C program for adding two numbers": ".c",
            "write a C++ program for quicksort": ".cpp",
            "write a Python script for fibonacci": ".py",
            "write a Java class for a bank account": ".java",
            "create an HTML page for my portfolio": ".html",
            "write CSS for a dark navbar": ".css",
            "generate a SQL query for top customers": ".sql",
            "draft a markdown readme": ".md",
            "make a schedule for tomorrow": ".txt",
            "write a leave application": ".txt",
        }
        for phrase, expected in cases.items():
            self.assertEqual(infer_extension(phrase), expected, phrase)

        # Blocked extensions & script languages MUST always map to .txt
        for blocked in (
            "write a batch script foo.bat",
            "create run.cmd",
            "write a powershell script deploy.ps1",
            "write test.vbs",
            "generate app.exe",
            "create shortcut.lnk",
            "write fix.reg",
            "write a javascript file app.js",
            "write helper.hta",
            "create saver.scr",
            "build installer.msi",
        ):
            ext = infer_extension(blocked)
            self.assertEqual(ext, ".txt", blocked)
            self.assertNotIn(ext, BLOCKED_EXTENSIONS)
            self.assertIn(ext, ALLOWED_EXTENSIONS)

    def test_slug_sanitizing_exclusive_create_and_containment(self):
        self.assertEqual(sanitize_slug("../../x"), "x")
        self.assertEqual(sanitize_slug("CON"), "note")
        self.assertEqual(sanitize_slug("NUL"), "note")
        self.assertEqual(sanitize_slug("COM1"), "note")
        long_slug = sanitize_slug("a " * 60 + "very long filename with symbols !@#$%^&*()")
        self.assertLessEqual(len(long_slug), 40)
        self.assertRegex(long_slug, r"^[a-z0-9-]+$")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "URJA Notes"
            fixed_now = datetime.datetime(2026, 12, 19, 14, 35)
            p1 = create_note_file(root, "add two numbers", ".c", "int main(){return 0;}\n", now=fixed_now)
            p2 = create_note_file(root, "add two numbers", ".c", "int main(){return 1;}\n", now=fixed_now)
            self.assertEqual(p1.name, "urja-20261219-1435-add-two-numbers.c")
            self.assertEqual(p2.name, "urja-20261219-1435-add-two-numbers-2.c")
            # Exclusive creation preserved original file intact
            self.assertIn("return 0", p1.read_text(encoding="utf-8"))
            self.assertIn("return 1", p2.read_text(encoding="utf-8"))

            # Partial rename never overwrites and stays inside root
            pp = rename_to_partial(p1, root)
            self.assertEqual(pp.name, "urja-20261219-1435-add-two-numbers-partial.c")
            self.assertFalse(p1.exists())
            self.assertTrue(pp.exists())

            # Path containment rejects traversal and blocked extensions
            with self.assertRaises(ValueError):
                verify_contained(root / ".." / "escape.txt", root)
            with self.assertRaises(ValueError):
                verify_contained(root / "evil.bat", root)

        # Controlled Folder Access fallback when Documents\URJA Notes raises OSError
        from urja.notes import notes_dir
        with tempfile.TemporaryDirectory() as td:
            fake_docs = Path(td) / "protected_docs"
            fake_appdata = Path(td) / "appdata"
            with (
                mock.patch("urja.notes.documents_dir", return_value=fake_docs),
                mock.patch("urja.notes.user_dir", return_value=fake_appdata),
                mock.patch("pathlib.Path.mkdir", side_effect=[FileNotFoundError("Controlled Folder Access"), None]),
            ):
                resolved_root = notes_dir()
            self.assertEqual(resolved_root, fake_appdata / "Notes")

    def test_date_passed_into_prompt_and_fence_cleanup(self):
        intent = parse_write_intent("make a schedule for tomorrow: gym at 6")
        assert intent is not None
        now = datetime.datetime(2026, 12, 19, 14, 30)
        msgs = build_note_messages(intent, now=now)
        sys_prompt = msgs[0]["content"]
        self.assertIn("Saturday, December 19, 2026", sys_prompt)
        self.assertIn("Sunday, December 20, 2026", sys_prompt)
        self.assertIn("suggestion", sys_prompt.lower())

        dirty = "Here is your C program:\n\n```c\n#include <stdio.h>\nint main() { return 0; }\n```\n\nLet me know if you need more!"
        self.assertEqual(clean_generated_text(dirty, ".c"), "#include <stdio.h>\nint main() { return 0; }")

    def test_notepad_launched_as_list_shell_false_single_arg_and_contained(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "URJA Notes"
            fake_np = Path(td) / "notepad.exe"
            fake_np.write_bytes(b"")
            note = create_note_file(root, "demo", ".txt", "hello\n")
            outside = Path(td) / "outside.txt"
            outside.write_text("nope", encoding="utf-8")
            cfg = Path(td) / "allowlist.json"
            cfg.write_text(json.dumps({
                "apps": {"notepad": {"paths": [str(fake_np)]}},
                "browsers": [],
                "web": {"search_url": "https://www.google.com/search?q="},
                "sites": {},
                "search_roots": [],
            }), encoding="utf-8")

            runner = ActionRunner(allowlist_file=cfg)
            with mock.patch("subprocess.Popen") as popen:
                res = runner.open_file_in_notepad(note, root)
                self.assertTrue(res.ok, res)
                popen.assert_called_once()
                args, kwargs = popen.call_args
                argv = args[0]
                self.assertIsInstance(argv, list)
                self.assertEqual(len(argv), 2)
                self.assertEqual(Path(argv[0]), fake_np.resolve())
                self.assertEqual(Path(argv[1]), note.resolve())
                self.assertIs(kwargs.get("shell"), False)

                # Outside path MUST be rejected before Popen
                popen.reset_mock()
                bad = runner.open_file_in_notepad(outside, root)
                self.assertFalse(bad.ok)
                popen.assert_not_called()


class NoteWriterGenerationTests(unittest.TestCase):
    def test_continuation_overlap_trim_and_restart_discard(self):
        self.assertEqual(trim_overlap("line1\nline2\nline3", "line2\nline3\nline4\nline5"), "line4\nline5")
        self.assertTrue(looks_like_restart("#include <stdio.h>\nint main() {\n    int a = 1;\n    return 0;\n}", "#include <stdio.h>\nint main() {\n    int a = 1;"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Case A: finish_reason="length" -> clean continuation with overlap trimmed
            cloud = _FakeCloud(rounds=[
                ("line 1\nline 2\nline 3", "length"),
                ("line 2\nline 3\nline 4\nline 5", "stop"),
            ])
            local = _FakeLocal()
            writer = NoteWriter(Settings(note_use_cloud=True), cloud, local, notes_root=root)
            intent = parse_write_intent("write a note about testing")
            assert intent is not None
            res = writer.run(intent, threading.Event())
            self.assertTrue(res.ok)
            self.assertFalse(res.partial)
            self.assertEqual(res.rounds, 2)
            self.assertEqual(res.stop_reason, "done")
            assert res.file_path is not None
            self.assertEqual(res.file_path.read_text(encoding="utf-8").strip(), "line 1\nline 2\nline 3\nline 4\nline 5")

            # Case B: continuation restarts from the top -> discarded & renamed -partial
            body = "Header line of the document\nSecond unique line here\nThird line of body text"
            cloud2 = _FakeCloud(rounds=[
                (body, "length"),
                ("Header line of the document\nSecond unique line here\nRestarted again", "stop"),
            ])
            writer2 = NoteWriter(Settings(note_use_cloud=True), cloud2, local, notes_root=root)
            res2 = writer2.run(intent, threading.Event())
            self.assertTrue(res2.partial)
            self.assertEqual(res2.stop_reason, "restart")
            assert res2.file_path is not None
            self.assertIn("-partial", res2.filename)
            self.assertNotIn("Restarted again", res2.file_path.read_text(encoding="utf-8"))

    def test_caps_repetition_low_novelty_and_partial_rename(self):
        self.assertTrue(detect_repetition("a\na\na\na\n"))
        self.assertTrue(detect_repetition("x\ny\nz\nx\ny\nz\n"))
        self.assertFalse(detect_repetition("a\nb\nc\nd\n"))

        intent = parse_write_intent("write a note about planets")
        assert intent is not None

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Max rounds cap
            cloud_r = _FakeCloud(rounds=[(f"Unique paragraph {i} with content.", "length") for i in range(5)])
            w_r = NoteWriter(Settings(note_max_rounds=2), cloud_r, _FakeLocal(), notes_root=root)
            res_r = w_r.run(intent, threading.Event())
            self.assertTrue(res_r.partial)
            self.assertEqual(res_r.stop_reason, "max-rounds")
            self.assertEqual(res_r.rounds, 2)
            self.assertIn("-partial", res_r.filename)

            # 2) Max chars cap
            cloud_c = _FakeCloud(rounds=[("x" * 1200, "stop")])
            w_c = NoteWriter(Settings(note_max_chars=500), cloud_c, _FakeLocal(), notes_root=root)
            res_c = w_c.run(intent, threading.Event())
            self.assertTrue(res_c.partial)
            self.assertEqual(res_c.stop_reason, "max-chars")
            self.assertLessEqual(res_c.chars, 500)
            self.assertIn("-partial", res_c.filename)

            # 3) Repetition stop (4 consecutive repeated lines)
            cloud_rep = _FakeCloud(rounds=[("Good line\nRepeat\nRepeat\nRepeat\nRepeat\n", "stop")])
            w_rep = NoteWriter(Settings(), cloud_rep, _FakeLocal(), notes_root=root)
            res_rep = w_rep.run(intent, threading.Event())
            self.assertTrue(res_rep.partial)
            self.assertEqual(res_rep.stop_reason, "repetition")
            self.assertIn("-partial", res_rep.filename)

            # 4) Low novelty (<10% new content on continuation)
            base_lines = "\n".join(f"Line number {i} with detailed text here." for i in range(1, 15))
            cloud_nov = _FakeCloud(rounds=[
                (base_lines, "length"),
                (base_lines[30:] + "\nTiny.", "stop"),
            ])
            w_nov = NoteWriter(Settings(), cloud_nov, _FakeLocal(), notes_root=root)
            res_nov = w_nov.run(intent, threading.Event())
            self.assertTrue(res_nov.partial)
            self.assertIn(res_nov.stop_reason, ("low-novelty", "restart"))
            self.assertIn("-partial", res_nov.filename)

            # 5) Max seconds cap
            cloud_sec = _FakeCloud(rounds=[("First part.", "length"), ("Second part.", "stop")])
            w_sec = NoteWriter(Settings(note_max_seconds=0.01), cloud_sec, _FakeLocal(), notes_root=root)
            orig_gen = cloud_sec.generate_round

            def slow_gen(*a, **kw):
                time.sleep(0.03)
                return orig_gen(*a, **kw)

            cloud_sec.generate_round = slow_gen  # type: ignore[method-assign]
            res_sec = w_sec.run(intent, threading.Event())
            self.assertTrue(res_sec.partial)
            self.assertEqual(res_sec.stop_reason, "max-seconds")
            self.assertIn("-partial", res_sec.filename)

    def test_privately_forces_local_and_429_falls_back_to_local(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) "privately" forces local with per-request num_ctx=4096; cloud NEVER called
            cloud1 = _FakeCloud(rounds=[("cloud code", "stop")], available=True)
            local1 = _FakeLocal(rounds=[("#include <stdio.h>\nint main(){return 0;}", "stop")])
            writer1 = NoteWriter(Settings(note_use_cloud=True, note_local_num_ctx=4096), cloud1, local1, notes_root=root)
            intent_priv = parse_write_intent("write a C program for adding two numbers privately")
            assert intent_priv is not None
            res1 = writer1.run(intent_priv, threading.Event())
            self.assertTrue(res1.ok)
            self.assertEqual(res1.brain, "local")
            self.assertEqual(len(cloud1.calls), 0)
            self.assertEqual(len(local1.calls), 1)
            self.assertEqual(local1.calls[0]["num_ctx"], 4096)

            # 2) Cloud HTTP 429 falls back once to local (no cloud retry loop)
            cloud2 = _FakeCloud(exc=CloudRateLimited("HTTP 429 rate limited"), available=True)
            local2 = _FakeLocal(rounds=[("int main(){return 0;}", "stop")])
            writer2 = NoteWriter(Settings(note_use_cloud=True), cloud2, local2, notes_root=root)
            intent_pub = parse_write_intent("write a C program for adding two numbers")
            assert intent_pub is not None
            res2 = writer2.run(intent_pub, threading.Event())
            self.assertTrue(res2.ok)
            self.assertEqual(res2.brain, "local")
            self.assertEqual(len(cloud2.calls), 1)
            self.assertEqual(len(local2.calls), 1)


class ControllerNoteFlowTests(unittest.TestCase):
    def setUp(self):
        self._controllers: list[Controller] = []
        self._threads: list[threading.Thread] = []

    def tearDown(self):
        for c in self._controllers:
            c.shutdown()
        for th in self._threads:
            if th.is_alive():
                th.join(timeout=2.0)
        close_file_logger()

    def test_clarifying_question_followup_no_spoken_code_and_private_logging(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "URJA Notes"
            log_dir = Path(td) / "logs"
            log_file = configure_file_logger(log_dir, max_bytes=65536, backup_count=2)
            try:
                ui = _UIStub()
                spoken: list[str] = []

                class _FakeTTS:
                    configured = True

                    def speak(self, text, cancel, on_level=None, on_start=None):
                        if on_start:
                            on_start()
                        spoken.append(text)

                fake_np = Path(td) / "notepad.exe"
                fake_np.write_bytes(b"")
                cfg = Path(td) / "allowlist.json"
                cfg.write_text(json.dumps({
                    "apps": {"notepad": {"paths": [str(fake_np)]}},
                    "browsers": [], "web": {"search_url": "https://www.google.com/search?q="},
                    "sites": {}, "search_roots": [],
                }), encoding="utf-8")

                launched: list[tuple] = []
                runner = ActionRunner(allowlist_file=cfg, launcher=lambda exe, arg=None: launched.append((exe, arg)))
                secret_code = "#include <stdio.h>\n/* SUPER_SECRET_CODE_BODY */\nint main(){return 0;}"
                cloud = _FakeCloud(rounds=[(secret_code, "stop")])
                local = _FakeLocal()
                s = Settings(auto_tts=True, note_use_cloud=True)
                writer = NoteWriter(s, cloud, local, notes_root=root)

                brain = mock.MagicMock()
                brain.s = s
                brain.cloud = cloud
                brain.local = local
                ctrl = Controller(brain, ui, actions=runner, settings=s, tts=_FakeTTS(), note_writer=writer)
                self._controllers.append(ctrl)

                # Step 1: bare "plan my day" -> asks ONE clarifying question, does NOT call model yet
                ctrl._process_text("plan my day", threading.Event())
                self.assertEqual(len(cloud.calls), 0)
                self.assertTrue(any("tasks and times" in x.lower() for x in spoken), spoken)

                # Step 2: follow-up turn supplies tasks & times -> generates, opens Notepad, speaks ONLY short feedback
                spoken.clear()
                ctrl._process_text("gym at 6 and classes 9 to 3 secret_user_task", threading.Event())
                self.assertEqual(len(cloud.calls), 1)
                self.assertEqual(len(launched), 1)
                self.assertEqual(spoken[0], "On it.")
                self.assertTrue(spoken[-1].startswith("Done. I wrote urja-"))
                self.assertIn("opened it in Notepad", spoken[-1])

                # Generated code/body MUST NEVER be spoken, displayed, or logged!
                all_spoken = " ".join(spoken)
                all_ui = " ".join(str(e) for e in ui.events)
                log_text = log_file.read_text(encoding="utf-8")
                self.assertNotIn("SUPER_SECRET_CODE_BODY", all_spoken)
                self.assertNotIn("SUPER_SECRET_CODE_BODY", all_ui)
                self.assertNotIn("SUPER_SECRET_CODE_BODY", log_text)
                self.assertNotIn("secret_user_task", log_text)
                self.assertIn("[urja-note]", log_text)
                self.assertIn("stop=done", log_text)
                self.assertIn(("state", "writing"), ui.events)
            finally:
                close_file_logger()

    def test_cancel_writing_and_busy_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "URJA Notes"
            ui = _UIStub()
            started = threading.Event()
            finished = threading.Event()

            class _SlowCloud:
                available = True

                def generate_round(self, messages, cancel, **kw):
                    started.set()
                    if kw.get("on_chunk"):
                        kw["on_chunk"]("Partial draft line one.\n")
                    cancel.wait(timeout=3.0)
                    return "Partial draft line one.\n", "canceled"

            fake_np = Path(td) / "notepad.exe"
            fake_np.write_bytes(b"")
            cfg = Path(td) / "allowlist.json"
            cfg.write_text(json.dumps({
                "apps": {"notepad": {"paths": [str(fake_np)]}},
                "browsers": [], "web": {"search_url": "https://www.google.com/search?q="},
                "sites": {}, "search_roots": [],
            }), encoding="utf-8")
            launched: list[tuple] = []
            runner = ActionRunner(allowlist_file=cfg, launcher=lambda exe, arg=None: launched.append((exe, arg)))
            s = Settings(auto_tts=False, note_use_cloud=True)
            writer = NoteWriter(s, _SlowCloud(), _FakeLocal(), notes_root=root)
            brain = mock.MagicMock()
            brain.s = s
            brain.cloud = writer.cloud
            brain.local = writer.local
            rec_calls = [0]
            ctrl = Controller(
                brain, ui, actions=runner, settings=s,
                tts=mock.MagicMock(configured=False),
                recorder=lambda *a, **kw: (rec_calls.__setitem__(0, rec_calls[0] + 1), b"")[1],
                note_writer=writer,
            )
            self._controllers.append(ctrl)

            def _job():
                try:
                    ctrl._process_text("write a note about cancel test", threading.Event())
                finally:
                    finished.set()

            th = threading.Thread(target=_job, daemon=True)
            self._threads.append(th)
            th.start()
            self.assertTrue(started.wait(timeout=2.0))
            self.assertTrue(ctrl.is_writing)

            # Second write request says busy; new voice turn does NOT start mid-job
            ctrl.ask("write another note")
            ctrl.toggle_listen()
            ctrl.on_wake()
            self.assertEqual(rec_calls[0], 0)
            self.assertTrue(any("already writing" in str(e).lower() for e in ui.events))

            # Cancel writing -> stops cleanly and saves -partial file
            self.assertTrue(ctrl.cancel_writing())
            self.assertTrue(finished.wait(timeout=3.0))
            self.assertFalse(ctrl.is_writing)
            self.assertEqual(len(launched), 1)
            self.assertIn("-partial", Path(launched[0][1]).name)


if __name__ == "__main__":
    unittest.main()
