"""Stage 3 & 3b tests: allowlisted apps, sites, web search, file search, controller wiring.
Run:  .\\.venv\\Scripts\\python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from urja.actions import ActionRunner, load_allowlist, parse_intent
from urja.config import Settings
from urja.controller import Controller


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

    def reply_begin(self):
        pass

    def reply_append(self, text):
        pass

    def reply_end(self):
        pass

    def reply_discard(self):
        pass

    def set_offline(self, v):
        pass


class FakeBrain:
    def __init__(self):
        self.asked = 0

    def ask(self, text, cancel=None):
        self.asked += 1
        return iter([])


class IntentTests(unittest.TestCase):
    def test_open_intents(self):
        self.assertEqual(parse_intent("open notepad"), ("open", "notepad", None))
        self.assertEqual(parse_intent("Hey Urja, launch google chrome please"), ("open", "google chrome", None))
        self.assertEqual(parse_intent("/open calc"), ("open", "calc", None))
        self.assertEqual(parse_intent("open youtube on edge"), ("open", "youtube on edge", None))

    def test_search_intents_and_browser_selection(self):
        self.assertEqual(parse_intent("search python asyncio"), ("web_search", "python asyncio", None))
        self.assertEqual(parse_intent("google python asyncio on edge"), ("web_search", "python asyncio", "edge"))
        self.assertEqual(parse_intent("look up weather today on chrome"), ("web_search", "weather today", "chrome"))
        self.assertEqual(parse_intent("search on edge"), ("web_search", "", "edge"))
        self.assertEqual(parse_intent("google"), ("web_search", "", None))

    def test_find_files_never_triggers_web_search(self):
        self.assertEqual(parse_intent("find files budget"), ("find_files", "budget", None))
        self.assertEqual(parse_intent("locate my notes.txt"), ("find_files", "notes.txt", None))
        self.assertEqual(parse_intent("/find *.pdf"), ("find_files", "*.pdf", None))
        # "search" is web only
        self.assertEqual(parse_intent("search files budget")[0], "web_search")

    def test_whisper_punctuation_whitespace_and_case_normalization(self):
        self.assertEqual(parse_intent("  Open   YouTube.  "), ("open", "youtube", None))
        self.assertEqual(parse_intent("Hey, Urja, open Gmail!"), ("open", "gmail", None))
        self.assertEqual(parse_intent("Search python asyncio."), ("web_search", "python asyncio", None))
        self.assertEqual(parse_intent("Look up   weather   on Edge?"), ("web_search", "weather", "edge"))
        self.assertEqual(parse_intent("Find files   Budget. "), ("find_files", "budget", None))

    def test_chat_not_hijacked(self):
        for q in [
            "find out why the sky is blue",
            "why is the sky blue",
            "how does wifi work",
            "find what is the capital of France",
            "hello urja",
        ]:
            self.assertIsNone(parse_intent(q), q)


class ActionRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.docs = self.root / "Docs"
        self.docs.mkdir()
        (self.docs / "budget_2026.xlsx").write_text("x")
        (self.docs / "meeting_notes.txt").write_text("x")
        sub = self.docs / "sub"
        sub.mkdir()
        (sub / "report_final.pdf").write_text("x")
        ignored = self.docs / ".git"
        ignored.mkdir()
        (ignored / "budget_secret.txt").write_text("x")
        outside = self.root / "Outside"
        outside.mkdir()
        (outside / "budget_outside.txt").write_text("x")

        # Dummy executables (only .exe allowed)
        self.fake_exe = self.root / "fakeapp.exe"
        self.fake_exe.write_bytes(b"MZ")
        self.chrome_exe = self.root / "chrome.exe"
        self.chrome_exe.write_bytes(b"MZ")
        self.edge_exe = self.root / "msedge.exe"
        self.edge_exe.write_bytes(b"MZ")
        self.fake_bat = self.root / "bad.bat"
        self.fake_bat.write_text("echo hi")

        self.cfg_path = self.root / "allowlist.json"
        self._write_cfg()

        self.launched: list[tuple] = []
        self.runner = ActionRunner(
            allowlist_file=self.cfg_path,
            launcher=lambda exe, url=None: self.launched.append((exe, url)),
        )

    def _write_cfg(self, extra: dict | None = None):
        cfg = {
            "apps": {
                "notepad": {"paths": [str(self.fake_exe)], "aliases": ["notes"]},
                "chrome": {"paths": [str(self.chrome_exe)], "aliases": ["google chrome"]},
                "edge": {"paths": [str(self.edge_exe)], "aliases": ["microsoft edge"]},
                "badscript": {"paths": [str(self.fake_bat)], "aliases": []},
            },
            "web": {
                "search_url": "https://www.google.com/search?q=",
                "browsers": ["chrome", "edge"],
            },
            "sites": {
                "youtube": "https://www.youtube.com",
                "github": "https://github.com",
                "chrome": "https://www.google.com/chrome/",
            },
            "search_roots": [str(self.docs)],
            "search_options": {
                "max_depth": 4,
                "max_results": 5,
                "ignore_dirs": [".git"],
            },
        }
        if extra:
            cfg.update(extra)
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_allowlist_valid_json(self):
        cfg = load_allowlist()
        self.assertIn("notepad", cfg["apps"])
        self.assertIsNone(cfg["_validated"]["apps_error"])
        self.assertIn("youtube", cfg["_validated"]["sites"])
        self.assertIn("you tube", cfg["_validated"]["site_aliases"])
        self.assertIn("notebed", cfg["_validated"]["app_aliases"])
        self.assertIn("calculator app", cfg["_validated"]["app_aliases"])
        self.assertIsNone(cfg["_validated"]["search_error"])
        self.assertIsNone(cfg["_validated"]["sites_error"])

    def test_open_allowlisted_app_and_alias_before_sites(self):
        res = self.runner.try_handle("open notes")
        self.assertTrue(res.handled and res.ok)
        self.assertEqual(self.launched, [(self.fake_exe.resolve(), None)])

        # "chrome" exists in both apps and sites -> apps must win with zero URL args
        self.launched.clear()
        res2 = self.runner.try_handle("open chrome")
        self.assertTrue(res2.handled and res2.ok)
        self.assertEqual(res2.kind, "open_app")
        self.assertEqual(self.launched, [(self.chrome_exe.resolve(), None)])

    def test_open_allowlisted_site_and_rejects_unknown_or_spoken_url(self):
        res = self.runner.try_handle("open youtube")
        self.assertTrue(res.handled and res.ok)
        self.assertEqual(res.kind, "open_site")
        self.assertEqual(self.launched, [(self.chrome_exe.resolve(), "https://www.youtube.com")])

        self.launched.clear()
        res2 = self.runner.try_handle("open github on edge")
        self.assertTrue(res2.handled and res2.ok)
        self.assertEqual(self.launched, [(self.edge_exe.resolve(), "https://github.com")])

        self.launched.clear()
        for bad in ["open evil", "open https://evil.com", "open example.com"]:
            r = self.runner.try_handle(bad)
            self.assertTrue(r.handled)
            self.assertFalse(r.ok)
            self.assertEqual(r.kind, "denied")
        self.assertEqual(self.launched, [])

    def test_search_percent_encoding_special_chars_and_cap(self):
        res = self.runner.try_handle('search a & b #1 "c" \'d\' %20\n\t')
        self.assertTrue(res.handled and res.ok)
        exe, url = self.launched[0]
        self.assertEqual(exe, self.chrome_exe.resolve())
        self.assertEqual(
            url,
            "https://www.google.com/search?q=a%20%26%20b%20%231%20%22c%22%20%27d%27%20%2520",
        )

        # Length capped at 200 raw chars before percent-encoding
        self.launched.clear()
        long_q = "x" * 250
        self.runner.try_handle(f"google {long_q}")
        self.assertEqual(self.launched[0][1], "https://www.google.com/search?q=" + ("x" * 200))

    def test_search_flag_like_query_stays_inside_url_single_arg(self):
        with mock.patch("urja.actions.subprocess.Popen") as popen:
            runner = ActionRunner(allowlist_file=self.cfg_path)
            res = runner.try_handle("search --incognito")
            self.assertTrue(res.handled and res.ok)
            popen.assert_called_once()
            cmd = popen.call_args.args[0]
            kwargs = popen.call_args.kwargs
            self.assertIsInstance(cmd, list)
            self.assertEqual(len(cmd), 2)
            self.assertEqual(cmd[0], str(self.chrome_exe.resolve()))
            self.assertEqual(cmd[1], "https://www.google.com/search?q=--incognito")
            self.assertIs(kwargs["shell"], False)

    def test_empty_search_refused_and_never_reaches_llm(self):
        for cmd in ["search", "google", "look up", "search   ", "search on edge"]:
            res = self.runner.try_handle(cmd)
            self.assertTrue(res.handled)
            self.assertFalse(res.ok)
            self.assertEqual(res.kind, "denied")
        self.assertEqual(self.launched, [])

    def test_browser_fallback_to_edge_and_no_os_default(self):
        self.chrome_exe.unlink()  # Chrome missing -> fallback to Edge
        res = self.runner.try_handle("look up python pathlib")
        self.assertTrue(res.handled and res.ok)
        self.assertEqual(self.launched[0][0], self.edge_exe.resolve())

        self.launched.clear()
        self.edge_exe.unlink()    # Neither exists -> fail cleanly, no OS default
        with mock.patch("os.startfile", create=True) as sf:
            res2 = self.runner.try_handle("search cats")
            self.assertTrue(res2.handled)
            self.assertFalse(res2.ok)
            sf.assert_not_called()

    def test_load_time_url_validation_disables_invalid_search_or_sites(self):
        bad_urls = [
            "http://www.google.com/search?q=",          # not https
            "https:///search?q=",                       # missing host
            "https://user:pass@google.com/search?q=",   # userinfo
            "https://user@google.com/search?q=",        # userinfo
        ]
        for bad in bad_urls:
            self._write_cfg({"web": {"search_url": bad, "browsers": ["chrome", "edge"]}})
            r = ActionRunner(allowlist_file=self.cfg_path, launcher=lambda e, u=None: self.launched.append((e, u)))
            self.assertFalse(r.search_enabled, bad)
            res = r.try_handle("search hello")
            self.assertTrue(res.handled and not res.ok)
            self.assertEqual(res.kind, "denied")

        for bad in ["http://youtube.com", "https://u@youtube.com", "https:///path"]:
            self._write_cfg({"sites": {"youtube": "https://www.youtube.com", "bad": bad}})
            r = ActionRunner(allowlist_file=self.cfg_path, launcher=lambda e, u=None: self.launched.append((e, u)))
            self.assertFalse(r.sites_enabled, bad)
            res = r.try_handle("open youtube")
            self.assertTrue(res.handled and not res.ok)
            self.assertEqual(res.kind, "denied")
        self.assertEqual(self.launched, [])

    def test_rejects_non_allowlisted_and_shell_injection(self):
        for cmd in ["open powershell", "open cmd", "open notepad && calc", "launch powershell.exe"]:
            res = self.runner.try_handle(cmd)
            self.assertTrue(res.handled)
            self.assertFalse(res.ok)
            self.assertEqual(res.kind, "denied")
        self.assertEqual(self.launched, [])

    def test_rejects_non_exe_even_if_configured(self):
        res = self.runner.try_handle("open badscript")
        self.assertTrue(res.handled)
        self.assertFalse(res.ok)
        self.assertEqual(self.launched, [])

    def test_find_files_scoped_and_ignores_git_and_outside(self):
        res = self.runner.try_handle("find files budget")
        self.assertTrue(res.handled and res.ok)
        self.assertIn("budget_2026.xlsx", res.message)
        self.assertNotIn("budget_secret.txt", res.message)
        self.assertNotIn("budget_outside.txt", res.message)

    def test_find_files_glob(self):
        res = self.runner.try_handle("/find *.pdf")
        self.assertTrue(res.handled and res.ok)
        self.assertIn("report_final.pdf", res.message)

    def test_default_launcher_uses_shell_false(self):
        with mock.patch("urja.actions.subprocess.Popen") as popen:
            runner = ActionRunner(allowlist_file=self.cfg_path)
            res = runner.try_handle("open notepad")
            self.assertTrue(res.ok)
            popen.assert_called_once()
            args, kwargs = popen.call_args
            self.assertEqual(args[0], [str(self.fake_exe.resolve())])
            self.assertIs(kwargs["shell"], False)

    def test_whisper_transcribed_actions_run_end_to_end(self):
        res = self.runner.try_handle("Open YouTube.")
        self.assertTrue(res.handled and res.ok)
        self.assertEqual(self.launched[-1], (self.chrome_exe.resolve(), "https://www.youtube.com"))

        self.launched.clear()
        res2 = self.runner.try_handle("Search python asyncio.")
        self.assertTrue(res2.handled and res2.ok)
        self.assertEqual(
            self.launched[-1],
            (self.chrome_exe.resolve(), "https://www.google.com/search?q=python%20asyncio"),
        )

    def test_controller_triggers_action_state_without_calling_brain(self):
        ui = FakeBridge()
        brain = FakeBrain()
        ctrl = Controller(brain, ui, actions=self.runner, settings=Settings(auto_tts=False))
        ctrl._run("open notepad", threading.Event())
        self.assertEqual(brain.asked, 0)
        states = [e[1] for e in ui.events if e[0] == "state"]
        self.assertEqual(states[-2:], ["idle", "action"])

    def test_builtin_clock_and_stop_phrases_never_reach_brain(self):
        import datetime

        fixed = datetime.datetime(2026, 12, 18, 15, 15, 0)
        runner = ActionRunner(allowlist_file=self.cfg_path, now_fn=lambda: fixed)
        for q in ("what time is it", "What's the time?", "Hey Urja, tell me the time."):
            res = runner.try_handle(q)
            self.assertTrue(res.handled and res.ok, q)
            self.assertEqual(res.kind, "clock")
            self.assertEqual(res.message, "It's 3:15 PM.")

        for q in ("what's the date", "What day is it?", "what is the date today"):
            res = runner.try_handle(q)
            self.assertTrue(res.handled and res.ok, q)
            self.assertEqual(res.kind, "clock")
            self.assertEqual(res.message, "Today is Friday, December 18.")

        for q in ("stop", "Never mind.", "That's all"):
            res = runner.try_handle(q)
            self.assertTrue(res.handled and res.ok, q)
            self.assertEqual(res.kind, "stop_listen")

        # Non-clock question about time still goes to brain
        self.assertFalse(runner.try_handle("what time zone is tokyo in").handled)

        ui = FakeBridge()
        brain = FakeBrain()
        ctrl = Controller(brain, ui, actions=runner, settings=Settings(auto_tts=False))
        ctrl._run("what time is it", threading.Event())
        self.assertEqual(brain.asked, 0)
        self.assertEqual(ui.events[-2], ("transcript", "urja", "It's 3:15 PM."))

    def test_tolerant_natural_phrasing_and_command_bypass_of_brain(self):
        self.assertEqual(
            parse_intent("can you search for Python basics on the browser"),
            ("web_search", "python basics", None),
        )
        self.assertEqual(
            parse_intent("Search for Python basics in the browser."),
            ("web_search", "python basics", None),
        )
        self.assertEqual(
            parse_intent("Could you please google dataclasses on Google online?"),
            ("web_search", "dataclasses", None),
        )
        self.assertEqual(
            parse_intent("I want you to look up asyncio on Edge on the web"),
            ("web_search", "asyncio", "edge"),
        )
        self.assertEqual(parse_intent("okay open notepad"), ("open", "notepad", None))
        self.assertEqual(parse_intent("Open, notepad."), ("open", "notepad", None))
        self.assertEqual(parse_intent("please launch calculator"), ("open", "calculator", None))
        self.assertEqual(parse_intent("go ahead and open up the notepad app"), ("open", "notepad", None))
        self.assertEqual(parse_intent("run notepad please"), ("open", "notepad", None))
        self.assertEqual(parse_intent("start chrome"), ("open", "chrome", None))

        # Command-looking utterances with empty/unknown targets must NEVER reach the brain
        import contextlib
        import io

        ui = FakeBridge()
        brain = FakeBrain()
        tts = mock.MagicMock()
        tts.configured = True
        ctrl = Controller(
            brain,
            ui,
            actions=self.runner,
            settings=Settings(auto_tts=True),
            tts=tts,
        )
        for utterance in (
            "can you search on the browser",
            "search",
            "google",
            "look up",
            "open",
            "launch",
            "start",
            "find files",
            "please open photoshop",
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ctrl._run(utterance, threading.Event())
            log_out = buf.getvalue()
            self.assertEqual(brain.asked, 0, utterance)
            self.assertIn("[urja-intent]", log_out, utterance)
            self.assertNotIn("-> brain", log_out, utterance)
            last_reply = [e[2] for e in ui.events if e[0] == "transcript" and e[1] == "urja"][-1]
            self.assertTrue(last_reply, utterance)
        # Spoken locally on failures/refusals too
        self.assertEqual(tts.speak.call_count, 9)

        # Verify [urja-intent] decision logging for valid actions & chat
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            ctrl._run("can you search for Python basics on the browser", threading.Event())
            ctrl._run("explain photosynthesis", threading.Event())
        out2 = buf2.getvalue()
        self.assertIn("-> web_search target='python basics'", out2)
        self.assertIn("-> brain target=''", out2)
        self.assertEqual(brain.asked, 1)

    def test_open_reports_success_only_when_launched_and_real_error_otherwise(self):
        with mock.patch("urja.actions.subprocess.Popen") as popen:
            # 1) Non-zero immediate exit -> reported as real failure, never "Opening ..."
            bad_proc = mock.MagicMock()
            bad_proc.poll.return_value = 1
            popen.return_value = bad_proc
            runner = ActionRunner(allowlist_file=self.cfg_path)
            res_fail = runner.try_handle("okay open notepad")
            self.assertTrue(res_fail.handled)
            self.assertFalse(res_fail.ok)
            self.assertIn("Could not open Notepad", res_fail.message)
            self.assertNotIn("Opening", res_fail.message)

            # 2) OSError on Popen -> real error reported
            popen.side_effect = OSError("access denied")
            res_err = runner.try_handle("okay open notepad")
            self.assertFalse(res_err.ok)
            self.assertIn("access denied", res_err.message)

            # 3) Running process (poll() is None) -> "Opening Notepad."
            popen.side_effect = None
            good_proc = mock.MagicMock()
            good_proc.poll.return_value = None
            popen.return_value = good_proc
            res_ok = runner.try_handle("okay open notepad")
            self.assertTrue(res_ok.ok)
            self.assertEqual(res_ok.message, "Opening Notepad.")

    def test_stacked_leadins_aliases_validation_stt_prompt_and_intent_reason(self):
        import contextlib
        import io
        import tempfile

        # 1) Exact stacked lead-in & trailing punctuation phrasings from spec
        self.assertEqual(
            parse_intent("can you please search for Python basics?"),
            ("web_search", "python basics", None),
        )
        self.assertEqual(
            parse_intent("okay, could you please open notepad"),
            ("open", "notepad", None),
        )
        self.assertEqual(
            parse_intent("hey, can you go ahead and launch calculator"),
            ("open", "calculator", None),
        )

        # 2) App & site exact-match aliases (no fuzzy guessing) + load-time alias validation
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            fake_np = p / "notepad.exe"
            fake_calc = p / "calc.exe"
            fake_chrome = p / "chrome.exe"
            for f in (fake_np, fake_calc, fake_chrome):
                f.write_text("x")

            cfg_file = p / "allowlist.json"
            cfg_file.write_text(json.dumps({
                "apps": {
                    "notepad": {"exe": str(fake_np), "aliases": ["note pad", "notebed", "notepat", "not pad"]},
                    "calculator": {"paths": [str(fake_calc)], "aliases": ["calc", "calculator app"]},
                    "chrome": {"paths": [str(fake_chrome)]},
                },
                "sites": {
                    "youtube": {"url": "https://www.youtube.com", "aliases": ["you tube", "yt"]},
                },
            }))

            launched: list[tuple] = []
            r = ActionRunner(allowlist_file=cfg_file, launcher=lambda e, u=None: launched.append((e, u)))
            self.assertTrue(r.apps_enabled and r.sites_enabled)

            for alias in ("notebed", "notepat", "not pad", "note pad"):
                launched.clear()
                res = r.try_handle(f"okay, could you please open {alias}")
                self.assertTrue(res.handled and res.ok, (alias, res))
                self.assertEqual(res.target, "notepad")
                self.assertEqual(launched, [(fake_np.resolve(), None)])

            res_calc = r.try_handle("hey, can you go ahead and launch calculator app")
            self.assertTrue(res_calc.handled and res_calc.ok)
            self.assertEqual(res_calc.target, "calculator")

            launched.clear()
            res_site = r.try_handle("open you tube on chrome")
            self.assertTrue(res_site.handled and res_site.ok)
            self.assertEqual(res_site.kind, "open_site")
            self.assertEqual(launched, [(fake_chrome.resolve(), "https://www.youtube.com")])

            # Close non-alias typo must NOT fuzzy-match
            res_typo = r.try_handle("open notepadd")
            self.assertTrue(res_typo.handled and not res_typo.ok)
            self.assertEqual(res_typo.kind, "denied")
            self.assertIn("no exact match", res_typo.reason)

            # Invalid aliases disable that section at load time
            bad_cfg = p / "bad_aliases.json"
            bad_cfg.write_text(json.dumps({
                "apps": {"notepad": {"exe": str(fake_np), "aliases": ["ok", ""]}},
                "sites": {"youtube": {"url": "https://www.youtube.com", "aliases": [123]}},
            }))
            r_bad = ActionRunner(allowlist_file=bad_cfg)
            self.assertFalse(r_bad.apps_enabled)
            self.assertFalse(r_bad.sites_enabled)
            self.assertFalse(r_bad.try_handle("open notepad").ok)
            self.assertFalse(r_bad.try_handle("open youtube").ok)

            # 3) Short allowlist + control-word STT prompt hint & toggle + [urja-intent] miss reasons
            hint = r.stt_prompt_hint()
            self.assertIn("Notepad", hint)
            self.assertIn("Youtube", hint)
            for cw in ("quit", "shutdown", "program", "cancel", "confirm", "research"):
                self.assertIn(cw, hint)

            ui = FakeBridge()
            brain = FakeBrain()
            stt = mock.MagicMock()
            stt.configured = True
            stt.transcribe.return_value = "tell me how to open notepad"

            ctrl_on = Controller(
                brain, ui, actions=r,
                settings=Settings(auto_tts=False, stt_prompt_enabled=True),
                stt=stt, recorder=lambda *a, **k: b"RIFF", chime=lambda: None,
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ctrl_on._listen_and_ask(threading.Event(), threading.Event())
            stt.transcribe.assert_called_with(b"RIFF", prompt=hint)
            out = buf.getvalue()
            self.assertIn("[urja-intent]", out)
            self.assertIn("-> brain", out)
            self.assertIn("command verb not at start", out)

            stt.transcribe.reset_mock()
            ctrl_off = Controller(
                brain, ui, actions=r,
                settings=Settings(auto_tts=False, stt_prompt_enabled=False),
                stt=stt, recorder=lambda *a, **k: b"RIFF", chime=lambda: None,
            )
            ctrl_off._listen_and_ask(threading.Event(), threading.Event())
            stt.transcribe.assert_called_with(b"RIFF")

    def test_pronoun_guard_asks_keeps_followup_and_reuses_prior_target(self):
        # 1) Without prior target, pronouns & fillers never execute and ask locally
        for q in ("search it", "search that", "search something", "search anything", "search for me", "look it up", "can you search it for me"):
            res = self.runner.try_handle(q)
            self.assertTrue(res.handled and not res.ok, q)
            self.assertEqual(res.kind, "denied", q)
            self.assertEqual(res.message, "Search for what?", q)
        for q in ("open it", "open that", "open something", "open one", "open anything", "open for me"):
            res = self.runner.try_handle(q)
            self.assertTrue(res.handled and not res.ok, q)
            self.assertEqual(res.message, "Open what?", q)
        for q in ("find it", "find that", "find something"):
            res = self.runner.try_handle(q)
            self.assertTrue(res.handled and not res.ok, q)
            self.assertEqual(res.message, "Find what?", q)
        self.assertEqual(self.launched, [])

        # 2) Controller follow-up loop: "search it" (no prior) -> "Search for what?" keeps window open,
        #    next turn "search python basics" succeeds, then "can you search it for me" reuses "python basics",
        #    then "stop" closes window.
        ui = FakeBridge()
        brain = FakeBrain()
        stt = mock.MagicMock()
        stt.configured = True
        stt.busy = False
        stt.transcribe.side_effect = ["search it", "search python basics", "can you search it for me", "stop"]
        rec_calls = 0

        def fake_record(stop_ev, on_level=None, **kw):
            nonlocal rec_calls
            rec_calls += 1
            return b"RIFFwav"

        ctrl = Controller(
            brain,
            ui,
            actions=self.runner,
            settings=Settings(auto_tts=False, wake_followup_idle_s=20.0),
            stt=stt,
            recorder=fake_record,
            chime=lambda: None,
            followup_tail_s=0.01,
        )
        ctrl._listen_and_ask(threading.Event(), threading.Event(), followup=True)
        self.assertEqual(brain.asked, 0)
        self.assertEqual(rec_calls, 4)
        self.assertEqual(len(self.launched), 2)
        self.assertEqual(self.launched[0][1], "https://www.google.com/search?q=python%20basics")
        self.assertEqual(self.launched[1][1], "https://www.google.com/search?q=python%20basics")

    def test_clock_natural_phrasings_and_negative_brain_cases(self):
        clock_cases = [
            "tell me what time is it",
            "can you tell me the time",
            "what's the time right now",
            "what's today's date",
        ]
        for phrase in clock_cases:
            res = self.runner.try_handle(phrase)
            self.assertTrue(res.handled and res.ok, f"Expected clock reply for {phrase!r}, got {res}")
            self.assertEqual(res.kind, "clock", f"Unexpected intent for {phrase!r}")

        negative_cases = [
            "what time did the Roman empire fall",
            "time complexity of quicksort",
            "can you please tell me what time the sun rises on mars during winter",
        ]
        for phrase in negative_cases:
            res = self.runner.try_handle(phrase)
            self.assertFalse(res.handled, f"Expected brain fallback for {phrase!r}, got {res}")

    def test_default_action_runner_caches_allowlist_and_reloads_on_edit(self):
        # Default ActionRunner() (allowlist_file=None) must load & cache cleanly without error
        default_runner = ActionRunner(launcher=lambda *a, **k: None)
        self.assertTrue(default_runner.apps_enabled)
        hint1 = default_runner.stt_prompt_hint()
        hint2 = default_runner.stt_prompt_hint()
        self.assertTrue(hint1)
        self.assertEqual(hint1, hint2)

        # Editing allowlist file updates mtime/size and invalidates cache immediately
        orig_cfg = json.loads(self.cfg_path.read_text())
        self.runner._load()
        first_cfg = self.runner._cache_cfg
        self.runner._load()
        self.assertIs(self.runner._cache_cfg, first_cfg)

        orig_cfg["sites"]["example"] = "https://example.com"
        self.cfg_path.write_text(json.dumps(orig_cfg))
        reloaded = self.runner._load()
        self.assertIn("example", reloaded["_validated"]["sites"])

    def test_world_clock_dst_cross_day_and_negative_cases(self):
        import datetime

        # Winter UTC: 2026-12-18 18:35 UTC -> NY 1:35 PM EST (same day as UTC), IST Dec 19 00:05 (+5:30)
        ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
        winter_ist = datetime.datetime(2026, 12, 19, 0, 5, tzinfo=ist)
        r_winter = ActionRunner(allowlist_file=self.cfg_path, now_fn=lambda: winter_ist)

        res_ny = r_winter.try_handle("what time is it in new york")
        self.assertTrue(res_ny.handled and res_ny.ok)
        self.assertEqual(res_ny.kind, "clock")
        self.assertIn("New York", res_ny.message)
        self.assertIn("1:35 PM", res_ny.message)
        self.assertIn("Friday, December 18", res_ny.message)  # cross-day note!
        self.assertIn("Eastern Standard Time", res_ny.message)

        res_tok = r_winter.try_handle("tell me the time in tokyo")
        self.assertTrue(res_tok.handled and res_tok.ok)
        self.assertIn("3:35 AM", res_tok.message)
        self.assertIn("Japan Standard Time", res_tok.message)
        self.assertNotIn("December 18", res_tok.message)      # same calendar day (Dec 19)

        # Summer UTC: 2026-07-15 16:00 UTC -> NY 12:00 PM EDT (DST active), London 5:00 PM BST
        summer_utc = datetime.datetime(2026, 7, 15, 16, 0, tzinfo=datetime.timezone.utc)
        r_summer = ActionRunner(allowlist_file=self.cfg_path, now_fn=lambda: summer_utc)
        res_ny_dst = r_summer.try_handle("what's the time in New York right now?")
        self.assertTrue(res_ny_dst.handled and res_ny_dst.ok)
        self.assertIn("12:00 PM", res_ny_dst.message)
        self.assertIn("Eastern Daylight Time", res_ny_dst.message)

        res_lon_dst = r_summer.try_handle("current time in London")
        self.assertTrue(res_lon_dst.handled and res_lon_dst.ok)
        self.assertIn("5:00 PM", res_lon_dst.message)
        self.assertIn("British Summer Time", res_lon_dst.message)

        # Unknown city replies deterministically instead of making the LLM guess dates
        res_unk = r_winter.try_handle("what time is it in Timbuktu")
        self.assertTrue(res_unk.handled)
        self.assertFalse(res_unk.ok)
        self.assertIn("don't have the timezone", res_unk.message)

        # Historical / non-current-time questions still go to brain
        for q in (
            "what time did the stock market crash in new york",
            "what time zone is tokyo in",
            "time complexity in python",
        ):
            self.assertFalse(r_winter.try_handle(q).handled, q)


if __name__ == "__main__":
    unittest.main()
