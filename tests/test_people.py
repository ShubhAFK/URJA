"""Feature tests: local privacy-isolated people memory (people.json).

Covers alias matrix with lead-ins/Whisper punctuation, public-figure and unknown near-misses,
ambiguity ("Which one?") + follow-up, missing/corrupt files, frozen exe path resolution,
spoken vs displayed text, zero-leakage logging, opt-in STT hint, and git untracked check.
Run:  .\\.venv\\Scripts\\python -m unittest tests.test_people -v
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from urja.actions import ActionRunner
from urja.brain import Brain
from urja.config import Settings, load_settings
from urja.controller import Controller
from urja.logging_utils import close_file_logger, configure_file_logger
from urja.people import PeopleStore, load_people, people_path

REPO_ROOT = Path(__file__).resolve().parents[1]


class _UIStub:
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
        self.events.append(("level", float(lvl)))

    def set_offline(self, v):
        self.events.append(("offline", v))

    def set_speech_ready(self, v):
        self.events.append(("speech_ready", v))

    def set_visible(self, v):
        self.events.append(("visible", bool(v)))

    def set_wake_status(self, st):
        self.events.append(("wake", st))

    def reply_begin(self):
        self.events.append(("reply_begin",))

    def reply_append(self, t):
        self.events.append(("reply_append", t))

    def reply_end(self):
        self.events.append(("reply_end",))

    def reply_discard(self):
        self.events.append(("reply_discard",))


class _FakeTTS:
    configured = True

    def __init__(self, spoken: list[str]):
        self.spoken = spoken

    def speak(self, text, cancel, on_level=None, on_start=None):  # noqa: ARG002
        if on_start:
            on_start()
        self.spoken.append(text)


def _sample_people_payload() -> dict:
    return {
        "people": [
            {
                "id": "jordan_vance",
                "display_name": "Jordan Vance",
                "aliases": ["jordan", "jorden", "jordan vance"],
                "text": "DISPLAY_SECRET_JORDAN_TEXT (B.Com, Maple Street).",
                "spoken": "SPOKEN_SECRET_JORDAN_VOICE Bachelor of Commerce, Maple Street.",
            },
            {
                "id": "samir_patel",
                "display_name": "Samir Patel",
                "aliases": ["samir", "sameer", "samir patel"],
                "text": "DISPLAY_SECRET_SAMIR_TEXT (B.Tech, Oak Avenue).",
                "spoken": "SPOKEN_SECRET_SAMIR_VOICE Bachelor of Technology, Oak Avenue.",
            },
            {
                "id": "alex_rao",
                "display_name": "Alex Rao",
                "aliases": ["alex", "alex rao"],
                "text": "Alex Rao display answer.",
                "spoken": "Alex Rao spoken answer.",
            },
            {
                "id": "alex_sen",
                "display_name": "Alex Sen",
                "aliases": ["alex", "alex sen"],
                "text": "Alex Sen display answer.",
                "spoken": "Alex Sen spoken answer.",
            },
        ]
    }


class PeopleStoreAndIntentTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self._pfile = Path(self._td.name) / "people.json"
        self._pfile.write_text(json.dumps(_sample_people_payload()), encoding="utf-8")
        self.store = PeopleStore(self._pfile)

    def tearDown(self):
        self._td.cleanup()

    def test_alias_matrix_with_leadins_whisper_variants_and_punctuation(self):
        jordan_queries = [
            "who is jordan",
            "Who is Jordan?",
            "Who's jorden.",
            "who’s jordan vance?",
            "whos jorden",
            "tell me about jordan",
            "can you please tell me about jorden?",
            "okay, could you please tell me about Jordan Vance!",
            "hey urja, what do you know about jordan vance?",
            "what do you know about jorden please",
            "just tell me about jordan.",
        ]
        for q in jordan_queries:
            with self.subTest(q=q):
                hit = self.store.lookup(q)
                self.assertIsNotNone(hit, q)
                self.assertEqual(hit.kind, "hit", q)
                self.assertEqual(hit.person.id, "jordan_vance", q)

        samir_queries = [
            "who is samir",
            "Who's Sameer?",
            "can you tell me about Samir Patel.",
            "please what do you know about sameer?",
            "okay, hey urja, who is samir patel please",
        ]
        for q in samir_queries:
            with self.subTest(q=q):
                hit = self.store.lookup(q)
                self.assertIsNotNone(hit, q)
                self.assertEqual(hit.kind, "hit", q)
                self.assertEqual(hit.person.id, "samir_patel", q)

    def test_near_misses_public_figures_and_unknown_names_fall_through(self):
        near_misses = [
            "who is the president",
            "who is Albert Einstein",
            "who is jordan vance the actor",
            "tell me about jordan vance movies",
            "what do you know about jordan vance film career",
            "who is jordan vance politician",
            "who is samir actor",
            "tell me about a movie starring jordan",
            "where does jordan live",
            "is jordan my friend",
            "who is jordan's brother",
            "jordan",
            "tell me a joke",
        ]
        for q in near_misses:
            with self.subTest(q=q):
                self.assertIsNone(self.store.lookup(q), q)

    def test_ambiguity_lookup_and_disambiguation(self):
        hit = self.store.lookup("can you please tell me about Alex?")
        self.assertIsNotNone(hit)
        self.assertEqual(hit.kind, "ambiguous")
        self.assertEqual(len(hit.candidates), 2)

        self.assertEqual(self.store.resolve_disambiguation("Alex Rao", hit.candidates).id, "alex_rao")
        self.assertEqual(self.store.resolve_disambiguation("I meant Sen", hit.candidates).id, "alex_sen")
        self.assertEqual(self.store.resolve_disambiguation("the first one", hit.candidates).id, "alex_rao")
        self.assertEqual(self.store.resolve_disambiguation("second", hit.candidates).id, "alex_sen")
        self.assertIsNone(self.store.resolve_disambiguation("someone else", hit.candidates))

    def test_missing_file_created_from_template_and_corrupt_file_safe(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "people.json"
            self.assertFalse(missing.exists())
            entries = load_people(missing, create_if_missing=True)
            self.assertEqual(entries, ())
            self.assertTrue(missing.is_file(), "missing people.json should be created from template")
            parsed = json.loads(missing.read_text(encoding="utf-8"))
            self.assertEqual(parsed.get("people"), [])

            # Corrupt JSON must not crash
            corrupt = Path(td) / "corrupt.json"
            corrupt.write_text("{broken json!!!", encoding="utf-8")
            self.assertEqual(load_people(corrupt, create_if_missing=False), ())
            st_corrupt = PeopleStore(corrupt, create_if_missing=False)
            self.assertIsNone(st_corrupt.lookup("who is jordan"))

            # Wrong JSON structure (list instead of dict) must not crash
            wrong = Path(td) / "wrong.json"
            wrong.write_text("[]", encoding="utf-8")
            self.assertEqual(load_people(wrong, create_if_missing=False), ())

    def test_frozen_exe_resolves_people_json_next_to_exe(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe = root / "URJA.exe"
            exe.write_bytes(b"")
            with (
                mock.patch.object(sys, "frozen", True, create=True),
                mock.patch.object(sys, "executable", str(exe)),
                mock.patch("urja.people.user_dir", return_value=root / "appdata_empty"),
            ):
                self.assertEqual(people_path(), root.resolve() / "people.json")


class PeopleControllerPrivacyAndGitTests(unittest.TestCase):
    def setUp(self):
        self._controllers: list[Controller] = []

    def tearDown(self):
        for c in self._controllers:
            c.shutdown()
        close_file_logger()

    def test_spoken_vs_displayed_no_llm_no_content_logged_and_ambiguity_followup(self):
        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "people.json"
            pfile.write_text(json.dumps(_sample_people_payload()), encoding="utf-8")
            log_file = configure_file_logger(Path(td) / "logs", max_bytes=65536, backup_count=1)
            try:
                store = PeopleStore(pfile)
                ui = _UIStub()
                spoken: list[str] = []
                brain = mock.MagicMock()
                s = Settings(auto_tts=True, log_command_transcripts=True, people_in_stt_hint=False)
                brain.s = s
                brain.ask.side_effect = AssertionError("LLM must never be called for people-memory hit")

                ctrl = Controller(
                    brain,
                    ui,
                    actions=ActionRunner(allowlist_file=Path("nonexistent.json")),
                    settings=s,
                    tts=_FakeTTS(spoken),
                    people=store,
                )
                self._controllers.append(ctrl)

                # 1) Direct hit: displays text, speaks spoken, NEVER calls LLM, NEVER logs name/answer
                ctrl._process_text("Can you please tell me about Jorden?", threading.Event())
                self.assertEqual(spoken[-1], "SPOKEN_SECRET_JORDAN_VOICE Bachelor of Commerce, Maple Street.")
                self.assertIn(("transcript", "urja", "DISPLAY_SECRET_JORDAN_TEXT (B.Com, Maple Street)."), ui.events)
                brain.ask.assert_not_called()

                # 2) Ambiguous alias asks "Which one?", follow-up selects the right person
                ctrl._process_text("who is alex", threading.Event())
                self.assertEqual(spoken[-1], "Which one?")
                ctrl._process_text("Alex Sen", threading.Event())
                self.assertEqual(spoken[-1], "Alex Sen spoken answer.")
                self.assertIn(("transcript", "urja", "Alex Sen display answer."), ui.events)
                brain.ask.assert_not_called()

                # 3) Near-miss ("who is jordan vance the actor") falls through to chat LLM
                brain.ask.side_effect = None
                brain.ask.return_value = iter([])
                ctrl._process_text("who is jordan vance the actor", threading.Event())
                brain.ask.assert_called_once()
                self.assertEqual(brain.ask.call_args.args[0], "who is jordan vance the actor")

                # 4) Privacy log check: ONLY "people-memory hit" logged; NO stored names/answers in urja.log
                log_txt = log_file.read_text(encoding="utf-8")
                close_file_logger()
                self.assertIn("people-memory hit", log_txt)
                for forbidden in (
                    "DISPLAY_SECRET_JORDAN_TEXT",
                    "SPOKEN_SECRET_JORDAN_VOICE",
                    "Alex Sen display answer",
                    "Alex Sen spoken answer",
                    "Can you please tell me about Jorden",
                ):
                    self.assertNotIn(forbidden, log_txt)

                # 5) STT prompt excludes people names by default (PEOPLE_IN_STT_HINT=0), includes when 1
                hint_default = ctrl._stt_prompt() or ""
                self.assertNotIn("Jordan Vance", hint_default)
                self.assertNotIn("Samir Patel", hint_default)

                ctrl.s.people_in_stt_hint = True
                hint_opt_in = ctrl._stt_prompt() or ""
                self.assertIn("Jordan Vance", hint_opt_in)
                self.assertIn("Samir Patel", hint_opt_in)

                # 6) Brain system prompts (Ollama & Groq) NEVER contain people.json facts
                b_real = Brain(Settings())
                self.assertNotIn("DISPLAY_SECRET_JORDAN_TEXT", b_real._system_local)
                self.assertNotIn("DISPLAY_SECRET_JORDAN_TEXT", b_real._system_cloud)
                self.assertNotIn("Maple Street", b_real._system_local)
                self.assertNotIn("Maple Street", b_real._system_cloud)
                self.assertNotIn("Oak Avenue", b_real._system_local)
                self.assertNotIn("Oak Avenue", b_real._system_cloud)
            finally:
                close_file_logger()

    def test_people_in_stt_hint_config_default_off_and_override(self):
        self.assertFalse(Settings().people_in_stt_hint)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            u = root / "u"
            u.mkdir()
            (root / ".env").write_text("PEOPLE_IN_STT_HINT=1\n", encoding="utf-8")
            with (
                mock.patch("urja.config.app_dir", return_value=root),
                mock.patch("urja.config.user_dir", return_value=u),
                mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("PEOPLE_IN_STT_HINT", None)
                s = load_settings()
            self.assertTrue(s.people_in_stt_hint)

    def test_people_json_is_untracked_and_gitignored(self):
        ls = subprocess.run(
            ["git", "ls-files", "people.json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            shell=False,
            timeout=5.0,
        )
        self.assertEqual(ls.returncode, 0)
        self.assertEqual(ls.stdout.strip(), "", "people.json MUST NOT be tracked in git")

        ig = subprocess.run(
            ["git", "check-ignore", "people.json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            shell=False,
            timeout=5.0,
        )
        self.assertEqual(ig.returncode, 0, "people.json MUST be listed in .gitignore")


if __name__ == "__main__":
    unittest.main()
