"""Features 1+2 tests: deterministic voice quit & safe two-step PC shutdown.

ALL subprocess calls are mocked — NEVER executes a real Windows shutdown.
Run:  .\\.venv\\Scripts\\python -m unittest tests.test_power -v
"""
from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from urja.app import JsApi
from urja.bridge import UIBridge
from urja.config import Settings, load_settings
from urja.controller import Controller
from urja.logging_utils import close_file_logger, configure_file_logger
from urja.power import (
    DEFAULT_COMMAND_ALIASES,
    build_abort_args,
    build_shutdown_args,
    clamp_shutdown_delay,
    is_shutdown_cancel,
    is_shutdown_confirm,
    load_command_aliases,
    parse_power_intent,
    parse_shutdown_disambig,
    run_shutdown_command,
)
from urja.speech import MicError

_FAKE_SHUTDOWN_EXE = Path(r"C:\Windows\System32\shutdown.exe")


class _BridgeStub:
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

    def set_writing_progress(self, elapsed_s, chars):
        self.events.append(("writing_progress", float(elapsed_s), int(chars)))

    def set_shutdown_countdown(self, seconds):
        self.events.append(("shutdown_countdown", int(seconds)))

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


class _FakeWake:
    def __init__(self):
        self.paused = False
        self.status = "listening"
        self.last_confirm_ms = 120.0

    def pause(self):
        self.paused = True
        self.status = "paused"

    def resume(self):
        self.paused = False
        self.status = "listening"

    def stop(self):
        self.paused = True
        self.status = "off"


def _make_controller(
    *,
    allow_pc_shutdown: bool = True,
    shutdown_delay_s: int = 30,
    shutdown_confirm_timeout_s: float = 10.0,
    recorder=None,
    stt_transcripts: list[str] | None = None,
    shutdown_runner=None,
):
    ui = _BridgeStub()
    spoken: list[str] = []
    quit_reasons: list[str] = []
    shutdown_states: list[bool] = []
    runner_calls: list[tuple[list[str], bool]] = []

    def _default_runner(argv, *, shell=False):
        runner_calls.append((list(argv), bool(shell)))
        return True, ""

    brain = mock.MagicMock()
    s = Settings(
        auto_tts=True,
        allow_pc_shutdown=allow_pc_shutdown,
        shutdown_delay_s=shutdown_delay_s,
        wake_followup_idle_s=20.0,
    )
    brain.s = s
    brain.ask.side_effect = AssertionError("LLM should not be called for deterministic power/quit intents")

    stt = mock.MagicMock()
    stt.configured = True
    stt.busy = False
    if stt_transcripts is not None:
        stt.transcribe.side_effect = list(stt_transcripts)
    else:
        stt.transcribe.return_value = ""

    ctrl = Controller(
        brain,
        ui,
        settings=s,
        stt=stt,
        tts=_FakeTTS(spoken),
        recorder=recorder or (lambda *a, **kw: b""),
        chime=lambda: None,
        wake=_FakeWake(),
        on_quit=quit_reasons.append,
        on_shutdown_state=shutdown_states.append,
        shutdown_runner=shutdown_runner or _default_runner,
        shutdown_exe_resolver=lambda: _FAKE_SHUTDOWN_EXE,
        shutdown_confirm_timeout_s=shutdown_confirm_timeout_s,
        followup_tail_s=0.0,
    )
    return ctrl, ui, spoken, quit_reasons, shutdown_states, runner_calls, brain


class PowerPhraseMatrixTests(unittest.TestCase):
    def test_voice_quit_positive_phrases_with_leadins(self):
        positives = [
            "quit program",
            "abort program",
            "urja quit",
            "exit urja",
            "can you please shutdown program",
            "Can you please shut down the program?",
            "okay, could you please exit the app",
            "hey urja, quit program",
            "hey urja, quit",
            "close yourself",
            "shut yourself down",
            "shut down yourself",
            "close the app",
            "exit the application",
            "please quit urja now",
            "urja, exit",
            "urja abort",
            "go ahead and close urja",
        ]
        for phrase in positives:
            with self.subTest(phrase=phrase):
                intent = parse_power_intent(phrase)
                self.assertIsNotNone(intent, phrase)
                self.assertEqual(intent.kind, "quit_app", phrase)

    def test_pc_shutdown_positive_phrases_with_leadins(self):
        positives = [
            "shutdown PC",
            "shut down the PC",
            "shut down the computer",
            "shut down my laptop",
            "shut down the system",
            "shut down windows",
            "close the system",
            "power off the PC",
            "can you please shut down the PC?",
            "okay, please power off my laptop",
            "hey urja, shut down the computer",
            "urja shut down the pc",
            "turn off the PC",
        ]
        for phrase in positives:
            with self.subTest(phrase=phrase):
                intent = parse_power_intent(phrase)
                self.assertIsNotNone(intent, phrase)
                self.assertEqual(intent.kind, "shutdown_pc", phrase)

    def test_bare_shutdown_is_ambiguous(self):
        for phrase in (
            "shutdown",
            "shut down",
            "can you please shut down",
            "hey urja, shut down",
            "urja shutdown",
            "power off",
        ):
            with self.subTest(phrase=phrase):
                intent = parse_power_intent(phrase)
                self.assertIsNotNone(intent, phrase)
                self.assertEqual(intent.kind, "ambiguous_shutdown", phrase)

    def test_near_misses_stay_chat_or_non_power(self):
        negatives = [
            "why does quit not work",
            "how do I abort a program",
            "how do I quit a program",
            "how do I shutdown a PC",
            "what does quit do",
            "what is shutdown in Windows",
            "why did my laptop shut down yesterday",
            "close notepad",
            "close windows",
            "exit vim",
            "don't shut down the PC",
            "never quit on your dreams",
            "can you explain how to power off a computer",
            "write a quick program in C",
            "quick program tutorial",
            "what is a quick app",
            "explain how to shut dun the PC",
            "quix program",
            "shut dunnish the pc",
            "quit",
            "exit",
            "close",
            "hello urja",
        ]
        for phrase in negatives:
            with self.subTest(phrase=phrase):
                self.assertIsNone(parse_power_intent(phrase), phrase)

    def test_closed_set_control_aliases_whole_utterance_and_config_driven(self):
        # Default closed-set Whisper confusions (whole-utterance only, after polite lead-ins)
        for q_alias in (
            "quick program",
            "can you please quick program?",
            "quite program",
            "quit urge",
            "exit orja",
            "aboard program",
            "shut dun program",
            "hey urja, quick app",
        ):
            with self.subTest(q_alias=q_alias):
                intent = parse_power_intent(q_alias)
                self.assertIsNotNone(intent, q_alias)
                self.assertEqual(intent.kind, "quit_app", q_alias)
                self.assertIn("alias", intent.reason)

        for sd_alias in (
            "shut dun the PC",
            "can you please shut dun the PC?",
            "shot down the laptop",
            "shut down the peace",
            "power of the pc",
            "shut dawn the computer",
        ):
            with self.subTest(sd_alias=sd_alias):
                intent = parse_power_intent(sd_alias)
                self.assertIsNotNone(intent, sd_alias)
                self.assertEqual(intent.kind, "shutdown_pc", sd_alias)
                self.assertIn("alias", intent.reason)

        # Driven by visible allowlist.json "command_aliases"
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "allowlist.json"
            cfg.write_text(
                '{"command_aliases": {"quit_app": ["kwit prog"], "shutdown_pc": ["shudown box"]}}',
                encoding="utf-8",
            )
            loaded = load_command_aliases(cfg)
            self.assertIn("kwit prog", loaded["quit_app"])
            self.assertIn("shudown box", loaded["shutdown_pc"])
            self.assertNotIn("quick program", loaded["quit_app"])
            self.assertEqual(parse_power_intent("kwit prog", aliases=loaded).kind, "quit_app")
            self.assertEqual(parse_power_intent("shudown box", aliases=loaded).kind, "shutdown_pc")
            self.assertIsNone(parse_power_intent("quick program", aliases=loaded))
            self.assertIsNone(parse_power_intent("how do I kwit prog", aliases=loaded))

        # Verify default allowlist.json in repo exposes command_aliases
        repo_aliases = load_command_aliases(Path(__file__).resolve().parents[1] / "allowlist.json")
        self.assertTrue(set(DEFAULT_COMMAND_ALIASES["quit_app"]).issubset(repo_aliases["quit_app"]))
        self.assertTrue(set(DEFAULT_COMMAND_ALIASES["shutdown_pc"]).issubset(repo_aliases["shutdown_pc"]))

    def test_confirm_cancel_and_disambig_parsers(self):
        for ok_c in ("confirm", "Confirm.", "yes", "YES!", "yes shut down", "Yes, shut down.", "yes shutdown"):
            self.assertTrue(is_shutdown_confirm(ok_c), ok_c)
        for bad_c in ("sure", "okay", "yeah", "do it", "yes please", "confirm it", "yes open notepad", "no", "cancel", ""):
            self.assertFalse(is_shutdown_confirm(bad_c), bad_c)

        for ok_x in ("cancel", "stop", "abort", "cancel shutdown", "stop the shut down", "please cancel"):
            self.assertTrue(is_shutdown_cancel(ok_x), ok_x)
        self.assertFalse(is_shutdown_cancel("continue"))

        for pc_a in ("pc", "the PC", "my laptop", "computer", "windows", "the system", "I mean the PC", "shut down the PC"):
            self.assertEqual(parse_shutdown_disambig(pc_a), "pc", pc_a)
        for app_a in ("urja", "the URJA program", "urja program", "the program", "the app", "yourself", "I meant the URJA program"):
            self.assertEqual(parse_shutdown_disambig(app_a), "urja", app_a)
        for none_a in ("neither", "never mind", "cancel", "hello"):
            self.assertIsNone(parse_shutdown_disambig(none_a), none_a)


class ShutdownArgsAndConfigTests(unittest.TestCase):
    def test_fixed_args_never_use_force_and_clamp_delay(self):
        self.assertEqual(clamp_shutdown_delay(1), 10)
        self.assertEqual(clamp_shutdown_delay(30), 30)
        self.assertEqual(clamp_shutdown_delay(500), 120)

        argv = build_shutdown_args(_FAKE_SHUTDOWN_EXE, 30)
        self.assertEqual(argv, [str(_FAKE_SHUTDOWN_EXE), "/s", "/t", "30"])
        self.assertNotIn("/f", argv)
        self.assertNotIn("/F", argv)

        abort_argv = build_abort_args(_FAKE_SHUTDOWN_EXE)
        self.assertEqual(abort_argv, [str(_FAKE_SHUTDOWN_EXE), "/a"])

    def test_run_shutdown_command_uses_subprocess_list_and_shell_false(self):
        argv = build_shutdown_args(_FAKE_SHUTDOWN_EXE, 30)
        fake_cp = mock.MagicMock(returncode=0, stdout="", stderr="")
        with mock.patch("urja.power.subprocess.run", return_value=fake_cp) as m_run:
            ok, err = run_shutdown_command(argv)
        self.assertTrue(ok)
        self.assertEqual(err, "")
        m_run.assert_called_once()
        call_args, call_kwargs = m_run.call_args
        self.assertIsInstance(call_args[0], list)
        self.assertEqual(call_args[0], [str(_FAKE_SHUTDOWN_EXE), "/s", "/t", "30"])
        self.assertIs(call_kwargs["shell"], False)

    def test_config_loads_and_clamps_shutdown_settings(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            user_root = root / "user"
            user_root.mkdir()
            env_file = root / ".env"
            env_file.write_text("ALLOW_PC_SHUTDOWN=0\nSHUTDOWN_DELAY_S=5\n", encoding="utf-8")
            with (
                mock.patch("urja.config.app_dir", return_value=root),
                mock.patch("urja.config.user_dir", return_value=user_root),
                mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("ALLOW_PC_SHUTDOWN", None)
                os.environ.pop("SHUTDOWN_DELAY_S", None)
                s = load_settings()
                self.assertFalse(s.allow_pc_shutdown)
                self.assertEqual(s.shutdown_delay_s, 10)

                env_file.write_text("ALLOW_PC_SHUTDOWN=1\nSHUTDOWN_DELAY_S=999\nLOG_COMMAND_TRANSCRIPTS=1\n", encoding="utf-8")
                os.environ.pop("LOG_COMMAND_TRANSCRIPTS", None)
                s2 = load_settings()
                self.assertTrue(s2.allow_pc_shutdown)
                self.assertEqual(s2.shutdown_delay_s, 120)
                self.assertTrue(s2.log_command_transcripts)
        self.assertFalse(Settings().log_command_transcripts)


class ControllerVoiceQuitAndShutdownTests(unittest.TestCase):
    def setUp(self):
        self._controllers: list[Controller] = []

    def tearDown(self):
        for c in self._controllers:
            c.shutdown()
        close_file_logger()

    def _new_controller(self, **kw):
        res = _make_controller(**kw)
        self._controllers.append(res[0])
        return res

    def test_voice_quit_speaks_goodbye_and_exits_without_confirmation(self):
        ctrl, _ui, spoken, quit_reasons, _sd_states, runner_calls, brain = self._new_controller()
        ended = ctrl._process_text("can you please quit program", threading.Event())
        self.assertTrue(ended)
        self.assertEqual(spoken, ["Quitting. Goodbye."])
        self.assertEqual(quit_reasons, ["voice quit"])
        self.assertEqual(runner_calls, [])
        brain.ask.assert_not_called()

    def test_running_job_abort_cancels_job_then_quit_program_quits(self):
        ctrl, ui, spoken, quit_reasons, _sd_states, _runner_calls, _brain = self._new_controller()

        # Simulate an active note-writing job
        ctrl._writing_active = True
        ctrl._write_cancel.clear()

        # Direct _process_text("abort") cancels job and does NOT quit
        ctrl._process_text("abort", threading.Event())
        self.assertTrue(ctrl._write_cancel.is_set())
        self.assertEqual(quit_reasons, [])
        self.assertIn("Writing cancelled.", spoken)

        # ask("cancel") while writing also cancels job without quitting
        ctrl._write_cancel.clear()
        ctrl.ask("cancel")
        self.assertTrue(ctrl._write_cancel.is_set())
        self.assertEqual(quit_reasons, [])

        # Once the writing job ends, an explicit "quit program" quits cleanly
        ctrl._writing_active = False
        ended = ctrl._process_text("quit program", threading.Event())
        self.assertTrue(ended)
        self.assertEqual(quit_reasons, ["voice quit"])
        self.assertEqual(spoken[-1], "Quitting. Goodbye.")
        self.assertTrue(any(e[0] == "transcript" for e in ui.events))

    def test_bare_shutdown_disambiguates_to_urja_quit(self):
        ctrl, _ui, spoken, quit_reasons, _sd_states, runner_calls, _brain = self._new_controller()

        ctrl._process_text("shut down", threading.Event())
        self.assertEqual(spoken[-1], "Do you mean the PC or the URJA program?")
        self.assertEqual(quit_reasons, [])
        self.assertEqual(runner_calls, [])

        ended = ctrl._process_text("the URJA program", threading.Event())
        self.assertTrue(ended)
        self.assertEqual(spoken[-1], "Quitting. Goodbye.")
        self.assertEqual(quit_reasons, ["voice quit"])
        self.assertEqual(runner_calls, [])

    def test_bare_shutdown_disambiguates_to_pc_then_two_step_confirm_and_cancel(self):
        logs: list[str] = []
        ctrl, ui, spoken, quit_reasons, sd_states, runner_calls, _brain = self._new_controller()
        try:
            with mock.patch("urja.controller.log_line", side_effect=logs.append):
                ctrl._process_text("shutdown", threading.Event())
                self.assertEqual(spoken[-1], "Do you mean the PC or the URJA program?")

                ctrl._process_text("the PC", threading.Event())
                self.assertEqual(spoken[-1], "Shut down the PC? Say confirm to continue, or cancel.")
                self.assertEqual(runner_calls, [])
                self.assertIn("[urja-power] shutdown requested", logs)

                ctrl._process_text("confirm", threading.Event())
                self.assertEqual(runner_calls, [([str(_FAKE_SHUTDOWN_EXE), "/s", "/t", "30"], False)])
                self.assertTrue(ctrl.is_shutdown_pending)
                self.assertEqual(sd_states[-1], True)
                self.assertIn(("shutdown_countdown", 30), ui.events)
                self.assertEqual(spoken[-1], "Shutting down in 30 seconds. Say cancel to stop.")
                self.assertIn("[urja-power] shutdown confirmed", logs)

                # Voice cancel runs shutdown.exe /a with shell=False
                ctrl._process_text("cancel", threading.Event())
                self.assertEqual(
                    runner_calls[-1],
                    ([str(_FAKE_SHUTDOWN_EXE), "/a"], False),
                )
                self.assertFalse(ctrl.is_shutdown_pending)
                self.assertEqual(sd_states[-1], False)
                self.assertIn(("shutdown_countdown", 0), ui.events)
                self.assertEqual(spoken[-1], "Shutdown cancelled.")
                self.assertIn("[urja-power] shutdown cancelled", logs)
                self.assertEqual(quit_reasons, [])
        finally:
            ctrl.shutdown()

    def test_confirm_only_accepted_as_next_utterance_other_speech_cancels(self):
        logs: list[str] = []
        ctrl, _ui, spoken, _quit, _sd_states, runner_calls, brain = self._new_controller()
        with mock.patch("urja.controller.log_line", side_effect=logs.append):
            ctrl._process_text("shut down the PC", threading.Event())
            self.assertEqual(spoken[-1], "Shut down the PC? Say confirm to continue, or cancel.")

            # Any other utterance cancels immediately
            ctrl._process_text("actually open notepad", threading.Event())
            self.assertEqual(spoken[-1], "Okay, cancelled.")
            self.assertEqual(runner_calls, [])
            self.assertIn("[urja-power] shutdown cancelled", logs)

            # A later "confirm" MUST NOT trigger shutdown (next-utterance-only rule)
            brain.ask.side_effect = None
            brain.ask.return_value = iter([])
            ctrl._process_text("confirm", threading.Event())
            self.assertEqual(runner_calls, [])
            self.assertFalse(ctrl.is_shutdown_pending)

    def test_confirm_timeout_cancels_even_if_delayed_confirm_arrives(self):
        logs: list[str] = []
        ctrl, _ui, spoken, _quit, _sd_states, runner_calls, _brain = self._new_controller(
            shutdown_confirm_timeout_s=0.05,
        )
        with mock.patch("urja.controller.log_line", side_effect=logs.append):
            ctrl._process_text("power off the PC", threading.Event())
            time.sleep(0.08)
            ctrl._process_text("confirm", threading.Event())
            self.assertEqual(spoken[-1], "Okay, cancelled.")
            self.assertEqual(runner_calls, [])
            self.assertFalse(ctrl.is_shutdown_pending)
            self.assertIn("[urja-power] shutdown cancelled", logs)

    def test_silence_or_mic_error_during_confirm_cancels(self):
        # 1. Silence after prompt in voice loop
        rec_calls = [0]

        def rec_then_silence(*_a, **_kw):
            rec_calls[0] += 1
            return b"RIFF" + b"\x00" * 64 if rec_calls[0] == 1 else b""

        ctrl, _ui, spoken, _quit, _sd_states, runner_calls, _brain = self._new_controller(
            recorder=rec_then_silence,
            stt_transcripts=["shut down the PC"],
        )
        ctrl._listen_and_ask(threading.Event(), threading.Event(), from_wake=True, followup=True)
        self.assertEqual(spoken, [
            "Shut down the PC? Say confirm to continue, or cancel.",
            "Okay, cancelled.",
        ])
        self.assertEqual(runner_calls, [])
        self.assertIsNone(ctrl._pending_shutdown_confirm_until)

        # 2. Capture failure (MicError) during confirm
        rec_calls2 = [0]

        def rec_then_error(*_a, **_kw):
            rec_calls2[0] += 1
            if rec_calls2[0] == 1:
                return b"RIFF" + b"\x00" * 64
            raise MicError("mic disconnected")

        ctrl2, _ui2, spoken2, _q2, _sd2, runner_calls2, _b2 = self._new_controller(
            recorder=rec_then_error,
            stt_transcripts=["shut down the laptop"],
        )
        ctrl2._listen_and_ask(threading.Event(), threading.Event(), from_wake=True, followup=True)
        self.assertEqual(spoken2[-1], "Okay, cancelled.")
        self.assertEqual(runner_calls2, [])
        self.assertIsNone(ctrl2._pending_shutdown_confirm_until)

    def test_voice_loop_keeps_mic_open_for_countdown_and_voice_stop_aborts(self):
        wav = b"RIFF" + b"\x00" * 64
        turns = [wav, wav, wav, b""]
        timeouts: list[float] = []

        def fake_rec(*_a, **kw):
            timeouts.append(float(kw.get("no_speech_timeout_s", 0.0)))
            return turns.pop(0) if turns else b""

        ctrl, _ui, spoken, _quit, _sd_states, runner_calls, _brain = self._new_controller(
            recorder=fake_rec,
            stt_transcripts=["shut down the computer", "yes shut down", "stop"],
        )
        try:
            ctrl._listen_and_ask(threading.Event(), threading.Event(), from_wake=True, followup=True)
            # Turn 2 timeout capped to <=10s confirm window; Turn 3 timeout extended for 30s countdown
            self.assertLessEqual(timeouts[1], 10.1)
            self.assertGreaterEqual(timeouts[2], 29.0)
            self.assertEqual(
                runner_calls,
                [
                    ([str(_FAKE_SHUTDOWN_EXE), "/s", "/t", "30"], False),
                    ([str(_FAKE_SHUTDOWN_EXE), "/a"], False),
                ],
            )
            self.assertEqual(spoken, [
                "Shut down the PC? Say confirm to continue, or cancel.",
                "Shutting down in 30 seconds. Say cancel to stop.",
                "Shutdown cancelled.",
            ])
            self.assertFalse(ctrl.is_shutdown_pending)
        finally:
            ctrl.shutdown()

    def test_allow_pc_shutdown_disabled_refuses_without_prompt_or_subprocess(self):
        ctrl, _ui, spoken, _quit, _sd_states, runner_calls, brain = self._new_controller(
            allow_pc_shutdown=False,
        )
        ctrl._process_text("shut down the PC", threading.Event())
        self.assertEqual(spoken, ["PC shutdown is disabled in settings."])
        self.assertIsNone(ctrl._pending_shutdown_confirm_until)
        self.assertEqual(runner_calls, [])
        brain.ask.assert_not_called()

    def test_esc_and_jsapi_cancel_shutdown_and_bridge_dispatch(self):
        ctrl, _ui, _spoken, _quit, _sd_states, runner_calls, _brain = self._new_controller()
        try:
            ctrl._process_text("shut down the PC", threading.Event())
            ctrl._process_text("yes", threading.Event())
            self.assertTrue(ctrl.is_shutdown_pending)

            api = JsApi()
            api.attach(mock.MagicMock(), _BridgeStub(), ctrl)
            api.cancel_shutdown()
            self.assertFalse(ctrl.is_shutdown_pending)
            self.assertEqual(runner_calls[-1], ([str(_FAKE_SHUTDOWN_EXE), "/a"], False))
            # Second cancel is a safe no-op
            api.cancel_shutdown()
            self.assertEqual(len(runner_calls), 2)
        finally:
            ctrl.shutdown()

        # Verify UIBridge emits setShutdownCountdown JS
        win = mock.MagicMock()
        bridge = UIBridge(win, async_dispatch=False)
        bridge.mark_ready()
        bridge.set_shutdown_countdown(25)
        bridge.set_shutdown_countdown(0)
        calls = [c.args[0] for c in win.evaluate_js.call_args_list]
        self.assertTrue(any("setShutdownCountdown(25)" in c for c in calls), calls)
        self.assertTrue(any("setShutdownCountdown(0)" in c for c in calls), calls)

    def test_shutdown_alias_still_requires_confirm_and_near_miss_goes_to_chat(self):
        ctrl, _ui, spoken, _quit, _sd_states, runner_calls, brain = self._new_controller()
        try:
            # Closed-set alias triggers confirmation prompt, NOT immediate shutdown
            ctrl._process_text("shut dun the PC", threading.Event())
            self.assertEqual(spoken[-1], "Shut down the PC? Say confirm to continue, or cancel.")
            self.assertEqual(runner_calls, [])

            ctrl._process_text("confirm", threading.Event())
            self.assertEqual(runner_calls, [([str(_FAKE_SHUTDOWN_EXE), "/s", "/t", "30"], False)])
            self.assertTrue(ctrl.is_shutdown_pending)
            ctrl.cancel_pc_shutdown(speak=False)

            # Near-miss MUST go to chat (brain.ask), never quit or shutdown
            brain.ask.side_effect = None
            brain.ask.return_value = iter([])
            ctrl._process_text("how do I quit a program", threading.Event())
            brain.ask.assert_called_once()
            self.assertEqual(brain.ask.call_args.args[0], "how do I quit a program")
        finally:
            ctrl.shutdown()

    def test_log_command_transcripts_opt_in_only_writes_to_urja_log(self):
        with tempfile.TemporaryDirectory() as td:
            log_file = configure_file_logger(Path(td))
            try:
                # Default LOG_COMMAND_TRANSCRIPTS=0: NEVER write [urja-intent] to urja.log
                ctrl_off, _ui, _sp, _q, _sd, _rc, brain_off = self._new_controller()
                ctrl_off.s.log_command_transcripts = False
                brain_off.ask.side_effect = None
                brain_off.ask.return_value = iter([])
                ctrl_off._process_text("quick program", threading.Event())
                ctrl_off._process_text("how do I quit a program", threading.Event())
                content_off = log_file.read_text(encoding="utf-8")
                self.assertNotIn("[urja-intent]", content_off)
                self.assertNotIn("quick program", content_off)
                self.assertNotIn("how do I quit a program", content_off)

                # LOG_COMMAND_TRANSCRIPTS=1: writes [urja-intent] with heard, normalized, decision
                ctrl_on, _ui2, _sp2, _q2, _sd2, _rc2, brain_on = self._new_controller()
                ctrl_on.s.log_command_transcripts = True
                brain_on.ask.side_effect = None
                brain_on.ask.return_value = iter([])
                ctrl_on._process_text("Quick program.", threading.Event())
                ctrl_on._process_text("how do I quit a program", threading.Event())
                content_on = log_file.read_text(encoding="utf-8")
                self.assertIn("[urja-intent] heard='Quick program.' normalized='quick program' -> quit_app", content_on)
                self.assertIn("[urja-intent] heard='how do I quit a program' normalized='how do i quit a program' -> brain", content_on)
            finally:
                close_file_logger()


if __name__ == "__main__":
    unittest.main()
