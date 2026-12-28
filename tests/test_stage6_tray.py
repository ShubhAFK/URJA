"""Stage 6A tests: single-instance lock, Windows autostart helper (mock winreg),
system tray icon & menu handlers, Controller hard mic mute, and app hide-to-tray hooks.

Run:  .\\.venv\\Scripts\\python -m unittest discover -s tests -v
"""
from __future__ import annotations

import argparse
import os
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

from urja.app import JsApi, _handle_autostart_cli
from urja.autostart import (
    RUN_KEY_PATH,
    VALUE_NAME,
    build_autostart_command,
    disable_autostart,
    enable_autostart,
    get_autostart_command,
    is_autostart_enabled,
)
from urja.brain import Event
from urja.config import Settings
from urja.controller import Controller
from urja.instance import SingleInstanceLock
from urja.tray import TrayService, render_tray_icon


class _FakeWinRegKey:
    def __init__(self, store: dict[tuple[int, str], dict[str, str]], root: int, path: str):
        self._store = store
        self._key = (root, path)

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class _FakeWinReg:
    HKEY_CURRENT_USER = 0x80000001
    KEY_READ = 0x20019
    KEY_SET_VALUE = 0x0002
    REG_SZ = 1

    def __init__(self):
        self.store: dict[tuple[int, str], dict[str, str]] = {}

    def OpenKey(self, root: int, path: str, _reserved: int = 0, _access: int = 0):
        if (root, path) not in self.store:
            raise FileNotFoundError(path)
        return _FakeWinRegKey(self.store, root, path)

    def CreateKeyEx(self, root: int, path: str, _reserved: int = 0, _access: int = 0):
        self.store.setdefault((root, path), {})
        return _FakeWinRegKey(self.store, root, path)

    def QueryValueEx(self, key: _FakeWinRegKey, name: str):
        bucket = self.store.get(key._key, {})
        if name not in bucket:
            raise FileNotFoundError(name)
        return bucket[name], self.REG_SZ

    def SetValueEx(self, key: _FakeWinRegKey, name: str, _reserved: int, _typ: int, val: str):
        self.store.setdefault(key._key, {})[name] = val

    def DeleteValue(self, key: _FakeWinRegKey, name: str):
        bucket = self.store.get(key._key, {})
        if name not in bucket:
            raise FileNotFoundError(name)
        del bucket[name]


class _BridgeStub:
    def __init__(self):
        self.events: list[tuple] = []
        self.disposed = False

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

    def mark_disposed(self):
        self.disposed = True


class _FakeWake:
    def __init__(self):
        self.paused = False
        self.status = "listening"
        self.pause_calls = 0
        self.resume_calls = 0
        self.last_confirm_ms = 250.0

    def start(self, start_paused: bool = False):
        self.paused = start_paused
        self.status = "paused" if start_paused else "listening"

    def pause(self):
        self.pause_calls += 1
        self.paused = True
        self.status = "paused"

    def resume(self):
        self.resume_calls += 1
        self.paused = False
        self.status = "listening"

    def stop(self):
        self.paused = True
        self.status = "off"


class SingleInstanceLockTests(unittest.TestCase):
    def setUp(self):
        self._locks: list[SingleInstanceLock] = []

    def tearDown(self):
        for lk in self._locks:
            lk.release()

    def test_primary_duplicate_signal_and_release(self):
        token = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
        mutex_name = f"Local\\URJA_Test_Mutex_{token}"
        event_name = f"Local\\URJA_Test_Event_{token}"

        shown = threading.Event()
        primary = SingleInstanceLock(mutex_name=mutex_name, event_name=event_name, on_show=shown.set)
        self._locks.append(primary)
        try:
            self.assertTrue(primary.acquire())

            secondary = SingleInstanceLock(mutex_name=mutex_name, event_name=event_name)
            self._locks.append(secondary)
            self.assertFalse(secondary.acquire())
            self.assertTrue(shown.wait(timeout=2.0), "duplicate launch did not signal primary on_show")
        finally:
            primary.release()

        reacquired = SingleInstanceLock(mutex_name=mutex_name, event_name=event_name)
        self._locks.append(reacquired)
        try:
            self.assertTrue(reacquired.acquire(), "lock should be acquirable again after primary release")
        finally:
            reacquired.release()


class AutostartTests(unittest.TestCase):
    def test_build_autostart_command_prefers_pythonw_and_handles_frozen(self):
        with tempfile.TemporaryDirectory() as td:
            py = Path(td) / "python.exe"
            pyw = Path(td) / "pythonw.exe"
            py.write_bytes(b"")
            pyw.write_bytes(b"")
            cmd = build_autostart_command(executable=py, frozen=False)
            self.assertEqual(cmd, f'"{pyw.resolve()}" -m urja --tray')

            frozen_exe = Path(td) / "URJA.exe"
            frozen_exe.write_bytes(b"")
            cmd_frozen = build_autostart_command(executable=frozen_exe, frozen=True)
            self.assertEqual(cmd_frozen, f'"{frozen_exe.resolve()}" --tray')

    def test_enable_query_disable_with_mock_winreg_only(self):
        reg = _FakeWinReg()
        self.assertFalse(is_autostart_enabled(reg=reg))
        self.assertIsNone(get_autostart_command(reg=reg))

        written = enable_autostart(command='"C:\\URJA\\pythonw.exe" -m urja --tray', reg=reg)
        self.assertEqual(written, '"C:\\URJA\\pythonw.exe" -m urja --tray')
        self.assertTrue(is_autostart_enabled(reg=reg))
        self.assertEqual(
            reg.store[(reg.HKEY_CURRENT_USER, RUN_KEY_PATH)][VALUE_NAME],
            '"C:\\URJA\\pythonw.exe" -m urja --tray',
        )
        self.assertEqual(get_autostart_command(reg=reg), written)

        self.assertTrue(disable_autostart(reg=reg))
        self.assertFalse(is_autostart_enabled(reg=reg))
        self.assertFalse(disable_autostart(reg=reg))


class TrayTests(unittest.TestCase):
    def test_render_tray_icon_states_distinct(self):
        imgs = {st: render_tray_icon(st, size=64) for st in ("live", "active", "muted", "off")}
        for st, im in imgs.items():
            self.assertEqual(im.size, (64, 64), st)
            self.assertEqual(im.mode, "RGBA", st)
        self.assertNotEqual(imgs["live"].tobytes(), imgs["muted"].tobytes())
        self.assertNotEqual(imgs["live"].tobytes(), imgs["off"].tobytes())
        self.assertNotEqual(imgs["active"].tobytes(), imgs["muted"].tobytes())

    def test_tray_service_handlers_and_state_updates(self):
        visible = [False]
        muted = [False]
        autostart = [False]
        notices: list[str] = []
        quit_called = [False]
        logs_opened = [False]
        write_canceled = [False]
        shutdown_canceled = [False]

        svc = TrayService(
            on_show=lambda: visible.__setitem__(0, True),
            on_hide=lambda: visible.__setitem__(0, False),
            on_toggle_mute=lambda: (muted.__setitem__(0, not muted[0]), muted[0])[1],
            is_muted=lambda: muted[0],
            is_visible=lambda: visible[0],
            on_quit=lambda: quit_called.__setitem__(0, True),
            on_open_logs=lambda: logs_opened.__setitem__(0, True),
            on_cancel_writing=lambda: write_canceled.__setitem__(0, True),
            is_writing=lambda: True,
            on_cancel_shutdown=lambda: shutdown_canceled.__setitem__(0, True),
            is_shutdown_pending=lambda: True,
            on_notice=notices.append,
            is_autostart=lambda: autostart[0],
            enable_autostart_fn=lambda: (autostart.__setitem__(0, True), '"pythonw.exe" -m urja --tray')[1],
            disable_autostart_fn=lambda: (autostart.__setitem__(0, False), True)[1],
        )

        fake_icon = mock.MagicMock()
        svc._icon = fake_icon
        svc._ready = True

        svc._handle_show_toggle()
        self.assertTrue(visible[0])
        svc._handle_show_toggle()
        self.assertFalse(visible[0])

        svc._handle_mute()
        self.assertTrue(muted[0])
        svc.set_state("muted")
        self.assertEqual(fake_icon.title, "URJA — Mic Muted")
        self.assertTrue(fake_icon.update_menu.called)

        svc._handle_open_logs()
        self.assertTrue(logs_opened[0])

        svc._handle_cancel_writing()
        self.assertTrue(write_canceled[0])

        svc._handle_cancel_shutdown()
        self.assertTrue(shutdown_canceled[0])

        svc._handle_autostart()
        self.assertTrue(autostart[0])
        self.assertIn("Start with Windows: ON", notices)

        svc._handle_autostart()
        self.assertFalse(autostart[0])
        self.assertIn("Start with Windows: OFF", notices)

        svc._handle_quit()
        self.assertTrue(quit_called[0])


class ControllerHardMuteTests(unittest.TestCase):
    def setUp(self):
        self._controllers: list[Controller] = []
        self._threads: list[threading.Thread] = []

    def tearDown(self):
        for c in self._controllers:
            c.shutdown()
        for th in self._threads:
            if th.is_alive():
                th.join(timeout=2.0)

    def _make_controller(self, recorder=None, tts_spoken: list[str] | None = None):
        ui = _BridgeStub()
        brain = mock.MagicMock()
        brain.s = Settings(auto_tts=True, wake_followup_idle_s=20.0)
        brain.local.is_loaded.return_value = True
        brain.ask.return_value = iter([
            Event("route", {"route": "local", "reason": "short"}),
            Event("token", {"text": "Hello."}),
            Event("done", {"route": "local", "text": "Hello."}),
        ])
        stt = mock.MagicMock()
        stt.configured = True
        stt.busy = False
        stt.transcribe.return_value = "hello"

        class FakeTTS:
            configured = True

            def speak(self, text, cancel, on_level=None, on_start=None):  # noqa: ARG002
                if on_start:
                    on_start()
                if tts_spoken is not None:
                    tts_spoken.append(text)

        wake = _FakeWake()
        mic_states: list[str] = []
        shown = [0]
        idle_hits = [0]
        ctrl = Controller(
            brain,
            ui,
            settings=brain.s,
            stt=stt,
            tts=FakeTTS(),
            recorder=recorder or (lambda *a, **kw: b""),
            chime=lambda: None,
            wake=wake,
            on_show_window=lambda: shown.__setitem__(0, shown[0] + 1),
            on_idle_timeout=lambda: idle_hits.__setitem__(0, idle_hits[0] + 1),
            on_mic_state=mic_states.append,
            followup_tail_s=0.0,
        )
        self._controllers.append(ctrl)
        return ctrl, ui, wake, stt, mic_states, shown, idle_hits

    def test_hard_mute_pauses_wake_blocks_mic_and_survives_tts(self):
        rec_called = [0]
        tts_spoken: list[str] = []

        def fake_rec(*_a, **_kw):
            rec_called[0] += 1
            return b"RIFF" + b"\x00" * 64

        ctrl, ui, wake, _stt, mic_states, shown, _idle = self._make_controller(
            recorder=fake_rec, tts_spoken=tts_spoken
        )
        self.assertEqual(ctrl.mic_state(), "live")

        # Enable hard mute
        self.assertTrue(ctrl.set_mic_muted(True))
        self.assertTrue(wake.paused)
        self.assertEqual(wake.pause_calls, 1)
        self.assertEqual(ctrl.mic_state(), "muted")
        self.assertEqual(mic_states[-1], "muted")

        # Wake, push-to-talk, and hotkey must all refuse to open the mic while muted
        ctrl.on_wake()
        ctrl.toggle_listen()
        ctrl.trigger_hotkey()
        self.assertEqual(rec_called[0], 0)
        self.assertGreaterEqual(shown[0], 1, "hotkey should still show the window so user sees mute notice")

        # Typed ask + TTS must NOT resume wake listening while muted
        ctrl._process_text("hi", threading.Event(), wait_tts=True)
        self.assertEqual(tts_spoken, ["Hello."])
        self.assertTrue(wake.paused)
        self.assertEqual(wake.resume_calls, 0)
        self.assertEqual(ctrl.mic_state(), "muted")

        # Unmuting resumes wake listening and flips tray state back to live
        self.assertFalse(ctrl.toggle_mic_mute())
        self.assertFalse(wake.paused)
        self.assertEqual(wake.resume_calls, 1)
        self.assertEqual(ctrl.mic_state(), "live")
        self.assertEqual(mic_states[-1], "live")

    def test_hard_mute_mid_capture_discards_audio_and_skips_stt(self):
        entered = threading.Event()
        finished = threading.Event()

        def fake_rec(stop_ev, **_kw):
            entered.set()
            stop_ev.wait(timeout=2.0)
            return b"RIFF" + b"\x00" * 80

        ctrl, _ui, wake, stt, _states, _shown, idle_hits = self._make_controller(recorder=fake_rec)

        def _worker():
            try:
                ctrl._listen_and_ask(ctrl._listen_stop, threading.Event(), from_wake=True, followup=True)
            finally:
                finished.set()

        t = threading.Thread(target=_worker, daemon=True)
        self._threads.append(t)
        t.start()
        self.assertTrue(entered.wait(timeout=2.0))

        # Hard mute during active recording must abort capture, skip STT, keep wake paused, and not hide UI
        ctrl.set_mic_muted(True)
        self.assertTrue(finished.wait(timeout=2.0))
        stt.transcribe.assert_not_called()
        self.assertTrue(wake.paused)
        self.assertEqual(idle_hits[0], 0)
        self.assertEqual(ctrl.mic_state(), "muted")


class AppTrayIntegrationTests(unittest.TestCase):
    def test_jsapi_close_hides_to_tray_when_callback_attached(self):
        win = mock.MagicMock()
        bridge = _BridgeStub()
        ctrl = mock.MagicMock()
        hid = [0]

        api = JsApi()
        quit_hits = [0]
        api.attach(
            win,
            bridge,
            ctrl,
            on_close_btn=lambda: hid.__setitem__(0, hid[0] + 1),
            on_quit_btn=lambda: quit_hits.__setitem__(0, quit_hits[0] + 1),
        )
        api.close()
        self.assertEqual(hid[0], 1)
        self.assertEqual(quit_hits[0], 0)
        win.destroy.assert_not_called()
        self.assertFalse(bridge.disposed)

        api.quit()
        self.assertEqual(quit_hits[0], 1)

        # Without tray callback, close destroys window and marks bridge disposed
        api2 = JsApi()
        api2.attach(win, bridge, ctrl)
        api2.close()
        win.destroy.assert_called_once()
        self.assertTrue(bridge.disposed)

    def test_autostart_status_cli_readonly(self):
        args = argparse.Namespace(autostart_status=True, enable_autostart=False, disable_autostart=False)
        with mock.patch("urja.app.get_autostart_command", return_value=None) as get_cmd, \
             mock.patch("urja.app.enable_autostart") as en, \
             mock.patch("urja.app.disable_autostart") as dis:
            rc = _handle_autostart_cli(args)
        self.assertEqual(rc, 0)
        get_cmd.assert_called_once()
        en.assert_not_called()
        dis.assert_not_called()


class FrozenPathsTests(unittest.TestCase):
    def test_frozen_bundle_and_external_runtime_paths(self):
        import sys
        from urja.actions import allowlist_path
        from urja.config import app_dir, bundle_dir, load_settings
        from urja.server import ui_dir
        from urja.speech.lwake_engine import find_embedding_model

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            app_root = root / "URJA_dist"
            meipass = app_root / "_internal"
            user_root = root / "appdata"
            (meipass / "urja" / "ui").mkdir(parents=True)
            (meipass / "lwake" / "models").mkdir(parents=True)
            emb = meipass / "lwake" / "models" / "speech-embedding.onnx"
            emb.write_bytes(b"fake-onnx")
            fake_exe = app_root / "URJA.exe"
            fake_exe.write_bytes(b"")
            (app_root / ".env").write_text(
                "WHISPER_SERVER_EXE=bin/whisper/Release/whisper-server.exe\n",
                encoding="utf-8",
            )

            with (
                mock.patch.object(sys, "frozen", True, create=True),
                mock.patch.object(sys, "_MEIPASS", str(meipass), create=True),
                mock.patch.object(sys, "executable", str(fake_exe)),
                mock.patch("urja.config.user_dir", return_value=user_root),
                mock.patch("urja.actions.user_dir", return_value=user_root),
                mock.patch("importlib.util.find_spec", return_value=None),
            ):
                self.assertEqual(app_dir(), app_root.resolve())
                self.assertEqual(bundle_dir(), meipass.resolve())
                self.assertEqual(ui_dir(), (meipass / "urja" / "ui").resolve())
                self.assertEqual(find_embedding_model(), emb.resolve())
                self.assertEqual(allowlist_path(), app_root.resolve() / "allowlist.json")
                self.assertEqual(build_autostart_command(), f'"{fake_exe.resolve()}" --tray')

                s = load_settings()
                self.assertEqual(
                    Path(s.whisper_server_exe),
                    app_root.resolve() / "bin" / "whisper" / "Release" / "whisper-server.exe",
                )
                self.assertEqual(
                    Path(s.whisper_model),
                    app_root.resolve() / "models" / "whisper" / "ggml-base.en.bin",
                )
                self.assertEqual(
                    Path(s.piper_model),
                    app_root.resolve() / "models" / "piper" / "en_US-lessac-medium.onnx",
                )
                self.assertEqual(
                    Path(s.wake_ref_dir),
                    app_root.resolve() / "models" / "wake" / "ref",
                )


if __name__ == "__main__":
    unittest.main()
