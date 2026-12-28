"""Resident whisper-server.exe client (127.0.0.1 only, shell=False, no temp files).

The ggml model stays loaded in whisper-server.exe RAM while URJA runs.
A Windows Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) ensures no orphan
whisper-server.exe survives even if Python terminates unexpectedly.
"""
from __future__ import annotations

import atexit
import ctypes
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

BIND_HOST = "127.0.0.1"
_NOISE_RE = re.compile(r"\[(?:BLANK_AUDIO|MUSIC|SILENCE|APPLAUSE|LAUGHTER)\]|^\((?:silence|inaudible)\)$", re.I)


class WhisperError(Exception):
    pass


class WhisperBusyError(WhisperError):
    """Raised when a non-blocking wake confirm skips because STT is busy."""


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((BIND_HOST, 0))
        return int(s.getsockname()[1])


def _attach_kill_on_close_job(proc: subprocess.Popen):
    """Tie child process lifetime to our process via a Windows Job Object."""
    if sys.platform != "win32":
        return None
    try:
        k32 = ctypes.windll.kernel32
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
        JobObjectExtendedLimitInformation = 9
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info))
        k32.AssignProcessToJobObject(job, int(proc._handle))
        return job
    except Exception:
        return None


class WhisperServer:
    def __init__(self, exe_path: str | Path, model_path: str | Path, threads: int = 4):
        self.exe_path = Path(exe_path)
        self.model_path = Path(model_path)
        self.threads = max(1, min(8, int(threads)))
        self.port: int | None = None
        self.pid: int | None = None
        self._proc: subprocess.Popen | None = None
        self._job = None
        self._client: httpx.Client | None = None
        self._lock = threading.Lock()
        self._req_lock = threading.Lock()

    @property
    def configured(self) -> bool:
        return self.exe_path.is_file() and self.model_path.is_file()

    def build_command(self, port: int) -> list[str]:
        return [
            str(self.exe_path.resolve()),
            "--host", BIND_HOST,
            "--port", str(port),
            "-m", str(self.model_path.resolve()),
            "-t", str(self.threads),
            "-l", "en",
            "-nt",          # no timestamps
            "-sns",         # suppress non-speech tokens
            "-ng",          # CPU only
        ]

    def start(self, timeout_s: float = 20.0) -> None:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                return
            if not self.configured:
                raise WhisperError(
                    f"Missing whisper-server.exe ({self.exe_path}) or model ({self.model_path})"
                )
            port = _pick_free_port()
            cmd = self.build_command(port)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self._proc = subprocess.Popen(
                cmd,
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=str(self.exe_path.resolve().parent),
                creationflags=flags,
            )
            self.port = port
            self.pid = self._proc.pid
            self._job = _attach_kill_on_close_job(self._proc)
            atexit.register(self.stop)
            self._client = httpx.Client(
                base_url=f"http://{BIND_HOST}:{port}",
                timeout=httpx.Timeout(connect=2.0, read=60.0, write=10.0, pool=5.0),
                trust_env=False,
            )

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise WhisperError(f"whisper-server exited early (code {self._proc.returncode})")
            try:
                r = self._client.get("/")
                if r.status_code < 500:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.15)
        self.stop()
        raise WhisperError("whisper-server did not become ready on 127.0.0.1")

    @property
    def busy(self) -> bool:
        return self._req_lock.locked()

    def transcribe(
        self,
        wav_bytes: bytes,
        prompt: str | None = None,
        timeout_s: float | None = None,
        skip_if_busy: bool = False,
    ) -> str:
        if not wav_bytes:
            return ""
        if skip_if_busy and self._req_lock.locked():
            raise WhisperBusyError("whisper-server busy with real request")
        if not self._proc or self._proc.poll() is not None:
            self.start()
        assert self._client is not None
        form_data = {"response_format": "json"}
        if prompt:
            form_data["prompt"] = prompt
        req_timeout = (
            httpx.Timeout(connect=1.0, read=float(timeout_s), write=1.0, pool=1.0)
            if timeout_s is not None
            else None
        )
        acquired = self._req_lock.acquire(blocking=not skip_if_busy)
        if not acquired:
            raise WhisperBusyError("whisper-server busy with real request")
        try:
            try:
                r = self._client.post(
                    "/inference",
                    files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                    data=form_data,
                    timeout=req_timeout,
                )
            except httpx.HTTPError as e:
                raise WhisperError(f"whisper-server request failed: {e}") from e
        finally:
            self._req_lock.release()
        if r.status_code != 200:
            raise WhisperError(f"whisper-server HTTP {r.status_code}")
        raw = (r.json().get("text") or "").strip()
        cleaned = _NOISE_RE.sub("", raw).strip()
        return re.sub(r"\s+", " ", cleaned)

    def stop(self) -> None:
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
            proc = self._proc
            self._proc = None
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
            if self._job is not None and sys.platform == "win32":
                try:
                    ctypes.windll.kernel32.CloseHandle(self._job)
                except Exception:
                    pass
                self._job = None
            self.port = None
            self.pid = None
