"""Settings loaded from .env.

SECRET: OMNIROUTE_API_KEY is read here only. It is excluded from repr()
and must never be logged or sent to the UI.
"""
from __future__ import annotations

import ipaddress
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dotenv import dotenv_values


def app_dir() -> Path:
    """Folder holding external runtime files (repo root in dev, folder beside URJA.exe when frozen)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def bundle_dir() -> Path:
    """Folder holding bundled read-only assets (sys._MEIPASS when frozen, repo root in dev)."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _resolve_app_path(raw: str | None, default: Path) -> str:
    """Resolve an external runtime path; relative overrides resolve against app_dir() (not CWD)."""
    val = (raw or "").strip()
    if not val:
        return str(default)
    p = Path(val).expanduser()
    if not p.is_absolute():
        p = app_dir() / p
    return str(p)


def user_dir() -> Path:
    return Path(os.environ.get("APPDATA", str(Path.home()))) / "URJA"


def _is_loopback(url: str) -> bool:
    host = urlparse(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _f(env: dict, key: str, default: float) -> float:
    try:
        return float(env.get(key) or default)
    except ValueError:
        return default


@dataclass
class Settings:
    # local brain (Ollama) - must be loopback
    ollama_url: str = "http://127.0.0.1:11434"
    local_model: str = "qwen2.5:3b"
    local_num_predict: int = 250       # max tokens per local reply (LOCAL_NUM_PREDICT)
    local_num_ctx: int = 2048          # small context = less RAM
    local_num_thread: int = 0          # 0 = Ollama default (LOCAL_NUM_THREAD)
    local_keep_alive: str = "5m"       # unload from RAM after 5 min idle ("-1" = stay resident)

    # cloud brain (OpenAI-compatible)
    cloud_base_url: str = ""
    cloud_api_key: str = field(default="", repr=False)   # SECRET
    cloud_model: str = ""
    cloud_max_tokens: int = 400
    cloud_connect_timeout: float = 4.0
    cloud_first_token_timeout: float = 12.0   # also max gap between streamed chunks
    cloud_total_timeout: float = 60.0

    # routing
    route_min_words: int = 18

    # speech in/out (Stage 4)
    whisper_server_exe: str = ""
    whisper_model: str = ""
    whisper_threads: int = 4
    piper_model: str = ""
    vad_silence_s: float = 1.0
    vad_max_record_s: float = 15.0
    vad_no_speech_timeout_s: float = 4.5
    vad_min_rms: float = 320.0
    auto_tts: bool = True
    stt_prompt_enabled: bool = True
    stt_prompt_hint: str = ""
    people_in_stt_hint: bool = False
    log_command_transcripts: bool = False

    # wake word (Stage 5 - two-stage lwake + Whisper confirm)
    wake_enabled: bool = True
    wake_engine: str = "lwake"
    lwake_threshold: float = 0.16
    lwake_consensus: str = "2"
    wake_cooldown_s: float = 3.0
    wake_confirm_buffer_s: float = 2.2
    wake_post_ms: int = 200
    wake_confirm_timeout_s: float = 5.0
    wake_prompt_hint: str = "Urja."
    wake_max_gate_rms: float = 0.045
    wake_bypass_min_refs: int = 4
    wake_bypass_best2: float = 0.115
    wake_timeout_fallback_min_refs: int = 4
    wake_timeout_fallback_best2: float = 0.130
    wake_timeout_fallback_min_rms: float = 0.10
    wake_log_transcripts: bool = False
    wake_ref_dir: str = ""
    wake_phrases: str = "hey urja,hey urge,hey erja,hey orja,hey luzha,hey luja,hey luvja,hi urja,hey uja"
    wake_match_threshold: float = 0.78
    wake_followup_idle_s: float = 20.0

    # note writer ("write something" -> Documents\URJA Notes -> Notepad)
    note_use_cloud: bool = True
    note_max_rounds: int = 4
    note_max_chars: int = 30000
    note_max_seconds: float = 180.0
    note_round_timeout_s: float = 45.0
    note_local_round_timeout_s: float = 120.0
    note_local_num_ctx: int = 4096
    note_max_tokens: int = 1500

    # voice research (Tavily links-only search + SSRF-safe local fetch + cloud Groq summarize)
    tavily_api_key: str = field(default="", repr=False)
    research_max_pages: int = 6
    research_max_seconds: float = 240.0
    research_fetch_timeout_s: float = 12.0
    research_page_excerpt_chars: int = 12000
    research_max_chars: int = 30000
    research_min_call_interval_s: float = 14.0

    # voice PC shutdown safety settings
    allow_pc_shutdown: bool = True
    shutdown_delay_s: int = 30
    # unused / parked (legacy sherpa-onnx)
    wake_phrase: str = "Hey Urja"
    wake_threshold: float = 0.25
    wake_score_boost: float = 1.5
    wake_model_dir: str = ""

    def __post_init__(self):
        if not _is_loopback(self.ollama_url):
            raise ValueError("OLLAMA_URL must be a loopback address (127.0.0.1/localhost)")
        if self.cloud_base_url:
            u = urlparse(self.cloud_base_url)
            if u.scheme != "https" and not _is_loopback(self.cloud_base_url):
                raise ValueError("OMNIROUTE_BASE_URL must use https:// (key would travel in clear text)")

    @property
    def cloud_configured(self) -> bool:
        return bool(self.cloud_base_url and self.cloud_api_key and self.cloud_model)

    @property
    def tavily_configured(self) -> bool:
        return bool(self.tavily_api_key)


def load_settings() -> Settings:
    env: dict = {}
    for p in (user_dir() / ".env", app_dir() / ".env"):  # later file wins
        if p.is_file():
            env.update({k: v for k, v in dotenv_values(p).items() if v is not None})
    return Settings(
        ollama_url=env.get("OLLAMA_URL") or Settings.ollama_url,
        local_model=env.get("LOCAL_MODEL") or Settings.local_model,
        local_keep_alive=env.get("LOCAL_KEEP_ALIVE") or Settings.local_keep_alive,
        local_num_predict=max(32, min(1024, int(_f(env, "LOCAL_NUM_PREDICT", Settings.local_num_predict)))),
        local_num_thread=max(0, min(16, int(_f(env, "LOCAL_NUM_THREAD", Settings.local_num_thread)))),
        cloud_base_url=(env.get("OMNIROUTE_BASE_URL") or "").strip(),
        cloud_api_key=(env.get("OMNIROUTE_API_KEY") or "").strip(),
        cloud_model=(env.get("OMNIROUTE_MODEL") or "").strip(),
        cloud_max_tokens=int(_f(env, "CLOUD_MAX_TOKENS", Settings.cloud_max_tokens)),
        cloud_first_token_timeout=_f(env, "CLOUD_TIMEOUT_S", Settings.cloud_first_token_timeout),
        route_min_words=int(_f(env, "ROUTE_MIN_WORDS", Settings.route_min_words)),
        whisper_server_exe=_resolve_app_path(env.get("WHISPER_SERVER_EXE"), app_dir() / "bin" / "whisper" / "Release" / "whisper-server.exe"),
        whisper_model=_resolve_app_path(env.get("WHISPER_MODEL"), app_dir() / "models" / "whisper" / "ggml-base.en.bin"),
        whisper_threads=max(1, min(8, int(_f(env, "WHISPER_THREADS", Settings.whisper_threads)))),
        piper_model=_resolve_app_path(env.get("PIPER_MODEL"), app_dir() / "models" / "piper" / "en_US-lessac-medium.onnx"),
        vad_silence_s=max(0.5, min(5.0, _f(env, "VAD_SILENCE_S", Settings.vad_silence_s))),
        vad_max_record_s=max(3.0, min(60.0, _f(env, "VAD_MAX_RECORD_S", Settings.vad_max_record_s))),
        vad_no_speech_timeout_s=max(1.5, min(15.0, _f(env, "VAD_NO_SPEECH_TIMEOUT_S", Settings.vad_no_speech_timeout_s))),
        vad_min_rms=max(50.0, min(5000.0, _f(env, "VAD_MIN_RMS", Settings.vad_min_rms))),
        auto_tts=(env.get("AUTO_TTS", "1").strip().lower() not in ("0", "false", "no")),
        stt_prompt_enabled=(env.get("STT_PROMPT_ENABLED", "1").strip().lower() not in ("0", "false", "no")),
        stt_prompt_hint=(env.get("STT_PROMPT_HINT") or "").strip(),
        people_in_stt_hint=(env.get("PEOPLE_IN_STT_HINT", "0").strip().lower() in ("1", "true", "yes")),
        log_command_transcripts=(env.get("LOG_COMMAND_TRANSCRIPTS", "0").strip().lower() in ("1", "true", "yes")),
        wake_enabled=(env.get("WAKE_ENABLED", "1").strip().lower() not in ("0", "false", "no")),
        wake_engine=(env.get("WAKE_ENGINE") or Settings.wake_engine).strip().lower(),
        lwake_threshold=max(0.01, min(1.0, _f(env, "LWAKE_THRESHOLD", Settings.lwake_threshold))),
        lwake_consensus=(env.get("LWAKE_CONSENSUS") or Settings.lwake_consensus).strip().lower(),
        wake_cooldown_s=max(0.5, min(30.0, _f(env, "WAKE_COOLDOWN_S", Settings.wake_cooldown_s))),
        wake_confirm_buffer_s=max(1.5, min(4.0, _f(env, "WAKE_CONFIRM_BUFFER_S", Settings.wake_confirm_buffer_s))),
        wake_post_ms=max(0, min(1000, int(_f(env, "WAKE_POST_MS", Settings.wake_post_ms)))),
        wake_confirm_timeout_s=max(0.5, min(20.0, _f(env, "WAKE_CONFIRM_TIMEOUT_S", Settings.wake_confirm_timeout_s))),
        wake_prompt_hint=(env.get("WAKE_PROMPT_HINT") if "WAKE_PROMPT_HINT" in env else Settings.wake_prompt_hint).strip(),
        wake_max_gate_rms=max(0.015, min(0.25, _f(env, "WAKE_MAX_GATE_RMS", Settings.wake_max_gate_rms))),
        wake_bypass_min_refs=max(1, min(10, int(_f(env, "WAKE_BYPASS_MIN_REFS", Settings.wake_bypass_min_refs)))),
        wake_bypass_best2=max(0.01, min(0.50, _f(env, "WAKE_BYPASS_BEST2", Settings.wake_bypass_best2))),
        wake_timeout_fallback_min_refs=max(1, min(10, int(_f(env, "WAKE_TIMEOUT_FALLBACK_MIN_REFS", Settings.wake_timeout_fallback_min_refs)))),
        wake_timeout_fallback_best2=max(0.01, min(0.50, _f(env, "WAKE_TIMEOUT_FALLBACK_BEST2", Settings.wake_timeout_fallback_best2))),
        wake_timeout_fallback_min_rms=max(0.01, min(0.50, _f(env, "WAKE_TIMEOUT_FALLBACK_MIN_RMS", Settings.wake_timeout_fallback_min_rms))),
        wake_log_transcripts=(env.get("WAKE_LOG_TRANSCRIPTS", "0").strip().lower() in ("1", "true", "yes")),
        wake_ref_dir=_resolve_app_path(env.get("WAKE_REF_DIR"), app_dir() / "models" / "wake" / "ref"),
        wake_phrases=(env.get("WAKE_PHRASES") or Settings.wake_phrases).strip(),
        wake_match_threshold=max(0.4, min(1.0, _f(env, "WAKE_MATCH_THRESHOLD", Settings.wake_match_threshold))),
        wake_followup_idle_s=max(5.0, min(120.0, _f(env, "WAKE_FOLLOWUP_IDLE_S", Settings.wake_followup_idle_s))),
        note_use_cloud=(env.get("NOTE_USE_CLOUD", "1").strip().lower() not in ("0", "false", "no")),
        note_max_rounds=max(1, min(10, int(_f(env, "NOTE_MAX_ROUNDS", Settings.note_max_rounds)))),
        note_max_chars=max(500, min(200000, int(_f(env, "NOTE_MAX_CHARS", Settings.note_max_chars)))),
        note_max_seconds=max(10.0, min(600.0, _f(env, "NOTE_MAX_SECONDS", Settings.note_max_seconds))),
        note_round_timeout_s=max(5.0, min(180.0, _f(env, "NOTE_ROUND_TIMEOUT_S", Settings.note_round_timeout_s))),
        note_local_round_timeout_s=max(10.0, min(300.0, _f(env, "NOTE_LOCAL_ROUND_TIMEOUT_S", Settings.note_local_round_timeout_s))),
        note_local_num_ctx=max(2048, min(8192, int(_f(env, "NOTE_LOCAL_NUM_CTX", Settings.note_local_num_ctx)))),
        note_max_tokens=max(256, min(4096, int(_f(env, "NOTE_MAX_TOKENS", Settings.note_max_tokens)))),
        tavily_api_key=(env.get("TAVILY_API_KEY") or "").strip(),
        research_max_pages=max(1, min(12, int(_f(env, "RESEARCH_MAX_PAGES", Settings.research_max_pages)))),
        research_max_seconds=max(30.0, min(600.0, _f(env, "RESEARCH_MAX_SECONDS", Settings.research_max_seconds))),
        research_fetch_timeout_s=max(3.0, min(45.0, _f(env, "RESEARCH_FETCH_TIMEOUT_S", Settings.research_fetch_timeout_s))),
        research_page_excerpt_chars=max(2000, min(30000, int(_f(env, "RESEARCH_PAGE_EXCERPT_CHARS", Settings.research_page_excerpt_chars)))),
        research_max_chars=max(2000, min(100000, int(_f(env, "RESEARCH_MAX_CHARS", Settings.research_max_chars)))),
        research_min_call_interval_s=max(0.0, min(60.0, _f(env, "RESEARCH_MIN_CALL_INTERVAL_S", Settings.research_min_call_interval_s))),
        allow_pc_shutdown=(env.get("ALLOW_PC_SHUTDOWN", "1").strip().lower() not in ("0", "false", "no")),
        shutdown_delay_s=max(10, min(120, int(_f(env, "SHUTDOWN_DELAY_S", Settings.shutdown_delay_s)))),
        wake_phrase=(env.get("WAKE_PHRASE") or Settings.wake_phrase).strip(),
        wake_threshold=max(0.01, min(1.0, _f(env, "WAKE_THRESHOLD", Settings.wake_threshold))),
        wake_score_boost=max(0.1, min(10.0, _f(env, "WAKE_SCORE_BOOST", Settings.wake_score_boost))),
        wake_model_dir=_resolve_app_path(env.get("WAKE_MODEL_DIR"), app_dir() / "models" / "wake" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"),
    )
