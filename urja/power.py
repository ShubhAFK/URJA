"""Deterministic voice quit and two-step safe Windows PC shutdown.

SECURITY (non-negotiable):
  * Intent matching is whole-utterance, deterministic, and runs before any LLM.
  * PC shutdown requires an explicit machine target (bare "shutdown" asks to disambiguate)
    followed by an explicit next-utterance confirmation ("confirm", "yes", or
    "yes shut down") within 10 seconds.
  * Launches ONLY C:\\Windows\\System32\\shutdown.exe via subprocess list, shell=False,
    with FIXED constant arguments ["/s", "/t", "<delay>"] (clamped 10..120, NEVER /f)
    or ["/a"] to cancel. Arguments are NEVER taken from speech or the model.
  * Third explicit exception to "no arguments" (after browser URL and Notepad note path).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .actions import allowlist_path

MIN_SHUTDOWN_DELAY_S = 10
MAX_SHUTDOWN_DELAY_S = 120
DEFAULT_SHUTDOWN_DELAY_S = 30
SHUTDOWN_CONFIRM_WINDOW_S = 10.0

# Visible closed-set Whisper confusion aliases for control commands ONLY (whole-utterance exact match,
# zero fuzzy matching). Mirrors "command_aliases" in allowlist.json as fallback if omitted.
DEFAULT_COMMAND_ALIASES: dict[str, tuple[str, ...]] = {
    "quit_app": (
        "quick program",
        "quick the program",
        "quite program",
        "equip program",
        "quick app",
        "quick the app",
        "quick urja",
        "quit urge",
        "quit orja",
        "quit erja",
        "exit urge",
        "exit orja",
        "exit erja",
        "close urge",
        "close orja",
        "urja quick",
        "urge quit",
        "orja quit",
        "erja quit",
        "aboard program",
        "a board program",
        "a bort program",
        "shut dun program",
        "shut dun the program",
        "shut dawn program",
        "shot down program",
    ),
    "shutdown_pc": (
        "shut dun pc",
        "shut dun the pc",
        "shut dun my pc",
        "shut dun computer",
        "shut dun the computer",
        "shut dun the laptop",
        "shut dun the system",
        "shut dun windows",
        "shut dawn pc",
        "shut dawn the pc",
        "shut dawn the computer",
        "shut dawn the laptop",
        "shut dawn the system",
        "shot down pc",
        "shot down the pc",
        "shot down the computer",
        "shot down the laptop",
        "shot down the system",
        "shut down the peace",
        "shut down peace",
        "shut down the piece",
        "shut down the busy",
        "power of the pc",
        "power of pc",
        "power of the computer",
        "power of the laptop",
    ),
}

_ALIAS_CACHE_KEY: tuple[Path, int, int] | None = None
_ALIAS_CACHE_VAL: dict[str, frozenset[str]] | None = None

_POLITE_LEAD_RE = re.compile(
    r"^(?:"
    r"(?:hey|ok|okay|wake\s+up)[,\s]+urja"
    r"|(?:hey|hi|ok|okay|well|so|now)"
    r"|(?:can|could|would|will)\s+you(?:\s+please)?"
    r"|i(?:'d|\s+would|\s+want|\s+need)(?:\s+like)?\s+(?:you\s+)?to"
    r"|go\s+ahead\s+and"
    r"|please"
    r"|just"
    r")(?:[,!.:;\s]+|$)",
    re.I,
)

_TRAILING_POLITE_RE = re.compile(r"(?:\s+(?:please|now|right\s+now))+$", re.I)

_APP_TARGETS = r"(?:urja(?:\s+(?:program|app|application|assistant))?|the\s+urja\s+(?:program|app|application)|(?:the\s+|this\s+|your\s+)?(?:program|app|application|assistant)|yourself)"
_PC_TARGETS = r"(?:(?:the|my|this)\s+)?(?:pc|computer|laptop|system|windows|machine|desktop)"

# 1. Explicit URJA quit (whole utterance after polite lead-ins)
_QUIT_VERB_TARGET_RE = re.compile(
    rf"^(?:quit|exit|close|abort|shut\s*down|shutdown|terminate)\s+{_APP_TARGETS}$",
    re.I,
)
_QUIT_YOURSELF_SPLIT_RE = re.compile(r"^shut\s+yourself\s+down$", re.I)
_URJA_PREFIX_QUIT_RE = re.compile(
    r"^urja[\s,]+(?:quit|exit|close|abort|terminate)(?:\s+(?:the\s+)?(?:program|app|application|yourself))?$",
    re.I,
)
_URJA_PREFIX_SHUTDOWN_PROGRAM_RE = re.compile(
    r"^urja[\s,]+(?:shut\s*down|shutdown)\s+(?:the\s+)?(?:program|app|application|yourself|urja)$",
    re.I,
)

# 2. Explicit PC shutdown (whole utterance; MUST name the machine)
_SHUTDOWN_PC_RE = re.compile(
    rf"^(?:(?:shut\s*down|shutdown|power\s+off|power\s+down|turn\s+off)\s+{_PC_TARGETS}"
    rf"|close\s+(?:the\s+|my\s+|this\s+)?(?:system|pc|computer|laptop|machine))$",
    re.I,
)
_ADDRESSED_URJA_QUIT_RE = re.compile(
    r"^(?:(?:hey|hi|ok|okay|wake\s+up)[\s,]+)?urja[\s,]+(?:(?:can|could|would|will)\s+you\s+|please\s+)*(?:quit|exit)(?:\s+please)?$",
    re.I,
)

# 3. Bare ambiguous "shutdown" / "shut down" / "power off" (no target -> disambiguate)
_AMBIGUOUS_SHUTDOWN_RE = re.compile(
    r"^(?:urja[\s,]+)?(?:shut\s*down|shutdown|power\s+off)$",
    re.I,
)

# 4. Job/countdown cancellation phrases
_CANCEL_JOB_RE = re.compile(
    r"^(?:abort|cancel|stop\s+writing|cancel\s+writing|abort\s+writing|cancel\s+job|abort\s+job)$",
    re.I,
)
_CANCEL_SHUTDOWN_RE = re.compile(
    r"^(?:cancel|stop|abort)(?:\s+(?:the\s+)?(?:pc\s+)?(?:shut\s*down|shutdown))?$",
    re.I,
)

# 5. Strict next-utterance confirmation for PC shutdown (ONLY these exact phrases)
_STRICT_CONFIRM_SET = frozenset({"confirm", "yes", "yes shut down", "yes shutdown"})

# 6. Disambiguation answers to "Do you mean the PC or the URJA program?"
_DISAMBIG_PC_RE = re.compile(
    rf"^(?:(?:shut\s*down|shutdown|power\s+off|turn\s+off|close)\s+)?{_PC_TARGETS}$",
    re.I,
)
_DISAMBIG_URJA_RE = re.compile(
    rf"^(?:(?:quit|exit|close|abort|shut\s*down|shutdown)\s+)?{_APP_TARGETS}$",
    re.I,
)


@dataclass(frozen=True)
class PowerIntent:
    kind: str   # "quit_app" | "shutdown_pc" | "ambiguous_shutdown" | "cancel_job"
    reason: str = ""


def _normalize(text: str) -> str:
    s = "".join(" " if (ord(c) < 32 or ord(c) == 127) else c for c in (text or ""))
    s = re.sub(r"\s+", " ", s).strip().lower()
    return re.sub(r"[.!?,;:]+$", "", s).strip()


def _normalize_alias_map(raw: Mapping[str, Sequence[str]]) -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}
    for kind in ("quit_app", "shutdown_pc"):
        items = raw.get(kind) or ()
        normed = {_normalize(str(x)) for x in items if isinstance(x, str) and _normalize(str(x))}
        out[kind] = frozenset(normed)
    return out


def load_command_aliases(path: Path | None = None) -> dict[str, frozenset[str]]:
    """Load closed-set control-command aliases from allowlist.json ('command_aliases'), cached by mtime."""
    global _ALIAS_CACHE_KEY, _ALIAS_CACHE_VAL
    p = path or allowlist_path()
    try:
        st = p.stat()
        key = (p, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return _normalize_alias_map(DEFAULT_COMMAND_ALIASES)

    if path is None and _ALIAS_CACHE_KEY == key and _ALIAS_CACHE_VAL is not None:
        return _ALIAS_CACHE_VAL

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        raw = data.get("command_aliases") if isinstance(data, dict) else None
    except Exception:
        raw = None

    if not isinstance(raw, dict):
        result = _normalize_alias_map(DEFAULT_COMMAND_ALIASES)
    else:
        merged: dict[str, Sequence[str]] = {}
        for kind in ("quit_app", "shutdown_pc"):
            val = raw.get(kind)
            if isinstance(val, list) and all(isinstance(x, str) for x in val):
                merged[kind] = val
            else:
                merged[kind] = DEFAULT_COMMAND_ALIASES[kind]
        result = _normalize_alias_map(merged)

    if path is None:
        _ALIAS_CACHE_KEY = key
        _ALIAS_CACHE_VAL = result
    return result


def _strip_polite_leads(text: str) -> str:
    """Strip polite/wake lead-ins while preserving bare leading 'urja' so 'urja quit' works."""
    s = text.strip()
    for _ in range(6):
        m = _POLITE_LEAD_RE.match(s)
        if not m:
            break
        nxt = s[m.end() :].strip()
        if not nxt or nxt == s:
            break
        s = nxt
    s = re.sub(r"[.!?,;:]+$", "", s).strip()
    s = _TRAILING_POLITE_RE.sub("", s).strip()
    return s


def parse_power_intent(
    text: str,
    *,
    aliases: Mapping[str, frozenset[str] | set[str] | Sequence[str]] | None = None,
) -> PowerIntent | None:
    """Deterministically classify whole-utterance quit / PC shutdown / bare shutdown / job cancel.

    Also checks the closed-set control-command alias list (whole-utterance exact match ONLY;
    no substring or fuzzy matching).
    """
    norm = _normalize(text)
    if not norm:
        return None
    body = _strip_polite_leads(norm)
    if not body:
        return None

    # Check explicit PC shutdown first (e.g. "urja shut down the pc" -> after strip -> "shut down the pc")
    body_no_urja = re.sub(r"^urja[\s,]+", "", body, flags=re.I).strip()
    if _SHUTDOWN_PC_RE.match(body) or _SHUTDOWN_PC_RE.match(body_no_urja):
        return PowerIntent("shutdown_pc", "matched shutdown_pc pattern")

    # Explicit URJA quit (must name URJA, program, app, or yourself — or "urja quit/exit/abort/close")
    if (
        _QUIT_VERB_TARGET_RE.match(body)
        or _QUIT_VERB_TARGET_RE.match(body_no_urja)
        or _QUIT_YOURSELF_SPLIT_RE.match(body)
        or _QUIT_YOURSELF_SPLIT_RE.match(body_no_urja)
        or _URJA_PREFIX_QUIT_RE.match(body)
        or _URJA_PREFIX_SHUTDOWN_PROGRAM_RE.match(body)
        or _ADDRESSED_URJA_QUIT_RE.match(norm)
    ):
        return PowerIntent("quit_app", "matched quit_app pattern")

    # Closed-set Whisper confusion aliases (whole utterance ONLY, exact membership, quit & PC shutdown only)
    alias_map = _normalize_alias_map(aliases) if aliases is not None else load_command_aliases()
    for kind in ("shutdown_pc", "quit_app"):
        aset = alias_map.get(kind, frozenset())
        if body in aset:
            return PowerIntent(kind, f"matched {kind} alias {body!r}")
        if body_no_urja and body_no_urja in aset:
            return PowerIntent(kind, f"matched {kind} alias {body_no_urja!r}")

    # Bare ambiguous "shutdown" / "shut down" / "power off"
    if _AMBIGUOUS_SHUTDOWN_RE.match(body):
        return PowerIntent("ambiguous_shutdown", "bare shutdown requires disambiguation")

    # Bare "abort" / "cancel" (only acted on when a job or countdown is running)
    if _CANCEL_JOB_RE.match(body) or _CANCEL_JOB_RE.match(body_no_urja):
        return PowerIntent("cancel_job", "matched cancel_job pattern")

    return None


def is_shutdown_confirm(text: str) -> bool:
    """Accept ONLY 'confirm', 'yes', or 'yes shut down' as the confirmation utterance."""
    norm = _normalize(text)
    norm_clean = re.sub(r"\s*,\s*", " ", norm)
    return norm_clean in _STRICT_CONFIRM_SET


def is_shutdown_cancel(text: str) -> bool:
    """Match 'cancel', 'stop', 'abort' (with optional 'shutdown') during the 30s countdown."""
    body = _strip_polite_leads(_normalize(text))
    body_no_urja = re.sub(r"^urja[\s,]+", "", body, flags=re.I).strip()
    return bool(_CANCEL_SHUTDOWN_RE.match(body) or _CANCEL_SHUTDOWN_RE.match(body_no_urja))


def parse_shutdown_disambig(text: str) -> str | None:
    """Resolve reply to 'Do you mean the PC or the URJA program?' -> 'pc' | 'urja' | None."""
    body = _strip_polite_leads(_normalize(text))
    body = re.sub(r"^(?:i\s+)?(?:mean|meant)\s+", "", body, flags=re.I).strip()
    if not body:
        return None
    if _DISAMBIG_PC_RE.match(body):
        return "pc"
    if _DISAMBIG_URJA_RE.match(body):
        return "urja"
    return None


def resolve_shutdown_exe() -> Path | None:
    """Return the verified allowlisted C:\\Windows\\System32\\shutdown.exe path."""
    windir = os.environ.get("WINDIR") or r"C:\Windows"
    cand = Path(windir) / "System32" / "shutdown.exe"
    try:
        resolved = cand.resolve(strict=True)
    except OSError:
        return None
    if resolved.is_file() and resolved.name.lower() == "shutdown.exe":
        return resolved
    return None


def clamp_shutdown_delay(delay_s: int) -> int:
    return max(MIN_SHUTDOWN_DELAY_S, min(MAX_SHUTDOWN_DELAY_S, int(delay_s)))


def build_shutdown_args(exe: Path, delay_s: int = DEFAULT_SHUTDOWN_DELAY_S) -> list[str]:
    """Fixed constant arguments for Windows shutdown: [shutdown.exe, '/s', '/t', '<delay>']. No /f."""
    return [str(exe), "/s", "/t", str(clamp_shutdown_delay(delay_s))]


def build_abort_args(exe: Path) -> list[str]:
    """Fixed constant arguments for aborting Windows shutdown: [shutdown.exe, '/a']."""
    return [str(exe), "/a"]


def run_shutdown_command(
    argv: list[str],
    runner: Callable[..., object] | None = None,
) -> tuple[bool, str]:
    """Execute shutdown.exe with shell=False and fixed argv list."""
    if runner is not None:
        res = runner(argv, shell=False)
        if isinstance(res, tuple) and len(res) == 2:
            return bool(res[0]), str(res[1])
        rc = getattr(res, "returncode", 0)
        return rc == 0, "" if rc == 0 else f"exit code {rc}"

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        cp = subprocess.run(
            argv,
            shell=False,
            capture_output=True,
            text=True,
            timeout=5.0,
            creationflags=flags,
        )
    except OSError as exc:
        return False, str(exc)
    except subprocess.TimeoutExpired:
        return False, "shutdown.exe timed out"
    if cp.returncode == 0:
        return True, ""
    detail = (cp.stderr or cp.stdout or f"exit code {cp.returncode}").strip()
    return False, detail
