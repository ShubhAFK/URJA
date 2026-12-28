"""Voice-triggered note / schedule / letter / code snippet writer -> Documents\\URJA Notes -> Notepad.

SECURITY & PRIVACY:
  * Resolves Documents via Win32 SHGetKnownFolderPath(FOLDERID_Documents) so OneDrive-redirected
    Documents folders work reliably; writes ONLY inside Documents\\URJA Notes\\.
  * URJA builds the filename (urja-YYYYMMDD-HHMM-<slug>.<ext>); the model never chooses a path
    or extension. Exclusive file creation (O_CREAT | O_EXCL) never overwrites existing files.
  * Dangerous extensions (.bat, .cmd, .ps1, .vbs, .exe, .lnk, .reg, .js, .hta, .scr, .msi) are
    explicitly blocked and mapped to .txt.
  * Path containment is verified before writing, before partial renaming, and before launching
    Notepad.
  * Logs ONLY job id, brain, rounds, chars, seconds, stop reason, and filename — NEVER logs
    the user's request text or the generated content.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import datetime
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .brain.cloud import CloudError
from .brain.local import LocalError
from .config import Settings, user_dir
from .logging_utils import log_line

ALLOWED_EXTENSIONS = frozenset({".c", ".cpp", ".py", ".java", ".html", ".css", ".sql", ".md", ".txt"})
BLOCKED_EXTENSIONS = frozenset({
    ".bat", ".cmd", ".ps1", ".vbs", ".exe", ".lnk", ".reg", ".js", ".hta", ".scr", ".msi",
})
_WIN_RESERVED_NAMES = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
})

_LEAD_IN_RE = re.compile(
    r"^(?:"
    r"(?:hey|ok|okay|wake\s+up)[,\s]+urja"
    r"|urja"
    r"|(?:hey|hi|ok|okay|well|so|now)"
    r"|(?:can|could|would|will)\s+you(?:\s+please)?"
    r"|i(?:'d|\s+would|\s+want|\s+need)(?:\s+like)?\s+(?:you\s+)?to"
    r"|go\s+ahead\s+and"
    r"|please"
    r"|just"
    r")(?:[,!.:;\s]+|$)",
    re.I,
)

_WRITE_START_RE = re.compile(
    r"^(write|draft|compose|create|make|generate|plan)\b[\s,]*"
    r"(?:(?:for\s+me|me|us)\b[\s,]*)?"
    r"(?:(?:a|an|the|some|my|this|out)\b[\s,]*)*(.*)$",
    re.I,
)
_IN_NOTEPAD_RE = re.compile(r"\b(?:in|into|to|on)\s+notepad\b", re.I)
_PRIVATE_RE = re.compile(r"\b(?:privately|offline|locally|local\s+only)\b", re.I)

# Near-misses that must stay normal chat / non-writing commands
_NEAR_MISS_RE = re.compile(
    r"^(?:"
    r"make\s+(?:it\s+)?(?:louder|quieter|softer|brighter|darker|dimmer|bigger|smaller|faster|slower|stop)"
    r"|make\s+(?:sense|sure|room|way|friends|money|fun|believe|up(?:\s+your\s+mind)?|a\s+(?:call|phone\s+call|joke|noise|sound|guess|wish|deal|decision|mistake))"
    r"|write\s+down\s+(?:my\s+)?wake\s+word\b"
    r"|create\s+(?:an?\s+)?(?:alarm|timer|reminder|folder|account|password\s+for\s+windows)"
    r"|plan\s+to\b"
    r"|generate\s+(?:a\s+)?(?:random\s+number|dice|coin)"
    r")",
    re.I,
)
_NON_WRITE_QUESTION_RE = re.compile(
    r"^(?:what|why|how|who|when|where|which|is|are|do|does|did|explain|define|tell\s+me\s+about)\b",
    re.I,
)

# Bare contentless schedule / note requests that require one short clarifying question
_BARE_SCHEDULE_RE = re.compile(
    r"^(?:my\s+|a\s+|the\s+)?"
    r"(?:day|daily\s+schedule|schedule|plan|day\s+plan|daily\s+plan|routine|timetable|to[\s-]?do\s+list|itinerary)"
    r"(?:\s+(?:for\s+)?(?:today|tomorrow|this\s+week|the\s+day|me|please))*$",
    re.I,
)
_BARE_NOTE_RE = re.compile(
    r"^(?:something|a\s+note|note|notes|file|a\s+file|document|text|a\s+letter|letter|code|a\s+program|program)"
    r"(?:\s+(?:for\s+me|please))*$",
    re.I,
)
_SCHEDULE_HINT_RE = re.compile(
    r"\b(?:schedule|timetable|routine|itinerary|agenda|plan\s+(?:my|the|a)\s+day|daily\s+plan|day\s+plan|to[\s-]?do)\b",
    re.I,
)
_LETTER_HINT_RE = re.compile(
    r"\b(?:letter|application|email|mail|cover\s+letter|leave\s+application|resignation|apology|invitation)\b",
    re.I,
)

_BLOCKED_EXT_TOKEN_RE = re.compile(
    r"(?:\.(?:bat|cmd|ps1|vbs|exe|lnk|reg|js|hta|scr|msi)\b"
    r"|\b(?:batch\s+(?:file|script)|powershell(?:\s+script)?|vbscript|javascript|js\s+(?:file|code|script|program)|registry\s+file)\b)",
    re.I,
)


@dataclass(frozen=True)
class WriteIntent:
    raw_request: str
    topic: str
    kind: str                 # "schedule" | "code" | "letter" | "note"
    ext: str                  # guaranteed in ALLOWED_EXTENSIONS
    force_local: bool
    needs_clarification: bool
    clarification_question: str = ""


@dataclass(frozen=True)
class NoteResult:
    ok: bool
    job_id: str
    brain: str                # "cloud" | "local"
    rounds: int
    chars: int
    seconds: float
    stop_reason: str          # "done" | "canceled" | "repetition" | "restart" | "low-novelty" | ...
    partial: bool
    file_path: Path | None
    filename: str
    spoken_message: str
    ui_message: str


def documents_dir() -> Path:
    """Resolve Windows Documents via SHGetKnownFolderPath (supports OneDrive redirection)."""
    if sys.platform == "win32":
        try:
            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", wt.DWORD),
                    ("Data2", wt.WORD),
                    ("Data3", wt.WORD),
                    ("Data4", ctypes.c_ubyte * 8),
                ]

            folder_id = _GUID(
                0xFDD39AD0, 0x238F, 0x46AF,
                (ctypes.c_ubyte * 8)(0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7),
            )
            ptr = ctypes.c_wchar_p()
            hr = ctypes.windll.shell32.SHGetKnownFolderPath(
                ctypes.byref(folder_id), 0, None, ctypes.byref(ptr)
            )
            if hr == 0 and ptr.value:
                path_str = ptr.value
                ctypes.windll.ole32.CoTaskMemFree(ptr)
                return Path(path_str)
            if ptr:
                ctypes.windll.ole32.CoTaskMemFree(ptr)
        except Exception:
            pass
    return Path.home() / "Documents"


def notes_dir(base_dir: Path | None = None) -> Path:
    """Return Documents\\URJA Notes\\ (creating it if missing).

    If Windows Controlled Folder Access blocks writing to Documents, falls back
    cleanly to %APPDATA%\\URJA\\Notes and logs a clear notice (never modifies OS settings).
    """
    if base_dir is not None:
        target = Path(base_dir)
        target.mkdir(parents=True, exist_ok=True)
        return target

    primary = documents_dir() / "URJA Notes"
    try:
        primary.mkdir(parents=True, exist_ok=True)
        # Verify directory is actually writable (Controlled Folder Access can allow exists() yet block file creation)
        probe = primary / f".urja-probe-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        fd = os.open(str(probe), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        probe.unlink(missing_ok=True)
        return primary
    except OSError as exc:
        fallback = user_dir() / "Notes"
        fallback.mkdir(parents=True, exist_ok=True)
        log_line(
            f"[urja-note] Documents folder unavailable ({type(exc).__name__}; check Windows Controlled Folder Access); "
            f"using fallback {fallback}"
        )
        return fallback


def infer_extension(request: str) -> str:
    """Deterministically infer a safe file extension from the spoken request."""
    s = (request or "").strip()
    if not s:
        return ".txt"

    # Explicit dangerous/scriptable extensions always map to .txt
    if _BLOCKED_EXT_TOKEN_RE.search(s):
        return ".txt"

    low = s.lower()
    if re.search(r"(?:^|\W)(?:c\+\+|cpp|c\s+plus\s+plus)(?:$|\W)", low):
        return ".cpp"
    if re.search(
        r"\bc\s+(?:program|code|function|snippet|source|file|language|script|solution)\b"
        r"|\b(?:in|using)\s+c\b(?:\s+language)?|\b\.c\b",
        low,
    ):
        return ".c"
    if re.search(r"\bpython\b|\b\.py\b|\bpy\s+(?:script|program|code|file)\b", low):
        return ".py"
    if re.search(r"\bjava\b(?!\s*script)|\b\.java\b", low):
        return ".java"
    if re.search(r"\bhtml\b|\bweb\s*page\b|\b\.html?\b", low):
        return ".html"
    if re.search(r"\bcss\b|\bstyle\s*sheet\b|\b\.css\b", low):
        return ".css"
    if re.search(r"\bsql\b|\b\.sql\b", low):
        return ".sql"
    if re.search(r"\bmarkdown\b|\b\.md\b|\bmd\s+file\b", low):
        return ".md"
    return ".txt"


def sanitize_slug(text: str, max_len: int = 40) -> str:
    """Sanitize any string into a safe a-z0-9- slug (max 40 chars, no traversal or device names)."""
    raw = (text or "").strip().lower()
    # Strip path traversal segments before slugifying so "../../x" becomes "x"
    raw = raw.replace("\\", "/")
    parts = [p for p in raw.split("/") if p and p not in (".", "..")]
    candidate = parts[-1] if ("/" in raw and parts) else raw
    candidate = _IN_NOTEPAD_RE.sub(" ", candidate)
    candidate = _PRIVATE_RE.sub(" ", candidate)
    candidate = re.sub(r"^(?:write|draft|compose|create|make|generate|plan)\b[\s,]*", "", candidate)
    candidate = re.sub(r"^(?:for\s+me|me|a|an|the|some|my)\b[\s,]*", "", candidate)
    slug = re.sub(r"[^a-z0-9]+", "-", candidate).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    slug = slug[: max(1, int(max_len))].strip("-")
    if not slug or slug in _WIN_RESERVED_NAMES:
        return "note"
    return slug


def verify_contained(path: Path, root: Path) -> Path:
    """Verify path resolves strictly inside root with an allowlisted extension."""
    root_res = root.resolve()
    parent_res = path.parent.resolve()
    if not parent_res.is_relative_to(root_res):
        raise ValueError(f"Path escapes notes folder: {path}")
    resolved = path.resolve(strict=False)
    if resolved == root_res or not resolved.is_relative_to(root_res):
        raise ValueError(f"Path escapes notes folder: {path}")
    ext = resolved.suffix.lower()
    if ext in BLOCKED_EXTENSIONS or ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Disallowed note extension: {ext}")
    return resolved


def create_note_file(
    root: Path,
    slug: str,
    ext: str,
    content: str,
    *,
    now: datetime.datetime | None = None,
    partial: bool = False,
) -> Path:
    """Atomically create a new note file (never overwrites) inside root and verify containment."""
    root.mkdir(parents=True, exist_ok=True)
    safe_ext = ext.lower() if (ext.lower() in ALLOWED_EXTENSIONS and ext.lower() not in BLOCKED_EXTENSIONS) else ".txt"
    safe_slug = sanitize_slug(slug)
    ts = (now or datetime.datetime.now()).strftime("%Y%m%d-%H%M")
    suffix_tag = "-partial" if partial else ""

    for n in range(1, 500):
        collide = "" if n == 1 else f"-{n}"
        name = f"urja-{ts}-{safe_slug}{suffix_tag}{collide}{safe_ext}"
        cand = root / name
        resolved = verify_contained(cand, root)
        try:
            fd = os.open(str(resolved), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            continue
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
        except Exception:
            try:
                resolved.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return resolved
    raise RuntimeError("Could not allocate a unique note filename")


def rename_to_partial(path: Path, root: Path) -> Path:
    """Rename an existing note file inside root to include a '-partial' suffix without overwriting."""
    src = verify_contained(path, root)
    stem = src.stem
    ext = src.suffix.lower()
    if stem.endswith("-partial"):
        return src
    for n in range(1, 500):
        collide = "" if n == 1 else f"-{n}"
        cand = root / f"{stem}-partial{collide}{ext}"
        dst = verify_contained(cand, root)
        if dst.exists():
            continue
        src.rename(dst)
        return dst
    raise RuntimeError("Could not allocate a unique -partial filename")


def _strip_lead_ins(text: str) -> str:
    s = text.strip()
    for _ in range(6):
        m = _LEAD_IN_RE.match(s)
        if not m:
            break
        nxt = s[m.end() :].strip()
        if not nxt or nxt == s:
            break
        s = nxt
    return s


def parse_write_intent(text: str) -> WriteIntent | None:
    """Deterministically detect voice/text writing requests before the LLM."""
    raw = "".join(" " if (ord(c) < 32 or ord(c) == 127) else c for c in (text or ""))
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return None

    low = re.sub(r"[.!?,;:]+$", "", raw.lower()).strip()
    stripped = _strip_lead_ins(low)
    stripped = re.sub(r"[.!?,;:]+$", "", stripped).strip()
    if not stripped:
        return None

    # Never hijack explicit non-writing near-misses or questions
    if _NEAR_MISS_RE.match(stripped):
        return None
    if _NON_WRITE_QUESTION_RE.match(stripped) and not _IN_NOTEPAD_RE.search(stripped):
        return None
    if re.match(r"^(?:open|launch|start|run|search|google|look\s+up|find|locate)\b", stripped, re.I):
        return None

    has_in_notepad = bool(_IN_NOTEPAD_RE.search(stripped))
    m = _WRITE_START_RE.match(stripped)
    if not m and not has_in_notepad:
        return None

    verb = m.group(1).lower() if m else "write"
    body = m.group(2).strip() if m else stripped
    body = _IN_NOTEPAD_RE.sub(" ", body).strip()
    force_local = bool(_PRIVATE_RE.search(stripped))
    clean_body = _PRIVATE_RE.sub(" ", body)
    clean_body = re.sub(r"\s+", " ", clean_body).strip(" ,.:;!?")

    # Guard against bare "make ..." / "create ..." / "plan ..." phrases that aren't writing tasks
    if verb == "make" and not has_in_notepad:
        if not clean_body:
            return None
        if re.match(r"^(?:me\s+)?(?:happy|sad|angry|laugh|smile|coffee|tea|dinner|lunch|breakfast)\b", clean_body):
            return None

    ext = infer_extension(clean_body or stripped)
    if ext in (".c", ".cpp", ".py", ".java", ".html", ".css", ".sql"):
        kind = "code"
    elif verb == "plan" or _SCHEDULE_HINT_RE.search(stripped):
        kind = "schedule"
    elif _LETTER_HINT_RE.search(stripped):
        kind = "letter"
    else:
        kind = "note"

    # Determine whether the request lacks actual content and needs one short clarifying question
    needs_clarification = False
    question = ""
    if not clean_body or _BARE_NOTE_RE.match(clean_body):
        needs_clarification = True
        question = (
            "What should be in it? Tell me your tasks and times."
            if kind == "schedule"
            else "What should I write about?"
        )
    elif kind == "schedule" and _BARE_SCHEDULE_RE.match(clean_body):
        needs_clarification = True
        question = "What should be in it? Tell me your tasks and times."

    # Keep original casing/punctuation for prompt quality while preserving stripped mode flags
    prompt_request = _IN_NOTEPAD_RE.sub(" ", raw)
    prompt_request = _PRIVATE_RE.sub(" ", prompt_request)
    prompt_request = re.sub(r"\s+", " ", prompt_request).strip()

    return WriteIntent(
        raw_request=prompt_request,
        topic=clean_body or kind,
        kind=kind,
        ext=ext,
        force_local=force_local,
        needs_clarification=needs_clarification,
        clarification_question=question,
    )


def build_note_messages(intent: WriteIntent, now: datetime.datetime | None = None) -> list[dict]:
    """Build system + user messages with current local date/weekday and raw-content-only rules."""
    cur = now or datetime.datetime.now()
    tomorrow = cur + datetime.timedelta(days=1)
    date_line = (
        f"Current local date: {cur.strftime('%A, %B')} {cur.day}, {cur.year}. "
        f"Tomorrow is {tomorrow.strftime('%A, %B')} {tomorrow.day}, {tomorrow.year}."
    )
    sys_parts = [
        "You are a file-writing engine.",
        "Output ONLY the raw file content.",
        "Do NOT include markdown code fences (```), preambles like 'Here is', or any closing commentary or explanation.",
        date_line,
    ]
    if intent.kind == "schedule":
        sys_parts.append(
            "Format the schedule in clean plain text with aligned times (for example: '06:00  Gym'). "
            "Include every commitment the user mentioned and NEVER invent commitments they did not mention. "
            "If the user gave only a few items, you may add sensible gaps such as meals or short breaks "
            "and clearly label each added item with '(suggestion)'."
        )
    elif intent.kind == "code":
        sys_parts.append(
            f"Write clean, complete, well-formatted source code suitable for a {intent.ext} file. "
            "Output ONLY the source code with no markdown fences and no prose outside code comments."
        )
    elif intent.kind == "letter":
        sys_parts.append("Write clean plain text ready to save and send, with appropriate date and structure.")
    else:
        sys_parts.append("Write clean, well-structured plain text.")

    return [
        {"role": "system", "content": " ".join(sys_parts)},
        {"role": "user", "content": intent.raw_request},
    ]


def build_continue_messages(
    intent: WriteIntent,
    accumulated: str,
    now: datetime.datetime | None = None,
    tail_lines: int = 40,
) -> list[dict]:
    """Build a continuation prompt using the original request + last ~40 lines."""
    base = build_note_messages(intent, now=now)
    lines = accumulated.splitlines()
    tail = "\n".join(lines[-max(5, int(tail_lines)) :])
    return [
        base[0],
        {
            "role": "user",
            "content": (
                f"Original request: {intent.raw_request}\n\n"
                f"Content written so far (last {min(len(lines), tail_lines)} lines):\n"
                f"{tail}\n\n"
                "Continue exactly where this stops. Do not repeat anything already written. "
                "Output ONLY the continuation."
            ),
        },
    ]


_CHATTER_LEAD_RE = re.compile(
    r"^(?:(?:sure|certainly|of\s+course|okay|ok|here(?:'s|\s+is|\s+are)|below\s+is)[^\n]*:\s*\n+)+",
    re.I,
)
_CHATTER_TAIL_RE = re.compile(
    r"\n+(?:let\s+me\s+know\s+if|hope\s+this\s+helps|feel\s+free\s+to|i\s+hope\s+this)[^\n]*$",
    re.I,
)
_FENCE_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_+#.-]*\s*\n(.*?)```", re.S)


def clean_generated_text(text: str, ext: str = ".txt") -> str:
    """Defensively strip markdown code fences and leading/trailing model chatter."""
    s = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not s:
        return ""
    if ext != ".md":
        m = _FENCE_BLOCK_RE.search(s)
        if m and (s.startswith("```") or _CHATTER_LEAD_RE.match(s)):
            s = m.group(1).strip()
        else:
            s = re.sub(r"^```[a-zA-Z0-9_+#.-]*\s*\n?", "", s)
            s = re.sub(r"\n?```\s*$", "", s)
    s = _CHATTER_LEAD_RE.sub("", s).strip()
    s = _CHATTER_TAIL_RE.sub("", s).strip()
    return s


def trim_overlap(existing: str, chunk: str, max_lines: int = 40) -> str:
    """Remove any suffix of existing duplicated at the start of chunk."""
    if not existing or not chunk:
        return chunk
    ex_lines = existing.splitlines()
    ch_lines = chunk.splitlines()
    max_k = min(len(ex_lines), len(ch_lines), max_lines)
    for k in range(max_k, 0, -1):
        if [l.rstrip() for l in ex_lines[-k:]] == [l.rstrip() for l in ch_lines[:k]]:
            rem = "\n".join(ch_lines[k:])
            return rem.lstrip("\n")

    # Character-level suffix/prefix fallback for mid-line continuations
    tail = existing[-400:]
    max_c = min(len(tail), len(chunk))
    for k in range(max_c, 15, -1):
        if tail.endswith(chunk[:k]):
            return chunk[k:]
    return chunk


def looks_like_restart(existing: str, chunk: str) -> bool:
    """Return True if a continuation chunk restarted from the top of existing."""
    ex = existing.strip()
    ch = chunk.strip()
    if len(ex) < 40 or len(ch) < 20:
        return False
    ex_lines = [l.strip() for l in ex.splitlines() if l.strip()]
    ch_lines = [l.strip() for l in ch.splitlines() if l.strip()]
    if len(ex_lines) >= 2 and len(ch_lines) >= 2:
        if ex_lines[:2] == ch_lines[:2]:
            return True
    prefix_len = min(50, len(ex), len(ch))
    if prefix_len >= 25 and ex[:prefix_len] == ch[:prefix_len]:
        return True
    return False


def detect_repetition(text: str) -> bool:
    """Detect >= 4 consecutive identical non-empty lines or a repeated multi-line block."""
    lines = [re.sub(r"\s+", " ", l).strip() for l in (text or "").splitlines() if l.strip()]
    if len(lines) < 4:
        return False
    # 1. >= 4 consecutive identical lines
    run = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1]:
            run += 1
            if run >= 4:
                return True
        else:
            run = 1
    # 2. Repeated contiguous block of >= 3 lines (appearing back-to-back)
    n = len(lines)
    for size in range(3, min(15, n // 2 + 1)):
        for i in range(0, n - 2 * size + 1):
            if lines[i : i + size] == lines[i + size : i + 2 * size]:
                return True
    return False


def novel_content_ratio(existing: str, trimmed_chunk: str, raw_chunk: str) -> float:
    """Fraction of genuinely new content added by a continuation chunk."""
    raw_len = len(raw_chunk.strip())
    if raw_len == 0:
        return 0.0
    trim_len = len(trimmed_chunk.strip())
    if trim_len == 0:
        return 0.0
    existing_lines = {l.strip() for l in existing.splitlines() if l.strip()}
    new_lines = [l.strip() for l in trimmed_chunk.splitlines() if l.strip()]
    if not new_lines:
        return 0.0
    novel_chars = sum(len(l) for l in new_lines if l not in existing_lines)
    total_chars = sum(len(l) for l in new_lines)
    line_ratio = novel_chars / max(1, total_chars)
    trim_ratio = trim_len / max(1, raw_len)
    return min(line_ratio, trim_ratio)


def _join_continuation(existing: str, addition: str) -> str:
    if not existing:
        return addition
    if not addition:
        return existing
    if existing.endswith("\n") or addition.startswith("\n"):
        return existing + addition
    return existing + "\n" + addition


def _short_stop_explanation(reason: str) -> str:
    return {
        "canceled": "writing was canceled",
        "repetition": "stopped because output started repeating",
        "restart": "stopped because continuation restarted from the top",
        "low-novelty": "stopped because continuation added little new text",
        "max-rounds": "reached the round limit",
        "max-chars": "reached the maximum length",
        "max-seconds": "reached the time limit",
        "timeout": "timed out waiting for the model",
        "empty": "the model returned empty output",
        "empty-continuation": "continuation returned empty output",
        "error": "the model hit an error",
    }.get(reason, f"stopped early ({reason})")


class NoteWriter:
    """Runs one bounded note-writing job with cloud-first/local-fallback, continuation, and safe file IO."""

    def __init__(
        self,
        settings: Settings,
        cloud,
        local,
        *,
        notes_root: Path | None = None,
        now_fn: Callable[[], datetime.datetime] | None = None,
    ):
        self.s = settings
        self.cloud = cloud
        self.local = local
        self._notes_root = notes_root
        self._active_root: Path | None = None
        self._now_fn = now_fn or datetime.datetime.now

    def _root(self) -> Path:
        if self._active_root is None:
            self._active_root = notes_dir(self._notes_root)
        return self._active_root

    def _call_round(
        self,
        messages: list[dict],
        brain: str,
        cancel: threading.Event,
        remaining_s: float,
        on_chunk: Callable[[str], None] | None,
    ) -> tuple[str, str, str]:
        """Run one round on preferred brain; on cloud failure fall back once to local.

        Returns (chunk_text, finish_reason, actual_brain).
        """
        if brain == "cloud":
            try:
                rt = min(float(self.s.note_round_timeout_s), max(2.0, float(remaining_s)))
                txt, fr = self.cloud.generate_round(
                    messages,
                    cancel,
                    max_tokens=self.s.note_max_tokens,
                    round_timeout_s=rt,
                    on_chunk=on_chunk,
                )
                return txt, fr, "cloud"
            except CloudError:
                if cancel.is_set():
                    return "", "canceled", "cloud"
                # Single fallback to local (no cloud retry loop)
                brain = "local"

        rt_loc = float(self.s.note_local_round_timeout_s)
        txt, dr = self.local.generate_round(
            messages,
            cancel,
            num_ctx=self.s.note_local_num_ctx,
            num_predict=self.s.note_max_tokens,
            round_timeout_s=rt_loc,
            on_chunk=on_chunk,
        )
        return txt, dr, "local"

    def run(
        self,
        intent: WriteIntent,
        cancel: threading.Event,
        *,
        on_progress: Callable[[float, int], None] | None = None,
    ) -> NoteResult:
        job_id = uuid.uuid4().hex[:8]
        t0 = time.monotonic()
        now = self._now_fn()
        root = self._root()

        use_cloud = bool(self.s.note_use_cloud and not intent.force_local and getattr(self.cloud, "available", False))
        active_brain = "cloud" if use_cloud else "local"

        accumulated = ""
        rounds = 0
        stop_reason = "done"
        partial = False
        file_path: Path | None = None
        last_prog_t = 0.0
        live_chars = 0

        def _on_chunk(tok: str) -> None:
            nonlocal last_prog_t, live_chars
            live_chars += len(tok)
            if on_progress is not None:
                now_t = time.monotonic()
                if now_t - last_prog_t >= 0.25:
                    last_prog_t = now_t
                    on_progress(now_t - t0, live_chars)

        for r_idx in range(1, self.s.note_max_rounds + 1):
            if cancel.is_set():
                stop_reason = "canceled"
                partial = True
                break
            elapsed = time.monotonic() - t0
            if active_brain == "cloud" and elapsed >= self.s.note_max_seconds:
                stop_reason = "max-seconds"
                partial = True
                break

            rounds = r_idx
            if r_idx == 1:
                msgs = build_note_messages(intent, now=now)
            else:
                msgs = build_continue_messages(intent, accumulated, now=now, tail_lines=40)

            remaining = max(1.0, self.s.note_max_seconds - (time.monotonic() - t0))
            try:
                raw_chunk, finish_reason, active_brain = self._call_round(
                    msgs, active_brain, cancel, remaining, _on_chunk
                )
            except LocalError as exc:
                stop_reason = "timeout" if "timeout" in str(exc).lower() else "error"
                partial = True
                break
            except Exception:
                stop_reason = "error"
                partial = True
                break

            if cancel.is_set() or finish_reason == "canceled":
                cleaned_part = clean_generated_text(raw_chunk, intent.ext)
                if cleaned_part and not accumulated:
                    accumulated = cleaned_part
                stop_reason = "canceled"
                partial = True
                break

            cleaned = clean_generated_text(raw_chunk, intent.ext)
            if not cleaned:
                stop_reason = "empty" if r_idx == 1 else "empty-continuation"
                partial = True
                break

            if r_idx == 1:
                accumulated = cleaned
            else:
                if looks_like_restart(accumulated, cleaned):
                    stop_reason = "restart"
                    partial = True
                    break
                trimmed = trim_overlap(accumulated, cleaned, max_lines=40)
                if not trimmed.strip():
                    stop_reason = "low-novelty"
                    partial = True
                    break
                if novel_content_ratio(accumulated, trimmed, cleaned) < 0.10:
                    stop_reason = "low-novelty"
                    partial = True
                    break
                accumulated = _join_continuation(accumulated, trimmed)

            live_chars = len(accumulated)
            if on_progress is not None:
                on_progress(time.monotonic() - t0, live_chars)

            if len(accumulated) > self.s.note_max_chars:
                accumulated = accumulated[: self.s.note_max_chars].rstrip()
                stop_reason = "max-chars"
                partial = True
                break

            if detect_repetition(accumulated):
                stop_reason = "repetition"
                partial = True
                break

            if active_brain == "cloud" and (time.monotonic() - t0) >= self.s.note_max_seconds:
                if finish_reason == "length":
                    stop_reason = "max-seconds"
                    partial = True
                break

            if finish_reason != "length":
                stop_reason = "done"
                partial = False
                break

            if r_idx >= self.s.note_max_rounds:
                stop_reason = "max-rounds"
                partial = True
                break

        # Persist generated content (exclusively created inside root; rename with -partial on any early stop)
        if accumulated.strip():
            file_path = create_note_file(
                root,
                intent.topic,
                intent.ext,
                accumulated.rstrip() + "\n",
                now=now,
                partial=False,
            )
            if partial:
                file_path = rename_to_partial(file_path, root)

        dt = time.monotonic() - t0
        fname = file_path.name if file_path is not None else ""
        # PRIVACY: log ONLY metadata + filename, NEVER request text or generated content
        log_line(
            f"[urja-note] job={job_id} brain={active_brain} rounds={rounds} "
            f"chars={len(accumulated)} sec={dt:.1f} stop={stop_reason} file={fname or 'none'}"
        )

        if file_path is None:
            why = _short_stop_explanation(stop_reason)
            msg = f"Writing canceled." if stop_reason == "canceled" else f"Couldn't write the file: {why}."
            return NoteResult(
                ok=False, job_id=job_id, brain=active_brain, rounds=rounds, chars=0,
                seconds=dt, stop_reason=stop_reason, partial=partial, file_path=None,
                filename="", spoken_message=msg, ui_message=msg,
            )

        if partial:
            why = _short_stop_explanation(stop_reason)
            msg = f"Stopped early: {why}. Saved {fname} and opened it in Notepad."
        else:
            msg = f"Done. I wrote {fname} and opened it in Notepad."

        return NoteResult(
            ok=not partial,
            job_id=job_id,
            brain=active_brain,
            rounds=rounds,
            chars=len(accumulated),
            seconds=dt,
            stop_reason=stop_reason,
            partial=partial,
            file_path=file_path,
            filename=fname,
            spoken_message=msg,
            ui_message=msg,
        )
