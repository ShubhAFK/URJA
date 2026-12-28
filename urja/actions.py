"""Allowlisted local actions: open apps, open allowlisted HTTPS sites, web search, & find files.

SECURITY:
  * Only apps explicitly listed in allowlist.json may be launched.
  * App launches use subprocess.Popen([exe_path], shell=False) with zero arguments.
  * EXCEPTION (Stage 3b): web search and allowlisted site opening pass ONE single
    URJA-built https:// URL as the sole argument: subprocess.Popen([exe_path, url], shell=False).
  * EXCEPTION 2 (Note writer): opening a URJA-generated note in Notepad passes ONE single
    absolute file path inside Documents\\URJA Notes\\: subprocess.Popen([notepad_exe, file_path], shell=False).
  * URJA never opens a URL spoken or typed by the user; search queries are stripped
    of control chars, capped at 200 chars, and percent-encoded with safe="".
  * Search host and all "sites" entries are validated at load time (https, host
    present, no userinfo); invalid entries disable that action.
  * Never falls back to OS default browser (os.startfile / webbrowser).
  * No arbitrary shell, no delete, no write, no network send.
  * File search walks ONLY allowlisted search_roots (filenames only, no symlinks
    or junctions outside roots, bounded depth/entries/results).
"""
from __future__ import annotations

import datetime
import fnmatch
import json
import os
import re
import subprocess
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from .config import app_dir, user_dir
from .memory import UserMemory, load_memory
from .world_clock import format_world_clock

DEFAULT_SEARCH_URL = "https://www.google.com/search?q="
DEFAULT_BROWSERS = ("chrome", "edge")
MAX_SEARCH_QUERY_CHARS = 200
STT_COMMAND_HINT_WORDS = ("quit", "shutdown", "program", "cancel", "confirm", "research")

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

_OPEN_RE = re.compile(
    r"^(?:/open\b[\s,]*|(?:open(?:\s+up)?|launch|start|run)\b[\s,]*(?:(?:the|my|an?|app|application|site|website)\s+)*)(.*)$",
    re.I,
)
_SEARCH_RE = re.compile(
    r"^(?:/search\b[\s,]*|(?:search(?:\s+(?:the\s+web|online|google))?|google|look\s+up|lookup)\b[\s,]*(?:for\s+)?)(.*)$",
    re.I,
)
_LOOK_PRONOUN_UP_RE = re.compile(r"^look\s+(it|that|this|them|something|anything|one)\s+up$", re.I)
_PRONOUN_ONLY = frozenset({
    "it", "that", "this", "them", "me", "something", "anything", "one", "for me",
    "it up", "that up", "this up", "them up",
})
_REUSABLE_PRONOUNS = frozenset({"it", "that", "this", "it up", "that up", "this up"})
_BROWSER_SUFFIX_RE = re.compile(
    r"^(?:(.*?)\s+)?(?:on|in|using|via)\s+(?:(?:the)\s+)?(?:(?:google|microsoft)\s+)?(chrome|edge)\s*$",
    re.I,
)
_SEARCH_TAIL_RE = re.compile(
    r"(?:\s+(?:on|in)\s+(?:the\s+)?(?:browser|web|internet|google)"
    r"|\s+online"
    r"|\s+(?:for\s+me|please|now))+$",
    re.I,
)

_FIND_EXPLICIT_RE = re.compile(
    r"^(?:/find\b[\s,]*|(?:find|locate)\b[\s,]*(?:for\s+)?(?:my\s+)?(?:files?|docs?|documents?)\b[\s,]*(?:(?:named|called|matching|like)\s+)?)(.*)$",
    re.I,
)
_FIND_SHORT_RE = re.compile(
    r"^(?:find|locate)\b[\s,]+(?:my\s+)?(?!out\b|a\s+way\b|what\b|why\b|how\b|who\b|when\b|where\b)(.+)$",
    re.I,
)
_QUESTION_WORDS = re.compile(r"\b(what|why|how|who|when|where|which|explain|meaning)\b", re.I)

_CLOCK_TIME_RE = re.compile(
    r"^(?:tell\s+me\s+)?(?:what(?:'s|s|\s+is)\s+the\s+time"
    r"|what\s+time\s+(?:is\s+it|it\s+is)"
    r"|the\s+time"
    r"|current\s+time)"
    r"(?:\s+(?:right\s+now|now|at\s+the\s+moment|here|today|please))*$",
    re.I,
)
_CLOCK_DATE_RE = re.compile(
    r"^(?:tell\s+me\s+)?(?:what(?:'s|s|\s+is)\s+(?:the\s+date|the\s+day|today(?:'s|s)?\s+date|today)"
    r"|what\s+(?:date|day)\s+(?:is\s+it|it\s+is)"
    r"|what\s+today(?:'s|s)?\s+date\s+is"
    r"|today(?:'s|s)\s+date"
    r"|the\s+date)"
    r"(?:\s+(?:today|right\s+now|now|here|please))*$",
    re.I,
)
_CLOCK_BOTH_RE = re.compile(
    r"^(?:tell\s+me\s+)?(?:what(?:'s|s|\s+is)\s+the\s+(?:day|date)\s+and\s+time"
    r"|what\s+(?:day|date)\s+and\s+time\s+(?:is\s+it|it\s+is)"
    r"|what\s+time\s+and\s+(?:day|date)\s+(?:is\s+it|it\s+is))"
    r"(?:\s+(?:right\s+now|now|today|please))*$",
    re.I,
)
_WORLD_CLOCK_TIME_RE = re.compile(
    r"^(?:tell\s+me\s+)?(?:what(?:'s|s|\s+is)\s+(?:the\s+)?(?:current\s+)?time"
    r"|what\s+time\s+(?:is\s+it|it\s+is)"
    r"|(?:the\s+)?current\s+time"
    r"|(?:the\s+)?time)"
    r"(?:\s+(?:right\s+now|now|currently))?"
    r"\s+(?:in|at|for)\s+(.+)$",
    re.I,
)
_WORLD_CLOCK_DATE_RE = re.compile(
    r"^(?:tell\s+me\s+)?(?:what(?:'s|s|\s+is)\s+(?:the\s+date|the\s+day|today(?:'s|s)?\s+date)"
    r"|what\s+(?:date|day)\s+(?:is\s+it|it\s+is)"
    r"|(?:the\s+)?date)"
    r"(?:\s+(?:today|right\s+now|now))?"
    r"\s+(?:in|at|for)\s+(.+)$",
    re.I,
)
_WORLD_CLOCK_BOTH_RE = re.compile(
    r"^(?:tell\s+me\s+)?(?:what(?:'s|s|\s+is)\s+the\s+(?:day|date)\s+and\s+time"
    r"|what\s+(?:day|date)\s+and\s+time\s+(?:is\s+it|it\s+is)"
    r"|what\s+time\s+and\s+(?:day|date)\s+(?:is\s+it|it\s+is))"
    r"\s+(?:in|at|for)\s+(.+)$",
    re.I,
)
_STOP_LISTEN_RE = re.compile(
    r"^(?:stop(?:\s+listening)?|never\s*mind|that(?:'s|s|\s+is)\s+all)"
    r"(?:\s+(?:urja|please|thanks|thank\s+you))?$",
    re.I,
)
_MEM_CREATOR_RE = re.compile(
    r"^(?:(?:tell\s+me|do\s+you\s+know)\s+)?(?:"
    r"who\s+(?:made|created|built|developed|programmed|designed)\s+(?:you|urja)"
    r"|who(?:'s|s|\s+is)\s+your\s+(?:creator|maker|developer|author|owner)"
    r"|what(?:'s|s|\s+is)\s+your\s+(?:creator|maker)(?:'s|s)?\s+name"
    r")(?:\s+(?:urja|please))?$",
    re.I,
)
_MEM_USER_NAME_RE = re.compile(
    r"^(?:(?:tell\s+me|do\s+you\s+know)\s+)?(?:"
    r"what(?:'s|s|\s+is)\s+my\s+name"
    r"|my\s+name"
    r"|who\s+am\s+i"
    r")(?:\s+(?:urja|please))?$",
    re.I,
)
_MEM_DOB_RE = re.compile(
    r"^(?:(?:tell\s+me|do\s+you\s+know)\s+)?(?:"
    r"what(?:'s|s|\s+is)\s+(?:his|her|my|your\s+creator(?:'s|s)?)\s+(?:date\s+of\s+birth|dob|birthday|birth\s+date)"
    r"|when\s+(?:was\s+(?:he|she|i|your\s+creator)|am\s+i)\s+born"
    r"|when(?:'s|s|\s+is)\s+(?:his|her|my|your\s+creator(?:'s|s)?)\s+(?:birthday|date\s+of\s+birth|dob)"
    r"|(?:his|her|my)\s+(?:date\s+of\s+birth|dob|birthday)"
    r")(?:\s+(?:urja|please))?$",
    re.I,
)


def _matches_dob_query(text: str, creator_name: str = "") -> bool:
    """Match creator/user DOB questions using generic pronouns or the dynamic creator_name from memory.json."""
    if _MEM_DOB_RE.match(text):
        return True
    cname = re.sub(r"\s+", " ", (creator_name or "").strip())
    if not cname:
        return False
    parts = [re.escape(p) for p in cname.split() if p]
    if not parts:
        return False
    if len(parts) == 1:
        name_pat = parts[0]
    else:
        tail = r"\s+".join(parts[1:])
        name_pat = rf"{parts[0]}(?:\s+{tail})?"
    dyn_re = re.compile(
        rf"^(?:(?:tell\s+me|do\s+you\s+know)\s+)?(?:"
        rf"what(?:'s|s|\s+is)\s+{name_pat}(?:'s|s)?\s+(?:date\s+of\s+birth|dob|birthday|birth\s+date)"
        rf"|when\s+was\s+{name_pat}\s+born"
        rf"|when(?:'s|s|\s+is)\s+{name_pat}(?:'s|s)?\s+(?:birthday|date\s+of\s+birth|dob)"
        rf"|{name_pat}(?:'s|s)?\s+(?:date\s+of\s+birth|dob|birthday)"
        rf")(?:\s+(?:urja|please))?$",
        re.I,
    )
    return bool(dyn_re.match(text))


@dataclass
class ActionResult:
    handled: bool
    ok: bool
    kind: str         # "open_app" | "open_site" | "web_search" | "find_files" | "clock" | "stop_listen" | "denied" | ""
    message: str
    target: str = ""
    reason: str = ""


def allowlist_path() -> Path:
    """Return the active allowlist.json (%APPDATA%\\URJA overrides app folder)."""
    override = user_dir() / "allowlist.json"
    if override.is_file():
        return override
    return app_dir() / "allowlist.json"


def validate_https_url(url: object, label: str = "URL") -> str:
    """Validate that url is a safe https:// URL with a host and no userinfo."""
    if not isinstance(url, str) or not url:
        raise ValueError(f"{label} must be a non-empty string")
    if any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in url):
        raise ValueError(f"{label} must not contain whitespace or control characters")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"{label} must use https://")
    if not parsed.netloc or not parsed.hostname:
        raise ValueError(f"{label} must include a valid host")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"{label} must not contain userinfo")
    return url


def _validate_aliases(raw_aliases: object, label: str) -> list[str]:
    if raw_aliases is None:
        return []
    if not isinstance(raw_aliases, list):
        raise ValueError(f"{label} must be a list of strings")
    out: list[str] = []
    for item in raw_aliases:
        if not isinstance(item, str):
            raise ValueError(f"{label} entries must be strings")
        norm = normalize_for_intent(item)
        if not norm:
            raise ValueError(f"{label} entries must not be empty")
        if norm not in out:
            out.append(norm)
    return out


def _validate_apps(cfg: dict) -> dict:
    apps_raw = cfg.get("apps")
    apps: dict[str, dict] = {}
    app_aliases: dict[str, str] = {}
    apps_error: str | None = None

    if apps_raw is not None:
        if not isinstance(apps_raw, dict):
            apps_error = "'apps' in allowlist.json must be an object"
        else:
            for name, spec in apps_raw.items():
                key = normalize_for_intent(str(name))
                if not key:
                    apps_error = "app name in allowlist.json must not be empty"
                    break
                if not isinstance(spec, dict):
                    apps_error = f"apps.{name} must be an object"
                    break
                exe_val = spec.get("exe")
                paths_val = spec.get("paths")
                paths: list[str] = []
                if exe_val is not None:
                    if not isinstance(exe_val, str) or not exe_val.strip():
                        apps_error = f"apps.{name}.exe must be a non-empty string"
                        break
                    paths.append(exe_val.strip())
                if paths_val is not None:
                    if not isinstance(paths_val, list):
                        apps_error = f"apps.{name}.paths must be a list of strings"
                        break
                    for p in paths_val:
                        if not isinstance(p, str) or not p.strip():
                            apps_error = f"apps.{name}.paths entries must be non-empty strings"
                            break
                        paths.append(p.strip())
                    if apps_error is not None:
                        break
                try:
                    aliases = _validate_aliases(spec.get("aliases"), f"apps.{name}.aliases")
                except ValueError as e:
                    apps_error = str(e)
                    break
                apps[key] = {"raw_name": str(name), "paths": paths, "aliases": aliases}
                app_aliases[key] = key
                for a in aliases:
                    app_aliases.setdefault(a, key)

    return {
        "apps": apps,
        "app_aliases": app_aliases,
        "apps_error": apps_error,
    }


def _validate_web_and_sites(cfg: dict) -> dict:
    """Validate apps, web.search_url, sites, and all aliases at load time."""
    web_raw = cfg.get("web")
    search_url = DEFAULT_SEARCH_URL
    search_error: str | None = None
    browsers = list(DEFAULT_BROWSERS)

    if web_raw is not None:
        if not isinstance(web_raw, dict):
            search_error = "'web' in allowlist.json must be an object"
        else:
            if "search_url" in web_raw:
                try:
                    search_url = validate_https_url(web_raw["search_url"], "web.search_url")
                except ValueError as e:
                    search_error = str(e)
            raw_b = web_raw.get("browsers")
            if isinstance(raw_b, list) and raw_b:
                browsers = [str(b).strip().lower() for b in raw_b if str(b).strip()]

    sites_raw = cfg.get("sites")
    sites: dict[str, str] = {}
    site_aliases: dict[str, str] = {}
    sites_error: str | None = None
    if sites_raw is not None:
        if not isinstance(sites_raw, dict):
            sites_error = "'sites' in allowlist.json must be an object"
        else:
            validated: dict[str, str] = {}
            validated_aliases: dict[str, str] = {}
            for name, raw_entry in sites_raw.items():
                key = normalize_for_intent(str(name))
                if not key:
                    sites_error = "site name in allowlist.json must not be empty"
                    break
                try:
                    if isinstance(raw_entry, str):
                        url = validate_https_url(raw_entry, f"sites.{name}")
                        aliases: list[str] = []
                    elif isinstance(raw_entry, dict):
                        url = validate_https_url(raw_entry.get("url"), f"sites.{name}.url")
                        aliases = _validate_aliases(raw_entry.get("aliases"), f"sites.{name}.aliases")
                    else:
                        raise ValueError(f"sites.{name} must be an HTTPS URL string or {{url, aliases}} object")
                except ValueError as e:
                    sites_error = str(e)
                    break
                validated[key] = url
                validated_aliases[key] = key
                for a in aliases:
                    validated_aliases.setdefault(a, key)
            if sites_error is None:
                sites = validated
                site_aliases = validated_aliases

    v_apps = _validate_apps(cfg)
    return {
        "search_url": search_url,
        "search_error": search_error,
        "browsers": browsers,
        "sites": sites,
        "site_aliases": site_aliases,
        "sites_error": sites_error,
        **v_apps,
    }


def load_allowlist(path: Path | None = None) -> dict:
    p = path or allowlist_path()
    if not p.is_file():
        data: dict = {"apps": {}, "search_roots": [], "search_options": {}}
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("allowlist.json must be a JSON object")
    data["_validated"] = _validate_web_and_sites(data)
    return data


def _expand_path(raw: str) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(raw.strip()))
    return Path(expanded)


def _strip_polite(s: str) -> str:
    s = s.strip().strip(".,!?\"'")
    while True:
        prev = s
        s = re.sub(r"\s+(?:please|now|for\s+me|app|application|site|website)$", "", s, flags=re.I)
        s = s.strip().strip(".,!?\"'")
        if s == prev:
            break
    return s


def _strip_lead_ins(t: str) -> str:
    while t:
        m = _LEAD_IN_RE.match(t)
        if not m:
            break
        t = t[m.end():].strip()
    return t


def _strip_search_fillers(raw: str) -> tuple[str, str | None]:
    """Strip web-filler suffixes and extract optional Chrome/Edge selection."""
    body = raw.strip()
    browser: str | None = None
    for _ in range(4):
        b_new, br = _split_browser_suffix(body)
        if br and browser is None:
            browser = br
            body = b_new
            continue
        b_trim = _SEARCH_TAIL_RE.sub("", body).strip()
        if b_trim != body:
            body = b_trim
            continue
        break
    if body.lower().startswith("for "):
        body = body[4:].strip()
    return body, browser


def _sanitize_search_query(raw: str) -> str:
    cleaned = "".join(" " if (ord(c) < 32 or ord(c) == 127) else c for c in raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:MAX_SEARCH_QUERY_CHARS].strip()


def _split_browser_suffix(raw: str) -> tuple[str, str | None]:
    if m := _BROWSER_SUFFIX_RE.match(raw.strip()):
        return (m.group(1) or "").strip(), m.group(2).lower()
    return raw.strip(), None


def normalize_for_intent(text: str) -> str:
    """Normalize typed/transcribed text before deterministic intent parsing."""
    s = "".join(" " if (ord(c) < 32 or ord(c) == 127) else c for c in (text or ""))
    s = re.sub(r"\s+", " ", s).strip().lower()
    return re.sub(r"[.!?,;:]+$", "", s).strip()


_COMMAND_VERB_ANY_RE = re.compile(
    r"\b(?:open|launch|start|run|search|google|look\s+up|lookup|find|locate)\b", re.I
)


def explain_intent(text: str, *, creator_name: str = "") -> tuple[tuple[str, str, str | None] | None, str]:
    """Parse intent and return (intent_tuple_or_None, diagnostic_reason)."""
    t = normalize_for_intent(text)
    if not t:
        return None, "empty utterance"
    t = _strip_lead_ins(t)
    t = re.sub(r"[.!?,;:]+$", "", t).strip()
    if not t:
        return None, "only lead-in words"

    if _STOP_LISTEN_RE.match(t):
        return ("stop_listen", "", None), "matched stop phrase"
    if len(t.split()) <= 10:
        if _CLOCK_BOTH_RE.match(t):
            return ("clock", "both", None), "matched built-in clock (both)"
        if _CLOCK_TIME_RE.match(t):
            return ("clock", "time", None), "matched built-in clock (time)"
        if _CLOCK_DATE_RE.match(t):
            return ("clock", "date", None), "matched built-in clock (date)"
    if len(t.split()) <= 12:
        if m := _WORLD_CLOCK_BOTH_RE.match(t):
            place = m.group(1).strip()
            if place and not _QUESTION_WORDS.search(place):
                return ("clock", "both", place), f"matched world clock (both, {place})"
        if m := _WORLD_CLOCK_TIME_RE.match(t):
            place = m.group(1).strip()
            if place and not _QUESTION_WORDS.search(place):
                return ("clock", "time", place), f"matched world clock (time, {place})"
        if m := _WORLD_CLOCK_DATE_RE.match(t):
            place = m.group(1).strip()
            if place and not _QUESTION_WORDS.search(place):
                return ("clock", "date", place), f"matched world clock (date, {place})"
        if _MEM_CREATOR_RE.match(t):
            return ("memory", "creator", None), "matched local creator memory"
        if _MEM_USER_NAME_RE.match(t):
            return ("memory", "user_name", None), "matched local user-name memory"
        if _matches_dob_query(t, creator_name):
            return ("memory", "dob", None), "matched local dob memory"

    if m := _LOOK_PRONOUN_UP_RE.match(t):
        return ("web_search", m.group(1).lower(), None), "matched pronoun look-up phrase"

    if m := _SEARCH_RE.match(t):
        body, browser = _strip_search_fillers(m.group(1))
        query = _sanitize_search_query(body)
        reason = "matched search verb" if query else "empty search query after stripping fillers"
        return ("web_search", query, browser), reason

    if m := _OPEN_RE.match(t):
        target = _strip_polite(m.group(1))
        reason = "matched open verb" if target else "empty open target"
        return ("open", target, None), reason

    if m := _FIND_EXPLICIT_RE.match(t):
        query = _strip_polite(m.group(1))
        reason = "matched explicit find-files phrase" if query else "empty find-files query"
        return ("find_files", query, None), reason

    if m := _FIND_SHORT_RE.match(t):
        query = _strip_polite(m.group(1))
        if query and len(query.split()) <= 3 and "?" not in t and not _QUESTION_WORDS.search(query):
            return ("find_files", query, None), "matched short find phrase"
        return None, "rejected by find_short (question word or >3 words)"

    if re.match(r"^(?:find|locate)\b", t, re.I):
        return None, "rejected by find_short (filler/question word after find)"
    if _COMMAND_VERB_ANY_RE.search(t):
        return None, "command verb not at start after lead-in strip"
    return None, "no command pattern matched"


def parse_intent(text: str) -> tuple[str, str, str | None] | None:
    """Return (kind, arg, browser_pref) or None for normal chat."""
    intent, _ = explain_intent(text)
    return intent


class ActionRunner:
    def __init__(
        self,
        allowlist_file: Path | None = None,
        launcher=None,
        now_fn=None,
        memory: UserMemory | None = None,
    ):
        self._file = allowlist_file
        self._launcher = launcher or self._default_launch
        self._now_fn = now_fn or datetime.datetime.now
        self._memory = memory if memory is not None else load_memory()
        self.apps_enabled = True
        self.search_enabled = True
        self.sites_enabled = True
        self.apps_error: str | None = None
        self.search_error: str | None = None
        self.sites_error: str | None = None
        self._cache_key: tuple[Path, int, int] | None = None
        self._cache_cfg: dict | None = None
        self._validate_on_init()

    def _validate_on_init(self) -> None:
        try:
            self._load()
        except Exception as e:
            self.apps_enabled = False
            self.search_enabled = False
            self.sites_enabled = False
            self.apps_error = str(e)
            self.search_error = str(e)
            self.sites_error = str(e)

    @staticmethod
    def _default_launch(exe: Path, url: str | None = None) -> None:
        # shell=False, explicit exe path from allowlist only.
        # Only web search / allowlisted sites pass a single URJA-built https:// URL.
        cmd = [str(exe)] if url is None else [str(exe), url]
        proc = subprocess.Popen(cmd, shell=False, close_fds=True, cwd=str(exe.parent))
        rc = proc.poll()
        if isinstance(rc, int) and rc != 0:
            raise OSError(f"{exe.name} exited immediately with code {rc}")

    def _load(self) -> dict:
        p = self._file or allowlist_path()
        try:
            st = p.stat()
            key = (p, int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            key = None
        if key is not None and key == self._cache_key and self._cache_cfg is not None:
            return self._cache_cfg
        cfg = load_allowlist(self._file)
        v = cfg["_validated"]
        self.apps_error = v["apps_error"]
        self.search_error = v["search_error"]
        self.sites_error = v["sites_error"]
        self.apps_enabled = v["apps_error"] is None
        self.search_enabled = v["search_error"] is None
        self.sites_enabled = v["sites_error"] is None
        self._cache_key = key
        self._cache_cfg = cfg
        return cfg

    def stt_prompt_hint(self, max_items: int = 8) -> str:
        """Build a short Whisper vocabulary hint from allowlisted app/site names + control words."""
        names: list[str] = []
        try:
            cfg = self._load()
            v = cfg["_validated"]
            for k in v["apps"]:
                names.append(k.title())
            for k in v["sites"]:
                t = k.title()
                if t not in names:
                    names.append(t)
        except Exception:
            pass
        trimmed = names[: max(1, int(max_items))]
        seen_low = {w.lower() for w in trimmed}
        for cw in STT_COMMAND_HINT_WORDS:
            if cw.lower() not in seen_low:
                trimmed.append(cw)
                seen_low.add(cw.lower())
        return ", ".join(trimmed) + "." if trimmed else ""

    def _clock_reply(self, mode: str, place: str | None = None) -> ActionResult:
        now = self._now_fn()
        if place:
            found, msg = format_world_clock(place, mode, now)
            return ActionResult(True, found, "clock", msg, target=place)
        h = now.hour % 12 or 12
        ampm = "PM" if now.hour >= 12 else "AM"
        time_str = f"{h}:{now.minute:02d} {ampm}"
        date_str = f"{now.strftime('%A')}, {now.strftime('%B')} {now.day}"
        if mode == "time":
            msg = f"It's {time_str}."
        elif mode == "date":
            msg = f"Today is {date_str}."
        else:
            msg = f"Today is {date_str}, and it's {time_str}."
        return ActionResult(True, True, "clock", msg)

    def _memory_reply(self, field: str) -> ActionResult | None:
        m = self._memory
        if field == "creator" and m.creator_name:
            return ActionResult(True, True, "memory", f"I was created by {m.creator_name}.")
        if field == "user_name" and m.creator_name:
            return ActionResult(True, True, "memory", f"Your name is {m.creator_name}.")
        if field == "dob" and m.creator_dob:
            who = f"{m.creator_name}'s" if m.creator_name else "Your creator's"
            return ActionResult(True, True, "memory", f"{who} date of birth is {m.creator_dob}.")
        return None

    def try_handle(self, text: str, last_target: str | None = None) -> ActionResult:
        intent, reason = explain_intent(text, creator_name=self._memory.creator_name)
        if not intent:
            return ActionResult(False, False, "", "", reason=reason)
        kind, arg, browser = intent
        if kind == "stop_listen":
            return ActionResult(True, True, "stop_listen", "Okay.", reason=reason)
        if kind == "clock":
            res = self._clock_reply(arg, place=browser)
            res.reason = reason
            return res
        if kind == "memory":
            res = self._memory_reply(arg)
            if res is not None:
                res.reason = reason
                return res
            return ActionResult(False, False, "", "", reason="memory field not configured")

        norm_arg = normalize_for_intent(arg)
        if norm_arg in _PRONOUN_ONLY:
            reusable = (norm_arg in _REUSABLE_PRONOUNS) and bool((last_target or "").strip())
            if reusable and kind in ("web_search", "open", "find_files"):
                arg = str(last_target).strip()
                reason = f"reused prior target {arg!r} for {norm_arg!r}"
            else:
                prompts = {
                    "web_search": "Search for what?",
                    "open": "Open what?",
                    "find_files": "Find what?",
                }
                msg = prompts.get(kind, "What would you like me to act on?")
                return ActionResult(
                    True,
                    False,
                    "denied",
                    msg,
                    target="",
                    reason=f"pronoun/filler target {norm_arg!r} requires clarification",
                )

        try:
            cfg = self._load()
        except Exception as e:
            return ActionResult(True, False, "denied", f"Allowlist error: {e}", target=arg, reason=f"allowlist load error: {e}")

        if kind == "open":
            return self._open(arg, cfg, reason)
        if kind == "web_search":
            return self._web_search(arg, browser, cfg, reason)
        if kind == "find_files":
            return self._find_files(arg, cfg, reason)
        return ActionResult(False, False, "", "", reason=reason)

    def _launch_app(self, exe: Path, url: str | None = None) -> None:
        if url is None:
            self._launcher(exe)
        else:
            self._launcher(exe, url)

    def open_file_in_notepad(self, file_path: Path, notes_root: Path) -> ActionResult:
        """Open a URJA-created note file inside notes_root using allowlisted notepad.exe (shell=False, 1 arg)."""
        from .notes import verify_contained

        try:
            resolved = verify_contained(Path(file_path), Path(notes_root))
        except ValueError as exc:
            return ActionResult(True, False, "denied", f"Blocked opening file: {exc}", reason=str(exc))

        try:
            cfg = self._load()
        except Exception as exc:
            return ActionResult(True, False, "denied", f"Allowlist error: {exc}", reason=str(exc))

        if not self.apps_enabled:
            return ActionResult(True, False, "denied", f"Apps disabled: {self.apps_error}", reason=self.apps_error or "")

        apps = cfg["_validated"]["apps"]
        exe = self._resolve_exe("notepad", apps)
        if not exe:
            return ActionResult(
                True, False, "denied",
                "Notepad is not available in allowlist.json.",
                target="notepad", reason="notepad exe not found in allowlist",
            )
        try:
            self._launch_app(exe, str(resolved))
        except OSError as exc:
            return ActionResult(
                True, False, "open_app",
                f"Failed to open Notepad: {exc}",
                target="notepad", reason=f"launch error: {exc}",
            )
        return ActionResult(
            True, True, "open_app",
            f"Opened {resolved.name} in Notepad.",
            target=str(resolved), reason="launched allowlisted notepad with verified note path",
        )

    def _resolve_exe(self, app_name: str, apps: dict) -> Path | None:
        spec = apps.get(app_name)
        if not isinstance(spec, dict):
            return None
        for raw in spec.get("paths") or []:
            p = _expand_path(str(raw))
            try:
                resolved = p.resolve(strict=True)
            except OSError:
                continue
            if resolved.is_file() and resolved.suffix.lower() == ".exe":
                return resolved
        return None

    def _resolve_browser(self, preferred: str | None, cfg: dict) -> tuple[str | None, Path | None, str]:
        apps: dict = cfg["_validated"]["apps"]
        if preferred:
            order = [preferred]
        else:
            order = cfg["_validated"]["browsers"] or list(DEFAULT_BROWSERS)

        for name in order:
            exe = self._resolve_exe(name, apps)
            if exe is not None:
                return name, exe, ""

        if preferred:
            return None, None, f"Browser '{preferred}' executable was not found in allowlist.json."
        tried = " or ".join(order)
        return None, None, f"No allowlisted browser ({tried}) executable was found."

    def _open(self, raw_target: str, cfg: dict, parse_reason: str = "") -> ActionResult:
        if not raw_target:
            return ActionResult(True, False, "denied", "I didn't catch which app or site to open.", reason="empty open target")

        v = cfg["_validated"]
        if v["apps_error"] is not None:
            return ActionResult(
                True, False, "denied",
                f"App opening disabled: {v['apps_error']}",
                target=raw_target,
                reason=f"apps disabled: {v['apps_error']}",
            )

        apps: dict[str, dict] = v["apps"]
        app_aliases: dict[str, str] = v["app_aliases"]
        needle = normalize_for_intent(raw_target)
        matched_app = app_aliases.get(needle)
        if matched_app is not None:
            exe = self._resolve_exe(matched_app, apps)
            if exe is None:
                return ActionResult(
                    True, False, "open_app",
                    f"{matched_app.title()} is allowlisted, but no executable was found at its configured paths.",
                    target=matched_app,
                    reason=f"exe missing on disk for app {matched_app!r}",
                )
            try:
                self._launch_app(exe)
            except OSError as e:
                return ActionResult(
                    True, False, "open_app",
                    f"Could not open {matched_app.title()}: {e}",
                    target=matched_app,
                    reason=f"launch failed for {matched_app!r}: {e}",
                )
            via = f"matched alias {needle!r} -> {matched_app!r}" if needle != matched_app else parse_reason
            return ActionResult(True, True, "open_app", f"Opening {matched_app.title()}.", target=matched_app, reason=via)

        # Check allowlisted HTTPS sites + aliases (optionally with "on chrome" / "on edge")
        site_body, browser_pref = _split_browser_suffix(raw_target)
        site_needle = _strip_polite(site_body).lower()
        if v["sites_error"] is not None:
            return ActionResult(
                True, False, "denied",
                f"Site opening disabled: {v['sites_error']}",
                target=site_needle,
                reason=f"sites disabled: {v['sites_error']}",
            )

        sites: dict[str, str] = v["sites"]
        site_aliases: dict[str, str] = v["site_aliases"]
        site_key = site_aliases.get(site_needle)
        if site_key is not None and site_key in sites:
            url = sites[site_key]
            bname, exe, err = self._resolve_browser(browser_pref, cfg)
            if exe is None:
                return ActionResult(True, False, "open_site", err, target=site_key, reason=err)
            try:
                self._launch_app(exe, url)
            except OSError as e:
                return ActionResult(
                    True, False, "open_site",
                    f"Could not open {site_key} in {bname}: {e}",
                    target=site_key,
                    reason=f"launch failed for site {site_key!r}: {e}",
                )
            via = f"matched site alias {site_needle!r} -> {site_key!r}" if site_needle != site_key else parse_reason
            return ActionResult(True, True, "open_site", f"Opening {site_key.title()} in {bname.title()}.", target=site_key, reason=via)

        allowed_apps = ", ".join(sorted(apps.keys())) or "none"
        allowed_sites = ", ".join(sorted(sites.keys())) or "none"
        return ActionResult(
            True, False, "denied",
            f"I don't have {raw_target} in my allowed apps or sites. Allowed apps: {allowed_apps}. Sites: {allowed_sites}.",
            target=raw_target,
            reason=f"unknown target {raw_target!r} (no exact match in apps/sites or aliases)",
        )

    def _web_search(self, query: str, browser_pref: str | None, cfg: dict, parse_reason: str = "") -> ActionResult:
        v = cfg["_validated"]
        if v["search_error"] is not None:
            return ActionResult(True, False, "denied", f"Web search disabled: {v['search_error']}", target=query, reason=f"search disabled: {v['search_error']}")
        if not query:
            return ActionResult(True, False, "denied", "I didn't catch what to search for.", reason="empty search query after stripping fillers")
        if v["apps_error"] is not None:
            return ActionResult(True, False, "denied", f"Browser lookup disabled: {v['apps_error']}", target=query, reason=f"apps disabled: {v['apps_error']}")

        bname, exe, err = self._resolve_browser(browser_pref, cfg)
        if exe is None:
            return ActionResult(True, False, "web_search", err, target=query, reason=err)

        encoded = urllib.parse.quote(query, safe="")
        url = v["search_url"] + encoded
        try:
            self._launch_app(exe, url)
        except OSError as e:
            return ActionResult(True, False, "web_search", f"Could not launch {bname}: {e}", target=query, reason=f"browser launch failed: {e}")
        return ActionResult(True, True, "web_search", f"Searching in {bname.title()} for {query}.", target=query, reason=parse_reason)

    @staticmethod
    def build_image_search_url(search_url: str, query: str) -> str:
        """Build one safe https:// image-search URL (fixed search host + encoded query + tbm=isch)."""
        clean_q = "".join(" " if (ord(c) < 32 or ord(c) == 127) else c for c in (query or ""))
        clean_q = re.sub(r"\s+", " ", clean_q).strip()[:MAX_SEARCH_QUERY_CHARS]
        if not clean_q:
            raise ValueError("empty image search query")
        base = validate_https_url(search_url, "web.search_url")
        encoded = urllib.parse.quote(clean_q, safe="")
        if "?" in base:
            url = f"{base}{encoded}&tbm=isch"
        else:
            url = f"{base}?q={encoded}&tbm=isch"
        return validate_https_url(url, "image_search_url")

    def open_image_search(self, query: str, browser_pref: str | None = None) -> ActionResult:
        """Open a URJA-built https image-search URL (tbm=isch) in the allowlisted browser (shell=False, 1 arg)."""
        try:
            cfg = self._load()
        except Exception as e:
            return ActionResult(True, False, "denied", f"Allowlist error: {e}", target=query, reason=str(e))
        v = cfg["_validated"]
        if v["search_error"] is not None:
            return ActionResult(True, False, "denied", f"Web search disabled: {v['search_error']}", target=query, reason=v["search_error"])
        if v["apps_error"] is not None:
            return ActionResult(True, False, "denied", f"Browser lookup disabled: {v['apps_error']}", target=query, reason=v["apps_error"])
        try:
            url = self.build_image_search_url(v["search_url"], query)
        except ValueError as e:
            return ActionResult(True, False, "denied", str(e), target=query, reason=str(e))
        bname, exe, err = self._resolve_browser(browser_pref, cfg)
        if exe is None:
            return ActionResult(True, False, "web_search", err, target=query, reason=err)
        try:
            self._launch_app(exe, url)
        except OSError as e:
            return ActionResult(True, False, "web_search", f"Could not launch {bname}: {e}", target=query, reason=str(e))
        return ActionResult(True, True, "web_search", f"Opened image search in {bname.title()}.", target=url, reason="research image search")

    def _find_files(self, query: str, cfg: dict, parse_reason: str = "") -> ActionResult:
        if not query:
            return ActionResult(True, False, "denied", "I didn't catch which file to find.", reason="empty find-files query")
        roots_raw = cfg.get("search_roots") or []
        if not roots_raw:
            return ActionResult(True, False, "denied", "No search folders are configured in allowlist.json.", target=query, reason="no search_roots configured")

        opts = cfg.get("search_options") or {}
        max_depth = max(1, min(8, int(opts.get("max_depth", 4))))
        max_results = max(1, min(25, int(opts.get("max_results", 8))))
        max_entries = max(100, min(50000, int(opts.get("max_entries_scanned", 10000))))
        ignore_dirs = {str(d).lower() for d in (opts.get("ignore_dirs") or [])}

        q_lower = query.lower()
        is_glob = any(ch in q_lower for ch in ("*", "?"))
        tokens = [tok for tok in q_lower.split() if tok]

        matches: list[Path] = []
        scanned = 0
        searched_roots: list[str] = []
        deadline = time.monotonic() + 2.5

        for raw_root in roots_raw:
            root = _expand_path(str(raw_root))
            try:
                root_res = root.resolve(strict=True)
            except OSError:
                continue
            if not root_res.is_dir():
                continue
            searched_roots.append(root.name or str(root))

            for dirpath, dirnames, filenames in os.walk(root_res, topdown=True, followlinks=False):
                cur = Path(dirpath)
                try:
                    depth = len(cur.relative_to(root_res).parts)
                except ValueError:
                    dirnames[:] = []
                    continue

                if depth >= max_depth:
                    dirnames[:] = []
                else:
                    # Prune ignored dirs and symlinks/junctions
                    kept = []
                    is_junction = getattr(os.path, "isjunction", None)
                    for d in dirnames:
                        if d.lower() in ignore_dirs:
                            continue
                        dp = cur / d
                        if dp.is_symlink() or (is_junction and is_junction(dp)):
                            continue
                        kept.append(d)
                    dirnames[:] = kept

                for fname in filenames:
                    scanned += 1
                    low = fname.lower()
                    hit = fnmatch.fnmatch(low, q_lower) if is_glob else all(t in low for t in tokens)
                    if hit:
                        cand = (cur / fname).resolve()
                        if cand.is_relative_to(root_res):
                            matches.append(cand)
                            if len(matches) >= max_results:
                                break
                    if scanned >= max_entries or time.monotonic() > deadline:
                        break
                if len(matches) >= max_results or scanned >= max_entries or time.monotonic() > deadline:
                    break
            if len(matches) >= max_results or scanned >= max_entries or time.monotonic() > deadline:
                break

        if not searched_roots:
            return ActionResult(True, False, "find_files", "None of the allowlisted search folders exist.")
        if not matches:
            return ActionResult(
                True, True, "find_files",
                f"No files matching '{query}' in {', '.join(searched_roots)}.",
            )

        lines = ", ".join(f"{m.name} ({m.parent})" for m in matches)
        suffix = " (showing first results)" if len(matches) >= max_results else ""
        return ActionResult(
            True, True, "find_files",
            f"Found {len(matches)} file{'s' if len(matches) != 1 else ''}{suffix}: {lines}.",
        )
