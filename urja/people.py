"""Local privacy-isolated "people" memory for URJA (stored in git-ignored people.json).

PRIVACY (non-negotiable):
  * Separate from memory.json so the LLM (Ollama, Groq, Tavily) NEVER sees these facts.
  * Lives next to URJA.exe (app_dir() / "people.json", with %APPDATA%\\URJA\\people.json
    override if present), created from people.example.json / empty template if missing.
  * Deterministic whole-utterance intent matching BEFORE the LLM:
    "who is X", "who's X", "tell me about X", "what do you know about X".
  * Utterances mentioning actor, movie, film, or politician always fall through to chat.
  * Unknown names fall through to chat. Ambiguous aliases ask "Which one?".
  * NEVER log names, aliases, or answers — callers log ONLY "people-memory hit".
  * Names are kept OUT of Whisper STT hints unless PEOPLE_IN_STT_HINT=1.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .config import app_dir, user_dir

PEOPLE_TEMPLATE: dict = {
    "_comment": (
        "Local people memory for URJA (git-ignored, never sent to any LLM or cloud API). "
        "Add entries to 'people' with id, display_name, aliases, text (displayed), and spoken (for Piper)."
    ),
    "people": [],
}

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

_TRAILING_POLITE_RE = re.compile(r"(?:\s+(?:please|urja|now))+$", re.I)

# Whole-utterance deterministic query patterns (after lead-in stripping)
_PEOPLE_QUERY_RE = re.compile(
    r"^(?:who\s+is|who(?:'s|’s|s)|tell\s+me\s+about|what\s+do\s+you\s+know\s+about)\s+(.+)$",
    re.I,
)

# Public-figure context words: always defer to chat
_PUBLIC_FIGURE_RE = re.compile(
    r"\b(?:actors?|actress(?:es)?|movies?|films?|politicians?)\b",
    re.I,
)


@dataclass(frozen=True)
class PersonEntry:
    id: str
    display_name: str
    aliases: tuple[str, ...]
    text: str
    spoken: str

    def __repr__(self) -> str:
        # Never expose personal facts in repr/tracebacks
        return f"PersonEntry(id={self.id!r}, aliases={len(self.aliases)})"


@dataclass(frozen=True)
class PeopleLookup:
    kind: str                              # "hit" | "ambiguous"
    person: PersonEntry | None = None
    candidates: tuple[PersonEntry, ...] = ()


def normalize_alias(text: str) -> str:
    """Normalize a person name/alias for exact deterministic matching."""
    s = "".join(" " if (ord(c) < 32 or ord(c) == 127) else c for c in (text or ""))
    s = s.lower().strip()
    # Replace punctuation/hyphens with spaces while keeping alphanumerics
    s = re.sub(r"['’`\".,!?;:()\-_/]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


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


def people_path() -> Path:
    """Return active people.json (%APPDATA%\\URJA overrides app_dir next to URJA.exe)."""
    override = user_dir() / "people.json"
    if override.is_file():
        return override
    return app_dir() / "people.json"


def people_template_path() -> Path:
    return app_dir() / "people.example.json"


def ensure_people_file(path: Path | None = None) -> Path:
    """Ensure people.json exists at path (creating from template if missing)."""
    target = path or people_path()
    if target.is_file():
        return target
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tpl = people_template_path()
        if path is None and tpl.is_file():
            raw = tpl.read_text(encoding="utf-8")
            # Validate template JSON before copying
            json.loads(raw)
            target.write_text(raw, encoding="utf-8")
        else:
            target.write_text(json.dumps(PEOPLE_TEMPLATE, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass
    return target


def _parse_people_payload(data: object) -> tuple[PersonEntry, ...]:
    if not isinstance(data, dict):
        return ()
    raw_list = data.get("people")
    if not isinstance(raw_list, list):
        return ()
    entries: list[PersonEntry] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or "").strip()
        display = str(item.get("display_name") or "").strip()
        text = str(item.get("text") or "").strip()
        spoken = str(item.get("spoken") or "").strip() or text
        aliases_raw = item.get("aliases")
        if not (pid and display and text) or not isinstance(aliases_raw, list):
            continue
        aliases: list[str] = []
        for a in aliases_raw:
            if not isinstance(a, str):
                continue
            na = normalize_alias(a)
            if na and na not in aliases:
                aliases.append(na)
        if not aliases:
            na = normalize_alias(display)
            if na:
                aliases.append(na)
        if aliases:
            entries.append(
                PersonEntry(
                    id=pid,
                    display_name=display,
                    aliases=tuple(aliases),
                    text=text,
                    spoken=spoken,
                )
            )
    return tuple(entries)


def load_people(path: Path | None = None, *, create_if_missing: bool = True) -> tuple[PersonEntry, ...]:
    """Load people entries from JSON; create from template if missing; return () on corrupt file."""
    target = path if path is not None else people_path()
    if not target.is_file():
        if create_if_missing:
            ensure_people_file(target)
        if not target.is_file():
            return ()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return _parse_people_payload(raw)
    except Exception:
        return ()


class PeopleStore:
    """Cached, privacy-isolated local people store with deterministic query & disambiguation."""

    def __init__(self, file_path: Path | None = None, *, create_if_missing: bool = True):
        self._file = file_path
        self._create_if_missing = bool(create_if_missing)
        self._cache_key: tuple[Path, int, int] | None = None
        self._entries: tuple[PersonEntry, ...] = ()
        self._index: dict[str, tuple[PersonEntry, ...]] = {}

    def __repr__(self) -> str:
        return f"PeopleStore(entries={len(self._entries)})"

    def _reload(self) -> None:
        target = self._file if self._file is not None else people_path()
        if not target.is_file() and self._create_if_missing:
            ensure_people_file(target)
        try:
            st = target.stat()
            key = (target, int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            self._cache_key = None
            self._entries = ()
            self._index = {}
            return
        if key == self._cache_key:
            return
        entries = load_people(target, create_if_missing=False)
        idx_mut: dict[str, list[PersonEntry]] = {}
        for person in entries:
            for alias in person.aliases:
                bucket = idx_mut.setdefault(alias, [])
                if person not in bucket:
                    bucket.append(person)
        self._cache_key = key
        self._entries = entries
        self._index = {k: tuple(v) for k, v in idx_mut.items()}

    def entries(self) -> tuple[PersonEntry, ...]:
        self._reload()
        return self._entries

    def stt_hint_names(self, max_items: int = 8) -> tuple[str, ...]:
        """Optional display names for Whisper STT hint (ONLY used when PEOPLE_IN_STT_HINT=1)."""
        self._reload()
        out: list[str] = []
        for p in self._entries[: max(1, int(max_items))]:
            if p.display_name and p.display_name not in out:
                out.append(p.display_name)
        return tuple(out)

    def lookup(self, text: str) -> PeopleLookup | None:
        """Deterministically match whole-utterance people queries against exact normalized aliases."""
        raw = "".join(" " if (ord(c) < 32 or ord(c) == 127) else c for c in (text or ""))
        raw = re.sub(r"\s+", " ", raw).strip()
        if not raw:
            return None

        # Any mention of actor/movie/film/politician always goes to chat
        if _PUBLIC_FIGURE_RE.search(raw):
            return None

        low = re.sub(r"[.!?,;:]+$", "", raw.lower()).strip()
        body = _strip_lead_ins(low)
        body = re.sub(r"[.!?,;:]+$", "", body).strip()
        if not body:
            return None

        m = _PEOPLE_QUERY_RE.match(body)
        if not m:
            return None

        target_raw = _TRAILING_POLITE_RE.sub("", (m.group(1) or "").strip()).strip()
        target_norm = normalize_alias(target_raw)
        if not target_norm:
            return None

        self._reload()
        matches = self._index.get(target_norm)
        if not matches:
            return None
        if len(matches) == 1:
            return PeopleLookup(kind="hit", person=matches[0])
        return PeopleLookup(kind="ambiguous", candidates=matches)

    def resolve_disambiguation(
        self,
        text: str,
        candidates: tuple[PersonEntry, ...],
    ) -> PersonEntry | None:
        """Resolve a follow-up answer to 'Which one?' among ambiguous candidates."""
        if not candidates:
            return None
        raw = "".join(" " if (ord(c) < 32 or ord(c) == 127) else c for c in (text or ""))
        low = re.sub(r"[.!?,;:]+$", "", raw.lower()).strip()
        body = _strip_lead_ins(low)
        body = re.sub(r"^(?:i\s+)?(?:mean|meant)\s+", "", body, flags=re.I).strip()
        body = _TRAILING_POLITE_RE.sub("", body).strip()
        ans = normalize_alias(body)
        if not ans:
            return None

        # 1. Exact match on display_name, id, or unique alias
        exact: list[PersonEntry] = []
        for p in candidates:
            dn = normalize_alias(p.display_name)
            pid = normalize_alias(p.id.replace("_", " "))
            if ans == dn or ans == pid or ans in p.aliases:
                exact.append(p)
        if len(exact) == 1:
            return exact[0]

        # 2. Exact match on a distinguishing token of display_name (e.g. surname)
        token_hits: list[PersonEntry] = []
        for p in candidates:
            tokens = normalize_alias(p.display_name).split()
            if ans in tokens:
                token_hits.append(p)
        if len(token_hits) == 1:
            return token_hits[0]

        # 3. Ordinal ("first", "second", "the first one", "the second one")
        if re.match(r"^(?:the\s+)?first(?:\s+one)?$", ans) and len(candidates) >= 1:
            return candidates[0]
        if re.match(r"^(?:the\s+)?second(?:\s+one)?$", ans) and len(candidates) >= 2:
            return candidates[1]
        return None
