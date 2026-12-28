"""Local personal memory profile for URJA (stored locally in memory.json, git-ignored).

Allows URJA to remember creator/user details (e.g. name, date of birth, custom notes)
both for instant deterministic recall and as static context in the local system prompt.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import app_dir, user_dir


@dataclass(frozen=True)
class UserMemory:
    creator_name: str = ""
    creator_dob: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)

    def local_prompt_line(self) -> str:
        parts: list[str] = []
        if self.creator_name and self.creator_dob:
            parts.append(f"Your creator and user is {self.creator_name}, born {self.creator_dob}.")
        elif self.creator_name:
            parts.append(f"Your creator and user is {self.creator_name}.")
        elif self.creator_dob:
            parts.append(f"Your creator's date of birth is {self.creator_dob}.")
        for note in self.notes:
            n = note.strip()
            if n:
                parts.append(n if n.endswith((".", "!", "?")) else f"{n}.")
        return " ".join(parts)

    def cloud_prompt_line(self) -> str:
        # Keep personal DOB local-only; only pass creator/user name to cloud if configured.
        if self.creator_name:
            return f"Your creator and user is {self.creator_name}."
        return ""


def memory_path() -> Path:
    """Return active memory.json (%APPDATA%\\URJA\\memory.json overrides repo memory.json)."""
    override = user_dir() / "memory.json"
    if override.is_file():
        return override
    return app_dir() / "memory.json"


def load_memory(path: Path | None = None) -> UserMemory:
    """Load personal memory from JSON, returning empty UserMemory if missing/invalid."""
    p = path or memory_path()
    if not p.is_file():
        return UserMemory()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return UserMemory()
        name = str(raw.get("creator_name") or "").strip()
        dob = str(raw.get("creator_dob") or "").strip()
        notes_raw = raw.get("notes") or []
        notes: tuple[str, ...] = (
            tuple(str(x).strip() for x in notes_raw if isinstance(x, str) and x.strip())
            if isinstance(notes_raw, list)
            else ()
        )
        return UserMemory(creator_name=name, creator_dob=dob, notes=notes)
    except Exception:
        return UserMemory()
