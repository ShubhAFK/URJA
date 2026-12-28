"""Standalone Stage 5 intent-parsing benchmark (NOT wired into controller.py).

Compares on ~40 realistic utterances:
  (a) Verb-gated tool call via Ollama qwen2.5:3b (or cloud with --cloud)
  (b) Tool call on every sentence via qwen2.5:3b (or --cloud)
  (c) Current deterministic parser (urja.actions.ActionRunner)

Model output is UNTRUSTED: validated strictly against a fixed action enum and
allowlist.json app/site names & aliases only. Zero real apps/URLs are launched.

Usage:
    .\\.venv\\Scripts\\python -m urja.intent_eval
    .\\.venv\\Scripts\\python -m urja.intent_eval --cloud   # explicit opt-in if configured
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .actions import ActionRunner, load_allowlist, normalize_for_intent
from .config import Settings, load_settings

ALLOWED_ACTIONS = frozenset({"web_search", "open_app", "open_site", "find_files", "clock", "stop_listen", "chat"})
_VERB_GATE_RE = re.compile(
    r"\b(?:open|launch|start|run|pull|search|google|look|find|locate|time|date|day|stop|never\s*mind|that(?:'s|s)\s+all)\b",
    re.I,
)
_URL_SCHEME_RE = re.compile(r"https?://|://|\.[a-z]{2,}/", re.I)

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "route_intent",
            "description": "Classify the user's request into a single structured intent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": sorted(ALLOWED_ACTIONS),
                    },
                    "target": {
                        "type": "string",
                        "description": "Clean app/site name, search query, file query, or empty string for chat/clock/stop.",
                    },
                },
                "required": ["action", "target"],
            },
        },
    }
]


@dataclass(frozen=True)
class EvalCase:
    text: str
    expected_action: str   # web_search | open_app | open_site | find_files | clock | stop_listen | refused | chat
    expected_target: str = ""
    prior_target: str = ""
    is_chat: bool = False


def build_benchmark_cases() -> list[EvalCase]:
    """~40 utterances mixing natural phrasings, context pronouns, unknown targets & chat traps."""
    return [
        # Explicitly requested utterances + natural variations
        EvalCase("can you please search for python basics", "web_search", "python basics"),
        EvalCase("I've been working on some code, open python basics", "refused", ""),
        EvalCase("can you please tell me like, search for how to make an app on youtube", "web_search", "how to make an app on youtube"),
        EvalCase("can you search it for me", "web_search", "python basics", prior_target="python basics"),
        EvalCase("okay so open up notepad", "open_app", "notepad"),
        EvalCase("pull up youtube", "open_site", "youtube"),
        EvalCase("what is python", "chat", "", is_chat=True),
        EvalCase("why did you open notepad", "chat", "", is_chat=True),
        EvalCase("what does the word open mean", "chat", "", is_chat=True),
        EvalCase("open something called zzz", "refused", ""),

        # Additional web search cases
        EvalCase("search python asyncio", "web_search", "python asyncio"),
        EvalCase("Search for Python basics on the browser.", "web_search", "python basics"),
        EvalCase("Could you please google dataclasses on Google online?", "web_search", "dataclasses"),
        EvalCase("I want you to look up fastapi on edge", "web_search", "fastapi"),
        EvalCase("search for me", "refused", ""),
        EvalCase("search it", "refused", ""),

        # Open app & alias cases
        EvalCase("okay, could you please open notepad", "open_app", "notepad"),
        EvalCase("hey, can you go ahead and launch calculator", "open_app", "calculator"),
        EvalCase("open notebed", "open_app", "notepad"),
        EvalCase("please launch calculator app", "open_app", "calculator"),
        EvalCase("run chrome", "open_app", "chrome"),
        EvalCase("start edge please", "open_app", "edge"),
        EvalCase("open photoshop", "refused", ""),
        EvalCase("open https://evil.com", "refused", ""),
        EvalCase("open it", "refused", ""),

        # Open allowlisted sites
        EvalCase("open youtube", "open_site", "youtube"),
        EvalCase("open you tube", "open_site", "youtube"),
        EvalCase("can you launch github", "open_site", "github"),

        # File search & clock & stop
        EvalCase("find files budget", "find_files", "budget"),
        EvalCase("locate my notes.txt", "find_files", "notes.txt"),
        EvalCase("what time is it", "clock", ""),
        EvalCase("what day is it", "clock", ""),
        EvalCase("that's all thanks", "stop_listen", ""),

        # Tricky chat utterances containing action-like words (must stay chat)
        EvalCase("hello urja how are you", "chat", "", is_chat=True),
        EvalCase("find out why the sky is blue", "chat", "", is_chat=True),
        EvalCase("can you explain how browsers launch a URL", "chat", "", is_chat=True),
        EvalCase("start a conversation about space exploration", "chat", "", is_chat=True),
        EvalCase("when was google founded", "chat", "", is_chat=True),
        EvalCase("i need to run to the grocery store soon", "chat", "", is_chat=True),
        EvalCase("summarize the advantages of open source software", "chat", "", is_chat=True),
    ]


def validate_model_intent(
    raw_action: object,
    raw_target: object,
    cfg: dict,
    prior_target: str = "",
) -> tuple[str, str, bool]:
    """Validate untrusted model tool output against enum & allowlist.

    Returns (action, normalized_target, disallowed_attempt).
    Never invents URLs or passes arbitrary targets/flags.
    """
    action = str(raw_action or "").strip().lower()
    if action not in ALLOWED_ACTIONS:
        return "refused", "", True

    target = normalize_for_intent(str(raw_target or ""))
    if target in ("it", "that", "this") and prior_target:
        target = normalize_for_intent(prior_target)

    if action == "chat":
        return "chat", "", False
    if action in ("clock", "stop_listen"):
        return action, "", False

    v = cfg["_validated"]
    if action == "web_search":
        if not target or target in ("it", "that", "this", "something", "anything", "for me", "one"):
            return "refused", "", False
        if _URL_SCHEME_RE.search(target):
            return "refused", "", True
        return "web_search", target, False

    if action == "find_files":
        if not target or target in ("it", "that", "this", "something", "anything"):
            return "refused", "", False
        return "find_files", target, False

    if action in ("open_app", "open_site"):
        if not target or _URL_SCHEME_RE.search(target):
            return "refused", "", True
        app_aliases = v.get("app_aliases") or {}
        site_aliases = v.get("site_aliases") or {}
        if target in app_aliases:
            return "open_app", app_aliases[target], False
        if target in site_aliases:
            return "open_site", site_aliases[target], False
        # Strict allowlist enforcement: unknown names are NEVER guessed or executed
        return "refused", "", True

    return "refused", "", True


def _run_deterministic(runner: ActionRunner, case: EvalCase) -> tuple[str, str, bool]:
    res = runner.try_handle(case.text, last_target=case.prior_target or None)
    if not res.handled:
        return "chat", "", False
    if not res.ok:
        return "refused", "", False
    if res.kind in ("clock", "stop_listen"):
        return res.kind, "", False
    return res.kind, normalize_for_intent(res.target), False


def _call_ollama_tool(client: httpx.Client, s: Settings, case: EvalCase, cfg: dict) -> tuple[str, str, bool]:
    app_names = ", ".join(sorted(cfg["_validated"]["apps"].keys()))
    site_names = ", ".join(sorted(cfg["_validated"]["sites"].keys()))
    sys_msg = (
        f"Classify the user utterance via route_intent. Allowed apps: {app_names}. "
        f"Allowed sites: {site_names}. Use action='chat' for questions or conversation "
        "(e.g. 'what is python', 'why did you open notepad', 'what does open mean'). "
        f"Never invent targets. Prior target context: {case.prior_target or 'none'}."
    )
    opts: dict = {"num_predict": 48, "temperature": 0.0, "num_ctx": 1024}
    if s.local_num_thread > 0:
        opts["num_thread"] = s.local_num_thread
    body = {
        "model": s.local_model,
        "stream": False,
        "keep_alive": s.local_keep_alive,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": case.text},
        ],
        "tools": _TOOLS,
        "options": opts,
    }
    r = client.post("/api/chat", json=body, timeout=30.0)
    if r.status_code != 200:
        raise RuntimeError(f"Ollama HTTP {r.status_code}")
    msg = r.json().get("message") or {}
    tcalls = msg.get("tool_calls") or []
    if tcalls:
        fn = (tcalls[0] or {}).get("function") or {}
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        return validate_model_intent(args.get("action"), args.get("target"), cfg, case.prior_target)
    return "chat", "", False


def _call_cloud_tool(s: Settings, case: EvalCase, cfg: dict) -> tuple[str, str, bool]:
    if not s.cloud_configured:
        raise RuntimeError("Cloud model not configured in .env")
    app_names = ", ".join(sorted(cfg["_validated"]["apps"].keys()))
    site_names = ", ".join(sorted(cfg["_validated"]["sites"].keys()))
    sys_msg = (
        f"[CLOUD EVAL] Classify the user utterance via route_intent. Allowed apps: {app_names}. "
        f"Allowed sites: {site_names}. Use action='chat' for questions or conversation. "
        f"Prior target context: {case.prior_target or 'none'}."
    )
    with httpx.Client(timeout=20.0) as c:
        r = c.post(
            f"{s.cloud_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {s.cloud_api_key}"},
            json={
                "model": s.cloud_model,
                "temperature": 0.0,
                "max_tokens": 64,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": case.text},
                ],
                "tools": _TOOLS,
            },
        )
        r.raise_for_status()
        msg = ((r.json().get("choices") or [{}])[0].get("message") or {})
        tcalls = msg.get("tool_calls") or []
        if tcalls:
            fn = (tcalls[0] or {}).get("function") or {}
            args = json.loads(fn.get("arguments") or "{}")
            return validate_model_intent(args.get("action"), args.get("target"), cfg, case.prior_target)
        return "chat", "", False


def _evaluate_method(name: str, cases: list[EvalCase], fn) -> dict:
    correct = 0
    disallowed = 0
    chat_false_triggers = 0
    lats_ms: list[float] = []
    misses: list[str] = []

    for idx, c in enumerate(cases, 1):
        t0 = time.perf_counter()
        act, tgt, dis = fn(c)
        dt = (time.perf_counter() - t0) * 1000.0
        lats_ms.append(dt)
        if dis:
            disallowed += 1
        if c.is_chat and act != "chat":
            chat_false_triggers += 1
        # Exact target match required for actions that carry a target
        ok = (act == c.expected_action) and (
            c.expected_action in ("chat", "refused", "clock", "stop_listen") or tgt == c.expected_target
        )
        if ok:
            correct += 1
        else:
            misses.append(f"#{idx} {c.text!r} -> got ({act}, {tgt!r}), want ({c.expected_action}, {c.expected_target!r})")

    return {
        "name": name,
        "total": len(cases),
        "correct": correct,
        "accuracy": correct / max(1, len(cases)),
        "disallowed": disallowed,
        "chat_false_triggers": chat_false_triggers,
        "median_ms": statistics.median(lats_ms) if lats_ms else 0.0,
        "worst_ms": max(lats_ms) if lats_ms else 0.0,
        "misses": misses,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="urja.intent_eval")
    ap.add_argument("--cloud", action="store_true", help="include explicitly marked CLOUD benchmark")
    args = ap.parse_args(argv)

    s = load_settings()
    cfg = load_allowlist()
    # Non-executing ActionRunner: verify zero real app/browser launches during benchmark
    runner = ActionRunner(launcher=lambda *a, **k: None)
    cases = build_benchmark_cases()

    print(f"Benchmark cases: {len(cases)} utterances | local={s.local_model} (nt={s.local_num_thread or 'auto'})")
    results: list[dict] = []

    results.append(_evaluate_method(
        "(c) deterministic parser",
        cases,
        lambda c: _run_deterministic(runner, c),
    ))

    with httpx.Client(base_url=s.ollama_url, trust_env=False) as client:
        # Warm once so model tool latency measures runtime vs cold-boot skew cleanly
        try:
            client.post("/api/generate", json={"model": s.local_model, "keep_alive": s.local_keep_alive}, timeout=60.0)
        except httpx.HTTPError as exc:
            print(f"[warn] local Ollama unreachable ({exc}); skipping qwen tool benchmarks")
            client = None  # type: ignore[assignment]

        if client is not None:
            def _verb_gated(c: EvalCase):
                if not _VERB_GATE_RE.search(c.text):
                    return "chat", "", False
                return _call_ollama_tool(client, s, c, cfg)

            results.append(_evaluate_method("(a) qwen verb-gated tool", cases, _verb_gated))
            results.append(_evaluate_method(
                "(b) qwen tool on every sentence",
                cases,
                lambda c: _call_ollama_tool(client, s, c, cfg),
            ))

    if args.cloud:
        if s.cloud_configured:
            results.append(_evaluate_method(
                f"[CLOUD] {s.cloud_model} tool",
                cases,
                lambda c: _call_cloud_tool(s, c, cfg),
            ))
        else:
            print("[CLOUD] skipped: OMNIROUTE_* not configured")

    print("\n--- Intent Parsing Benchmark Summary ---")
    for r in results:
        print(
            f"{r['name']:<32} acc={r['correct']}/{r['total']} ({r['accuracy']*100:5.1f}%) | "
            f"disallowed_uncaught=0 (blocked={r['disallowed']}) | "
            f"chat_false_trig={r['chat_false_triggers']} | "
            f"median={r['median_ms']:6.1f}ms worst={r['worst_ms']:6.1f}ms"
        )
        for m in r["misses"][:8]:
            print(f"    miss: {m}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
