# URJA Architecture

This document explains how URJA's runtime components, threads, audio ownership, hybrid LLM routing, security boundaries, and PyInstaller layout fit together on Windows (CPU-only, 8 GB RAM target).

## System Overview

```mermaid
flowchart TD
    Mic["Microphone (16 kHz mono, RAM only)"] --> Wake["WakeService (urja/speech/wake_listener.py)\nStage A: lwake ONNX + cosine DTW\nStage B: whisper-server confirm"]
    Hotkey["Global Hotkey Ctrl+Alt+U\n(urja/hotkey.py, Win32 ctypes)"] --> Ctrl
    Tray["System Tray (urja/tray.py)\nShow / Mute / Cancel / Autostart / Quit"] --> Ctrl
    UI["Frameless 2D Aurora HUD\n(pywebview + Canvas 2D)\nhttp://127.0.0.1:<port>"] <--> Bridge["UIBridge (urja/bridge.py)\nAsync coalescing JS queue"]
    Bridge <--> Ctrl["Controller (urja/controller.py)\nSingle-owner mic & turn orchestrator"]

    Wake -- "Confirmed wake\n(closes wake stream first)" --> Ctrl
    Ctrl --> VAD["VAD Capture (urja/speech/vad.py)\n600 ms RAM pre-roll + adaptive noise floor"]
    VAD --> STT["whisper-server.exe\n(127.0.0.1, ggml-base.en, Job Object)"]
    STT --> Router["Deterministic Pre-LLM Pipeline"]

    Router --> Power["Voice Quit & 2-Step PC Shutdown\n(urja/power.py)"]
    Router --> People["Local People Memory\n(urja/people.py -> people.json)\nNEVER sent to LLMs or logs"]
    Router --> Actions["Allowlisted Actions & World Clock\n(urja/actions.py, urja/world_clock.py)"]
    Router --> Research["Voice Research\n(urja/research.py)\nTavily links -> SSRF-safe httpx -> Groq"]
    Router --> Notes["Note / Code / Schedule Writer\n(urja/notes.py -> Documents/URJA Notes)"]
    Router --> Brain["Hybrid Brain (urja/brain/)"]

    Brain -- "Short / simple / offline" --> Ollama["Ollama (127.0.0.1:11434)\nqwen2.5:3b (on-demand load)"]
    Brain -- "Long / complex / explain" --> Cloud["OpenAI-Compatible Cloud API\n(Groq, HTTPS, 429 cooldown)"]
    Cloud -- "Timeout / 429 / error fallback" --> Ollama

    Brain --> TTS["Piper TTS (urja/speech/tts.py)\nIn-process ONNX, streamed sentence sync"]
    TTS --> Speaker["Audio Output (RAM PCM)"]
```

## Audio Ownership & Voice Turn Lifecycle

URJA enforces **strict single-owner microphone access** and **zero disk audio recording** (except intentionally recorded wake reference clips in `models/wake/ref/`):

```mermaid
sequenceDiagram
    participant W as WakeService
    participant C as Controller
    participant V as VAD + PreRoll (600 ms RAM)
    participant S as whisper-server (127.0.0.1)
    participant B as Intent / Brain
    participant P as Piper TTS

    W->>W: Stream 50 ms frames in RAM (lwake Stage A + Stage B confirm)
    W->>W: Close wake InputStream
    W->>C: on_wake()
    C->>V: Open capture InputStream BEFORE chime
    V->>V: Play chime while buffering 600 ms RAM pre-roll
    V->>S: In-memory WAV bytes (HTTP POST 127.0.0.1)
    S-->>C: Transcript text
    C->>B: Deterministic intents -> Hybrid Brain
    B-->>P: Sentence chunks (text revealed in HUD when audio starts)
    P->>P: Wake remains PAUSED & mic CLOSED while speaking
    C->>V: Follow-up window (20 s without re-saying wake phrase)
    V-->>C: Silence timeout -> hide to tray -> resume WakeService
```

### Key Capture & Performance Details
- **600 ms RAM pre-roll:** Opening the capture `InputStream` *before* playing the wake chime prevents Bluetooth HFP/A2DP switching delays (`~300–675 ms`) from clipping the first spoken word. A stream-stall watchdog prevents indefinite hangs if an audio device disconnects.
- **On-demand local LLM:** `qwen2.5:3b` (`~2 GB` RAM) stays unloaded during idle and action turns; it loads on the first local chat turn and unloads after `LOCAL_KEEP_ALIVE=5m`.
- **Adaptive UI frame rate:** The zero-WebGL Canvas 2D Aurora UI runs at `30 FPS` when idle, drops to `6 FPS` during STT/LLM/writing/shutdown states to spare CPU on 2-core machines, and pauses rendering completely (`0 FPS`) when hidden in the tray.
- **Synchronized speech + chat reveal:** `Controller` pipelines Piper synthesis and playback across two worker threads (`urja-tts-synth` / `urja-tts-play`) and fires `on_chunk_start` at playback onset so chat text appears in sync with voice output.

## Deterministic Intent Priority Order

Before any utterance ever reaches an LLM, `Controller._process_text()` checks in strict order:
1. Active PC shutdown countdown cancel (`cancel` / `stop` / `abort`)
2. Pending 2-step PC shutdown confirmation (strict next-utterance `confirm` / `yes` / `yes shut down` within `10 s`)
3. Pending ambiguous `"shutdown"` disambiguation (`PC` vs `URJA program`)
4. Pending follow-ups (`plan my day` tasks, `"Research what?"` topic, people-memory `"Which one?"` disambiguation)
5. Voice quit & PC shutdown (`urja/power.py`, including closed-set whole-utterance control aliases in `allowlist.json`)
6. Local people memory (`urja/people.py` — completely isolated from all LLMs and logs)
7. Allowlisted actions (`open_app`, `open_site`, `web_search`, `find_files`, built-in/world clock, creator profile recall, early stop phrases)
8. Voice research (`urja/research.py`)
9. Note/code/schedule writer (`urja/notes.py`)
10. Hybrid Brain (`urja/brain/`)

## Security & Privacy Boundaries

| Boundary | Enforcement |
|---|---|
| **Network exposure** | UI HTTP server (`urja/server.py`), `whisper-server.exe` (`urja/speech/stt.py`), and Ollama (`urja/brain/local.py`) bind/connect to **`127.0.0.1` only**. Cloud API URLs must use **`https://`** (validated in `urja/config.py`). |
| **Subprocess execution** | Every subprocess call uses `shell=False` and an explicit argument list. Zero arbitrary shell execution, zero delete/send actions. |
| **Allowlist + 3 argument exceptions** | Normal apps launch with zero arguments. The only three single/fixed-argument exceptions are: (1) URJA-built percent-encoded `https://` search/site/image URL passed to allowlisted Chrome/Edge; (2) verified `.txt`/code path strictly inside `Documents\URJA Notes\` passed to allowlisted `notepad.exe`; (3) fixed constant `["/s", "/t", "<10..120>"]` (no `/f`) or `["/a"]` passed to verified `C:\Windows\System32\shutdown.exe`. |
| **Research web fetcher (SSRF)** | Fetches only `https://` URLs returned by Tavily. Resolves DNS and blocks loopback, private, link-local, CGNAT, multicast, reserved, non-global, and IPv4-mapped IPv6 addresses on initial URL and **every redirect hop** (max `3` redirects). No cookies, credentials, or JS; `1.5 MB` size cap; `text/html` and `text/plain` only; stdlib `html.parser` only; `30,000`-char extraction cap. Summarizer and report writer receive **no tools** and treat page text as `<UNTRUSTED_WEB_PAGE_DATA>`. |
| **Secrets** | `.env` is git-ignored. `cloud_api_key` and `tavily_api_key` use `repr=False`, are excluded from exceptions/logs, and are never passed to the UI. |
| **Personal memory isolation** | `people.json` is git-ignored and loaded solely by `PeopleStore` in `Controller`—never injected into `Brain`, never sent to Groq/Tavily, and never written to `urja.log` (logs only `people-memory hit`). |
| **Process cleanup** | `whisper-server.exe` is attached to a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so no orphan process survives exit. Single-instance lock uses a Win32 `Local\` named mutex + show event. |

## Packaging Layout (PyInstaller `--onedir`)

`scripts/build_exe.py` builds `dist/URJA/URJA.exe` (`console=False`, custom `.ico`) via `urja.spec`:
- **Bundled inside `dist/URJA/_internal/`:** Python runtime, `urja/ui/`, `lwake/models/speech-embedding.onnx`, `piper_tts/espeak-ng-data`, WebView2/ONNX/PortAudio DLLs.
- **Kept external next to `URJA.exe`:** `.env`, `allowlist.json`, `memory.json`, `people.json`, `models/`, and `bin/whisper/` — avoiding unpacking ~200 MB into `%TEMP%` on startup and letting users edit configs directly.
