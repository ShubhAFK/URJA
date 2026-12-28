# URJA

**URJA** is a lightweight, privacy-first, Jarvis-style voice and desktop assistant built in Python for **Windows (CPU-only, 8 GB RAM, Intel UHD)**. It runs silently in the Windows system tray, listens continuously in RAM for its wake phrase (`"Hey Urja"`), responds via a hybrid **local Ollama + cloud OpenAI-compatible** brain, speaks replies with in-process **Piper neural TTS**, and executes strict **allowlist-only** desktop, writing, research, and system actions.

---

## Features

- **Always-On Two-Stage Wake Word (`lwake` + Whisper confirm):** Continuously listens in RAM using a pure-NumPy `speech-embedding.onnx` + cosine DTW detector (Stage A) verified by the shared local `whisper-server.exe` (Stage B), with strict high-confidence bypass, timeout fallback, and zero external accounts.
- **Low-Latency Voice Pipeline with 600 ms RAM Pre-Roll:** Adaptive energy VAD with a 600 ms in-memory pre-roll ring buffer (eliminating post-chime and Bluetooth clipping), 20 s hands-free follow-up window without repeating the wake phrase, global `Ctrl+Alt+U` hotkey, and push-to-talk (`Space` / `MIC`).
- **Hybrid Local + Cloud Brain:** Routes quick/simple prompts locally to **Ollama (`qwen2.5:3b`)** (loaded on demand and unloaded after idle timeout) and complex/long/explanatory questions to an **OpenAI-compatible cloud API** (e.g. Groq), with automatic fallback to local on any timeout, error, or HTTP `429`.
- **Synchronized Voice Output & Futuristic 2D Aurora HUD:** Frameless dark `pywebview` window with a lightweight pure-Canvas 2D neon aurora core (zero WebGL overhead, state-adaptive `30 → 6 → 0 FPS` throttling). Piper TTS streams sentence-by-sentence in sync with chat transcript reveal while pausing wake listening to prevent self-triggering.
- **Allowlisted Desktop & Web Actions:** Deterministic pre-LLM commands to open allowlisted apps (`Notepad`, `Calculator`, `Chrome`, `Edge`, `Explorer`), open allowlisted HTTPS sites (`YouTube`, `Gmail`, `GitHub`), run web searches in allowlisted Chrome/Edge, search local files in allowlisted roots, and answer local + world time/date queries via stdlib `zoneinfo`.
- **Voice-to-Notepad Writer:** Generate schedules, letters, notes, and small code snippets by voice (`"write a C program..."`, `"make a schedule for tomorrow..."`, `"plan my day"`), saved exclusively inside `Documents\URJA Notes\` with safe extension enforcement and opened in allowlisted Notepad.
- **Voice Research Pipeline:** Given `"research on <topic>"`, generates search queries via Groq, fetches candidate HTTPS links via Tavily (links only), retrieves & parses pages locally with strict SSRF protection + stdlib `html.parser`, summarizes pages with tool-less prompt-injection-hardened prompts, writes a plain-text cited report (`.txt`) in Notepad, and opens Chrome image search (`tbm=isch`).
- **Privacy-Isolated Local Memory:**
  - `memory.json` — Optional local creator/user profile for deterministic recall (`"who made you?"`, `"what is my date of birth?"`).
  - `people.json` — Strictly local contact/friend memory (`"who is <name>?"`, `"tell me about <name>"`) that is **never** passed to Ollama, Groq, Tavily, or log files.
- **Voice Quit & Safe Two-Step PC Shutdown:** Instant deterministic voice quit (`"quit program"`, `"exit urja"`) and safe two-step PC shutdown (`"shut down the PC"` → 10 s strict spoken `"confirm"` → 30 s cancellable countdown via voice `"cancel"`/`"stop"`, `Esc`, or tray **Cancel shutdown**).
- **Resident Windows App & Packaging:** System tray icon indicating live/active/muted/off mic state, hard mic mute (closes mic stream immediately), hide-to-tray on close/idle, single-instance Win32 mutex, opt-in Windows autostart (off by default), rotating file logs (`%APPDATA%\URJA\logs\urja.log`), and reproducible PyInstaller `--onedir` `.exe` build.

---

## Architecture

```mermaid
flowchart LR
    Mic["Mic (16 kHz RAM)"] --> Wake["Two-Stage Wake\n(lwake + Whisper)"]
    Hotkey["Ctrl+Alt+U / Tray"] --> Ctrl
    Wake --> Ctrl["Controller\n(Single Mic Owner)"]
    Ctrl --> VAD["600 ms Pre-Roll VAD"]
    VAD --> STT["whisper-server.exe\n(127.0.0.1, base.en)"]
    STT --> Det["Deterministic Intents\nQuit/Shutdown · People · Actions\nClock · Research · Notes"]
    Det -- "Chat" --> Brain["Hybrid Brain\nLocal Ollama / Cloud Groq"]
    Det -- "Direct Reply / Job" --> TTS["Piper Neural TTS\n(In-Process ONNX)"]
    Brain --> TTS
    Ctrl <--> UI["Frameless 2D Aurora HUD\n(pywebview, 127.0.0.1)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full threading, mic-ownership, security boundary, and packaging breakdown.

---

## Local vs. Cloud Brain

| Aspect | Local Brain (`Ollama`) | Cloud Brain (`Groq` / OpenAI-compatible) |
|---|---|---|
| **Default model** | `qwen2.5:3b` on `http://127.0.0.1:11434` | Configured via `OMNIROUTE_MODEL` (e.g. `openai/gpt-oss-20b`) |
| **When used** | Greetings, short prompts (`< 18` words), `/local`, offline mode, or any cloud error/timeout/`429` fallback | Long prompts (`>= 18` words), complex/coding/reasoning prompts, `"how/why/what is"` questions, `/cloud`, Note Writer (unless `"privately"`/`"offline"`), and Voice Research (required) |
| **Data sent** | Stays 100% on `127.0.0.1` | Transcribed text only (never audio, never `people.json`) |
| **Memory footprint** | Loaded on demand (~2 GB RAM), unloads after `LOCAL_KEEP_ALIVE=5m` | Zero local model RAM |
| **Free-tier quota impact** | Unlimited (local CPU) | On Groq free tier (`openai/gpt-oss-20b`: **100 RPD**, **8,000 TPM**, **200,000 TPD**), one 6-page Voice Research job uses ~8 requests / ~20–23k tokens (~10–12 jobs/day max). Calls are paced (`14 s` default), honor `Retry-After`, and reduce pages on `429`. |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Language & Runtime** | Python 3.12 (Windows, CPU-only) |
| **Desktop Window & UI** | `pywebview` (Edge WebView2), pure HTML/CSS/Canvas 2D (`urja/ui/`), `127.0.0.1` stdlib HTTP server |
| **Speech-to-Text** | Resident `whisper.cpp` (`whisper-server.exe`, `ggml-base.en.bin`) on `127.0.0.1` |
| **Text-to-Speech** | `piper-tts` (`en_US-lessac-medium.onnx`) via `onnxruntime` CPU provider |
| **Wake Word** | Pure-NumPy `speech-embedding.onnx` (`local-wake`) + cosine DTW + Whisper confirmation |
| **Audio I/O** | `sounddevice` (PortAudio) + `numpy` (all live audio in RAM only) |
| **LLMs & Web Research** | `httpx` (Ollama loopback, OpenAI-compatible SSE, Tavily REST, SSRF-checked stdlib `html.parser`) |
| **Windows Integration** | `pystray`, `Pillow`, Win32 `ctypes` (`RegisterHotKey`, Job Objects, named Mutex, `SHGetKnownFolderPath`, `winreg`) |
| **Packaging & Testing** | PyInstaller (`--onedir`, `console=False`), Python stdlib `unittest` (153 tests) |

---

## Setup on Windows

### 1. Prerequisites
- **Windows 10 / 11 (64-bit)** with **Python 3.12** and **Microsoft Edge WebView2 Runtime** (pre-installed on Windows 11).
- **[Ollama](https://ollama.com/)** installed locally with `qwen2.5:3b`:
  ```powershell
  ollama pull qwen2.5:3b
  ```

### 2. Clone & Install Dependencies
```powershell
git clone https://github.com/ShubhAFK/URJA.git
cd URJA
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt --no-deps local-wake==0.1.2
```
*(Or install standard packages first, then `local-wake` with `--no-deps` so heavy libraries like PyTorch/librosa are skipped:)*
```powershell
.\.venv\Scripts\python -m pip install pywebview httpx python-dotenv numpy sounddevice onnxruntime piper-tts pystray pillow six
.\.venv\Scripts\python -m pip install --no-deps local-wake==0.1.2
```

### 3. External Binaries & Models (Not Committed to Git)
Place the following files in the git-ignored `bin/` and `models/` directories:
- **Whisper:** Prebuilt Windows `whisper-server.exe` + `whisper`/`ggml` DLLs in `bin/whisper/Release/`, and `ggml-base.en.bin` in `models/whisper/ggml-base.en.bin`.
- **Piper Voice:** `en_US-lessac-medium.onnx` and `en_US-lessac-medium.onnx.json` in `models/piper/`.

### 4. Configure `.env`, Allowlist & Local Memory
```powershell
copy .env.example .env
copy memory.example.json memory.json
copy people.example.json people.json
```
- Edit `.env` to add your optional cloud LLM settings (`OMNIROUTE_BASE_URL`, `OMNIROUTE_API_KEY`, `OMNIROUTE_MODEL`) and `TAVILY_API_KEY` (required only for Voice Research).
- Review `allowlist.json` to customize allowed apps, HTTPS sites, local search folders, and closed-set command aliases.
- Optionally fill in `memory.json` and `people.json` (both are git-ignored).

### 5. Record Wake Reference Clips (5 Clips of `"Hey Urja"`)
```powershell
.\.venv\Scripts\python -m urja.wake_record --count 5 --duration 2.5
```
Clips are saved locally to git-ignored `models/wake/ref/`.

---

## Usage

```powershell
# Launch URJA (window + system tray)
.\.venv\Scripts\python -m urja

# Launch hidden in the system tray with no console window
.\.venv\Scripts\pythonw -m urja --tray

# Autostart management (disabled by default; never enabled automatically)
.\.venv\Scripts\python -m urja --autostart-status
.\.venv\Scripts\python -m urja --enable-autostart
.\.venv\Scripts\python -m urja --disable-autostart

# Terminal chat & speech benchmarks
.\.venv\Scripts\python -m urja.chat_cli "what time is it in Tokyo"
.\.venv\Scripts\python -m urja.speech_cli --bench

# Run the full unit test suite (153 mocked tests)
.\.venv\Scripts\python -m unittest discover -s tests -v

# Package standalone dist\URJA\URJA.exe (requires PyInstaller in .venv)
.\.venv\Scripts\python scripts\build_exe.py
```

### Keyboard & Tray Controls
- **`Ctrl+Alt+U`** (global): Wake & start listening from any app, even when hidden in the tray.
- **`Space`** (when chat box isn't focused): Push-to-talk.
- **`/` or `Enter`**: Focus text chat box (`/local ...` or `/cloud ...` to force route).
- **`Esc`**: Cancel active note writing, voice research, or PC shutdown countdown.
- **Preview keys:** `1` idle · `2` listening · `3` thinking · `4` speaking · `5` action · `6`/`O` offline · `L` LOCAL/CLOUD · `T` demo transcript · `H` help.
- **System tray menu:** Show/Hide URJA, Mute mic (hard stop), Cancel writing, Cancel shutdown, Open log folder, Start with Windows, Quit.

### Example Voice Commands

| Category | Example Spoken Phrases |
|---|---|
| **Wake & Follow-Up** | `"Hey Urja"` → speak command → follow up within 20 s without repeating wake phrase → `"stop"` / `"that's all"` |
| **Apps & Sites** | `"open notepad"`, `"launch calculator"`, `"open youtube on edge"`, `"open github"` |
| **Web & File Search** | `"search for python asyncio"`, `"google solid state batteries on chrome"`, `"find files resume"` |
| **Time & World Clock** | `"what time is it"`, `"what's today's date"`, `"what time is it in New York"` |
| **Write to Notepad** | `"write a C program for adding two numbers"`, `"make a schedule for tomorrow: gym at 6, classes 9 to 3"`, `"plan my day"`, `"write a leave application privately"` |
| **Voice Research** | `"research on how solid state batteries work"`, `"find out about sodium ion batteries"`, `"research"` *(asks `"Research what?"`)* |
| **Local People Memory** | `"who is <alias>"`, `"tell me about <alias>"`, `"what do you know about <alias>"` |
| **System Control** | `"quit program"`, `"exit urja"`, `"shut down the PC"` *(asks for `"confirm"` within 10 s, then 30 s cancellable countdown)*, `"cancel"` |

---

## Screenshots

| Idle Aurora Core HUD | Listening / Speaking Transcript |
| :---: | :---: |
| <img width="709" height="452" alt="1797925921375_image" src="https://github.com/user-attachments/assets/3fc2314c-3600-40b6-8842-b3094594244b" /> | <img width="709" height="452" alt="1797925935799_image" src="https://github.com/user-attachments/assets/92f1b71e-f108-46a6-a95a-db3412796c23" /> |

| Research / Writing Progress | Windows System Tray |
| :---: | :---: |
| <img width="709" height="452" alt="1797925935799_image" src="https://github.com/user-attachments/assets/92f1b71e-f108-46a6-a95a-db3412796c23" /> | <img width="174" height="183" alt="1797925896860_image" src="https://github.com/user-attachments/assets/f52c9f67-7c08-4368-97d3-72a15260ba7d" /> |
---

## Security & Privacy

- **Loopback only:** Local UI server, `whisper-server.exe`, and Ollama bind/connect strictly to `127.0.0.1`. Cloud endpoints enforce `https://`.
- **Audio privacy:** Live mic audio stays in RAM only and is never written to disk or sent over the network. The sole on-disk audio files are your intentionally recorded wake reference clips in git-ignored `models/wake/ref/`.
- **Strict allowlist (`shell=False`):** No arbitrary shell, no delete, no send. Three explicit, validated argument exceptions exist: (1) URJA-built percent-encoded `https://` search/site/image URL to allowlisted Chrome/Edge, (2) verified file path inside `Documents\URJA Notes\` to allowlisted `notepad.exe`, and (3) fixed constant `["/s", "/t", "<10..120>"]` (no `/f`) or `["/a"]` to `C:\Windows\System32\shutdown.exe`.
- **Web research SSRF & prompt-injection defense:** Fetches only Tavily-returned `https://` URLs, blocks private/loopback/link-local/non-global IPs across up to 3 redirects, enforces `1.5 MB` and `text/html|text/plain` caps, parses with stdlib `html.parser`, and runs tool-less LLM calls over untrusted-data delimiters. Search queries go to Tavily and fetched page text goes to Groq; logs never record topics, page content, or keys.
- **Isolated local memory:** `memory.json` and `people.json` are git-ignored and untracked. `people.json` is never read by any LLM or logged beyond `people-memory hit` (`PEOPLE_IN_STT_HINT=0` by default).
- **Third-party notices:** Pure-NumPy wake matcher reimplements `local-wake` (MIT License) using its bundled `speech-embedding.onnx` model.

---

## Roadmap

- [ ] Dedicated Bluetooth HFP/A2DP audio profile manager for smoother headset handoff across wake, capture, and Piper playback
- [ ] Optional GUI settings panel for editing `allowlist.json`, `people.json`, and `.env` without a text editor
- [ ] Local timers, alarms, and desktop notification reminders
- [ ] Modular skill/plugin loader for user-defined allowlisted local actions
- [ ] Cross-platform exploration (Linux/macOS tray, hotkey, and packaging adapters)

---

## License

MIT License — see [LICENSE](LICENSE).
