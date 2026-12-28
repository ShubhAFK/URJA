"""Stage 4 speech I/O: VAD mic capture, resident whisper-server STT, Piper TTS."""
from .stt import WhisperBusyError, WhisperError, WhisperServer
from .tts import PiperTTS, TTSError, play_chime
from .vad import MicError, pcm_rms_level, record_utterance
from .wake_listener import WakeService

__all__ = [
    "MicError",
    "PiperTTS",
    "TTSError",
    "WakeService",
    "WhisperBusyError",
    "WhisperError",
    "WhisperServer",
    "pcm_rms_level",
    "play_chime",
    "record_utterance",
]
