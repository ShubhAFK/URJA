"""Resilient sounddevice / PortAudio stream opening and hot-swap recovery.

Windows Bluetooth headsets (HFP mic vs A2DP headphones) and device
connect/disconnect events can invalidate PortAudio's cached device table or reject
non-native sample rates / channel counts. These helpers refresh PortAudio cleanly
and fall back to the device's native sample rate / stereo layout in RAM.
"""
from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

_REINIT_LOCK = threading.Lock()


def reinit_portaudio(sd: Any) -> bool:
    """Refresh PortAudio's device list after an audio device error or Bluetooth switch."""
    term = getattr(sd, "_terminate", None)
    init = getattr(sd, "_initialize", None)
    if not (callable(term) and callable(init)):
        return False
    with _REINIT_LOCK:
        try:
            term()
            init()
            return True
        except Exception:
            return False


def default_device_name(sd: Any, kind: str) -> str:
    """Best-effort name of the active default input/output device."""
    try:
        info = sd.query_devices(kind=kind)
        if isinstance(info, dict) and info.get("name"):
            return str(info["name"])
    except Exception:
        pass
    return "default"


def adapt_pcm16(samples: np.ndarray, src_sr: int, dst_sr: int, dst_channels: int) -> np.ndarray:
    """Resample/upmix mono int16 PCM in RAM to match the output stream format."""
    arr = np.asarray(samples, dtype=np.int16).reshape(-1)
    if arr.size == 0:
        return np.zeros((0, dst_channels), dtype=np.int16)
    if dst_sr > 0 and src_sr > 0 and dst_sr != src_sr:
        out_len = max(1, int(round(arr.size * dst_sr / src_sr)))
        idx = np.linspace(0.0, float(arr.size - 1), out_len)
        resampled = np.interp(idx, np.arange(arr.size, dtype=np.float64), arr.astype(np.float64))
        arr = np.clip(np.round(resampled), -32768, 32767).astype(np.int16)
    if dst_channels <= 1:
        return arr.reshape(-1, 1)
    return np.repeat(arr[:, None], dst_channels, axis=1)


def open_output_stream_resilient(
    sd: Any,
    samplerate: int,
    channels: int = 1,
    dtype: str = "int16",
    retry_delay_s: float = 0.25,
) -> tuple[Any, int, int]:
    """Open an OutputStream, retrying with PortAudio refresh and native device format if needed."""
    last_exc: Exception | None = None
    # Attempt 1: direct requested format
    try:
        st = sd.OutputStream(samplerate=samplerate, channels=channels, dtype=dtype)
        st.start()
        return st, int(samplerate), int(channels)
    except Exception as exc:
        last_exc = exc

    # Attempt 2: brief settle + PortAudio device refresh (handles Bluetooth HFP->A2DP & hot-swap)
    if retry_delay_s > 0:
        time.sleep(retry_delay_s)
    reinit_portaudio(sd)
    try:
        st = sd.OutputStream(samplerate=samplerate, channels=channels, dtype=dtype)
        st.start()
        return st, int(samplerate), int(channels)
    except Exception as exc:
        last_exc = exc

    # Attempt 3: open at default output device's native sample rate and channel count (e.g. 48kHz stereo)
    try:
        info = sd.query_devices(kind="output")
        native_sr = int(round(float(info.get("default_samplerate") or 44100)))
        native_ch = max(1, min(2, int(info.get("max_output_channels") or 2)))
        if (native_sr, native_ch) != (int(samplerate), int(channels)):
            st = sd.OutputStream(samplerate=native_sr, channels=native_ch, dtype=dtype)
            st.start()
            return st, native_sr, native_ch
    except Exception as exc:
        last_exc = exc

    assert last_exc is not None
    raise last_exc


def open_input_stream_resilient(
    sd: Any,
    *,
    samplerate: int = 16000,
    channels: int = 1,
    dtype: str = "float32",
    blocksize: int = 800,
    callback=None,
    retry_delay_s: float = 0.25,
) -> Any:
    """Open an InputStream, refreshing PortAudio once on device error."""
    kwargs: dict[str, Any] = {
        "samplerate": samplerate,
        "channels": channels,
        "dtype": dtype,
        "blocksize": blocksize,
    }
    if callback is not None:
        kwargs["callback"] = callback
    try:
        return sd.InputStream(**kwargs)
    except Exception:
        if retry_delay_s > 0:
            time.sleep(retry_delay_s)
        reinit_portaudio(sd)
        return sd.InputStream(**kwargs)
