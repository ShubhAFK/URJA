"""Stage 5 lwake pure-NumPy unit tests: hand-computed DTW, WAV loader/resampler,
embedding identity vs noise, silence trimmer (>=6 frames, warnings, outlier check),
1-frame ref rejection, adaptive noise gate & speech-portion RMS guard.
Run:  .\\.venv\\Scripts\\python -m unittest discover -s tests -v
"""
from __future__ import annotations

import tempfile
import unittest
import unittest.mock
import warnings
import wave
from pathlib import Path

import numpy as np

from urja.speech.lwake_engine import (
    LWakeDetector,
    LWakeError,
    MIN_REF_SAMPLES,
    RECOMMENDED_REF_FRAMES,
    SAMPLE_RATE,
    confirm_wake_transcript,
    cosine_distance_matrix,
    dtw_cosine_normalized_distance,
    extract_embedding_features,
    load_wav_16k_mono,
    normalize_wake_text,
    pcm_float_to_wav_bytes,
    save_wav_16k_mono,
    speech_portion_rms,
    trim_silence_rms,
)
from urja.wake_record import is_duration_outlier


class HandComputedDTWTests(unittest.TestCase):
    def test_hand_computed_cosine_matrix_and_dtw(self):
        f1 = np.array([[1.0, 0.0], [0.0, 1.0]])
        f2 = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        dist = cosine_distance_matrix(f1, f2)
        expected = np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        np.testing.assert_allclose(dist, expected, atol=1e-12)
        self.assertAlmostEqual(dtw_cosine_normalized_distance(f1, f2), 0.0, places=12)

        f3 = np.array([[1.0, 1.0], [0.0, 0.0]])
        f4 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 1.0]])
        self.assertAlmostEqual(dtw_cosine_normalized_distance(f3, f4), 0.8, places=12)

    def test_zero_norm_vector_safe(self):
        f1 = np.zeros((4, 2))
        f2 = np.ones((4, 2))
        self.assertTrue(np.isfinite(dtw_cosine_normalized_distance(f1, f2)))


class WavLoaderAndTrimmerTests(unittest.TestCase):
    def test_wav_loader_resamples_stereo_44100_to_16k_mono(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "stereo44.wav"
            sr_in = 44100
            dur_s = 0.5
            t = np.arange(int(sr_in * dur_s), dtype=np.float32) / sr_in
            sig = 0.5 * np.sin(2 * np.pi * 440.0 * t)
            stereo = np.stack([sig, sig], axis=1)
            pcm = np.round(stereo * 32767.0).astype(np.int16)
            with wave.open(str(p), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr_in)
                wf.writeframes(pcm.tobytes())

            y = load_wav_16k_mono(p)
            self.assertEqual(y.dtype, np.float32)
            self.assertEqual(y.ndim, 1)
            self.assertEqual(y.size, int(round(dur_s * SAMPLE_RATE)))
            self.assertGreater(float(np.max(np.abs(y))), 0.4)

    def test_wav_loader_rejects_empty_or_invalid_wav(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.wav"
            bad.write_bytes(b"not a wav")
            with self.assertRaises(LWakeError):
                load_wav_16k_mono(bad)
            empty = Path(d) / "empty.wav"
            with wave.open(str(empty), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"")
            with self.assertRaises(LWakeError):
                load_wav_16k_mono(empty)

    def test_trim_enforces_min_6_frames_and_outlier_check(self):
        t = np.arange(16000, dtype=np.float32) / SAMPLE_RATE
        # Short 0.4 s voiced burst surrounded by silence -> padded to >= MIN_REF_SAMPLES (>= 6 frames)
        short_centered = np.concatenate([
            np.zeros(8000, dtype=np.float32),
            0.35 * np.sin(2 * np.pi * 300 * t[:6400]),
            np.zeros(8000, dtype=np.float32),
        ])
        rep = trim_silence_rms(short_centered, pad_ms=200, min_output_samples=MIN_REF_SAMPLES)
        self.assertTrue(rep.speech_found)
        self.assertGreaterEqual(rep.audio.size, MIN_REF_SAMPLES)
        self.assertGreaterEqual(extract_embedding_features(rep.audio).shape[1], RECOMMENDED_REF_FRAMES)
        self.assertEqual(rep.warnings(), [])
        self.assertGreater(rep.median_voiced_rms, 0.1)

        # Outlier rejection helper
        self.assertFalse(is_duration_outlier(1.30, [1.20, 1.25, 1.28])[0])
        self.assertTrue(is_duration_outlier(2.10, [1.20, 1.25, 1.28])[0])

    def test_trim_silence_warns_quiet_and_cutoff(self):
        rep_q = trim_silence_rms(np.zeros(16000, dtype=np.float32))
        self.assertFalse(rep_q.speech_found)
        self.assertTrue(rep_q.too_quiet)
        self.assertTrue(any("quiet" in w for w in rep_q.warnings()))

        t = np.arange(16000, dtype=np.float32) / SAMPLE_RATE
        edge_speech = np.concatenate([0.4 * np.sin(2 * np.pi * 300 * t[:8000]), np.zeros(8000, dtype=np.float32)])
        rep_e = trim_silence_rms(edge_speech)
        self.assertTrue(rep_e.cut_off_start)
        self.assertFalse(rep_e.cut_off_end)


class EmbeddingAndDetectorTests(unittest.TestCase):
    def setUp(self):
        self._servers: list[tuple] = []
        self._clients: list = []
        self._streams: list = []

    def tearDown(self):
        for st in self._streams:
            try:
                st._stop.set()
                if st._th is not None and st._th.is_alive():
                    st._th.join(timeout=1.5)
            except Exception:
                pass
        for cl in self._clients:
            try:
                cl.close()
            except Exception:
                pass
        for srv, th in self._servers:
            srv.shutdown()
            srv.server_close()
            if th.is_alive():
                th.join(timeout=2.0)

    def test_identical_clip_near_zero_and_noise_much_larger(self):
        t = np.arange(MIN_REF_SAMPLES, dtype=np.float32) / SAMPLE_RATE
        clip = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 660 * t)).astype(np.float32)
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 0.2, MIN_REF_SAMPLES).astype(np.float32)

        emb_a = extract_embedding_features(clip)
        emb_b = extract_embedding_features(clip.copy())
        emb_n = extract_embedding_features(noise)

        d_same = dtw_cosine_normalized_distance(emb_a, emb_b)
        d_noise = dtw_cosine_normalized_distance(emb_a, emb_n)
        self.assertEqual(emb_a.shape[0], 96)
        self.assertGreaterEqual(emb_a.shape[1], RECOMMENDED_REF_FRAMES)
        self.assertLess(d_same, 1e-6)
        self.assertGreater(d_noise, 0.05)
        self.assertGreater(d_noise, d_same + 0.05)

    def test_rejects_one_frame_refs_and_raises_if_none_valid(self):
        with tempfile.TemporaryDirectory() as d:
            ref_dir = Path(d)
            # 0.80 s -> 1 frame (invalid!)
            save_wav_16k_mono(ref_dir / "short-1frame.wav", np.zeros(12800, dtype=np.float32))
            det = LWakeDetector(ref_dir=ref_dir)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                with self.assertRaises(LWakeError):
                    det.load()
                self.assertTrue(any("1-frame" in str(x.message) for x in w))

    def test_adaptive_gate_and_speech_rms_guard_reject_room_noise(self):
        with tempfile.TemporaryDirectory() as d:
            ref_dir = Path(d)
            t = np.arange(MIN_REF_SAMPLES, dtype=np.float32) / SAMPLE_RATE
            clip = (0.3 * np.sin(2 * np.pi * 250 * t) + 0.15 * np.sin(2 * np.pi * 750 * t)).astype(np.float32)
            save_wav_16k_mono(ref_dir / "ref-01.wav", clip)

            det = LWakeDetector(
                ref_dir=ref_dir,
                threshold=0.25,
                buffer_size=1.2,
                slide_size=0.25,
                min_gate_rms=0.015,
                gate_multiplier=2.5,
                min_speech_rms=0.08,
            )
            det.load()

            # Seed room noise floor ~0.010 -> adaptive gate >= 0.025
            rng = np.random.default_rng(7)
            nf = det.seed_noise_floor([rng.normal(0.0, 0.010, 4000).astype(np.float32) for _ in range(8)])
            self.assertGreater(nf, 0.007)
            self.assertGreaterEqual(det.effective_gate_rms(), 0.015)

            # Room noise chunk is gated out without running ONNX/DTW
            res_noise = det.push_slide(rng.normal(0.0, 0.010, 4000).astype(np.float32))
            self.assertIsNone(res_noise.hit)
            self.assertTrue(res_noise.gated)
            self.assertEqual(res_noise.window_ms, 0.0)

            # Quiet matching signal (rms ~0.04 < min_speech_rms 0.08) cannot count as a HIT
            quiet_clip = clip * 0.18
            self.assertLess(speech_portion_rms(quiet_clip), 0.08)
            res_q = det.push_slide(quiet_clip)
            self.assertIsNone(res_q.hit)
            self.assertLess(res_q.best_dist, 0.25)
            self.assertTrue(res_q.rejected_quiet)

            # Loud matching speech triggers HIT and reports speech_rms
            res_hit = det.push_slide(clip)
            self.assertEqual(res_hit.hit, "ref-01.wav")
            self.assertGreater(res_hit.speech_rms, 0.15)
            self.assertIsNotNone(res_hit.candidate_audio)

    def test_consensus_and_capped_adaptive_gate(self):
        with tempfile.TemporaryDirectory() as d:
            ref_dir = Path(d)
            t = np.arange(MIN_REF_SAMPLES, dtype=np.float32) / SAMPLE_RATE
            clip_a = (0.3 * np.sin(2 * np.pi * 250 * t) + 0.15 * np.sin(2 * np.pi * 750 * t)).astype(np.float32)
            # Distinct second ref so clip_a matches ref-01 closely (~0) but not ref-02
            clip_b = (0.3 * np.sin(2 * np.pi * 900 * t) + 0.15 * np.sin(2 * np.pi * 1900 * t)).astype(np.float32)
            save_wav_16k_mono(ref_dir / "ref-01.wav", clip_a)
            save_wav_16k_mono(ref_dir / "ref-02.wav", clip_b)

            det = LWakeDetector(
                ref_dir=ref_dir,
                threshold=0.05,
                buffer_size=1.2,
                slide_size=0.25,
                min_gate_rms=0.015,
                max_gate_rms=0.045,
                gate_multiplier=2.5,
                min_speech_rms=0.03,
                consensus="2",
            )
            det.load()

            # Continuous loud audio cannot push adaptive gate past max_gate_rms=0.045
            loud = np.full(4000, 0.5, dtype=np.float32)
            for _ in range(15):
                det._update_noise_floor(0.5)
            self.assertLessEqual(det.effective_gate_rms(), 0.045)
            det.seed_noise_floor([np.full(4000, 0.005, dtype=np.float32) for _ in range(8)])
            self.assertLessEqual(det.effective_gate_rms(), 0.045)

            # With consensus="2", matching only 1 of 2 refs sets min_over_refs_hit=True but hit=None
            res = det.push_slide(clip_a)
            self.assertTrue(res.min_over_refs_hit)
            self.assertEqual(res.under_count, 1)
            self.assertIsNone(res.hit)

            # With consensus="off", 1 ref triggers and populates candidate_audio
            det.consensus = "off"
            res_off = det.push_slide(clip_a)
            self.assertEqual(res_off.hit, "ref-01.wav")
            self.assertIsNotNone(res_off.candidate_audio)
            wav = pcm_float_to_wav_bytes(res_off.candidate_audio)
            self.assertTrue(wav.startswith(b"RIFF"))

    def test_stage_b_fuzzy_wake_confirmation(self):
        phrases = ["hey urja", "hey urge", "hey erja", "hey orja"]
        self.assertEqual(normalize_wake_text("  Hey, Urja! "), "hey urja")
        for good in ["Hey Urja.", "Hey, urge!", "Hey erja?", "yeah hey urja", "Well hey orja open chrome"]:
            ok, matched, span, sim, _ = confirm_wake_transcript(good, phrases, threshold=0.78)
            self.assertTrue(ok, (good, matched, span, sim))
            self.assertGreaterEqual(sim, 0.78)

        # Lone single words and non-hey prefixes must NEVER match when allow_fused=False
        for bad in [
            "urge", "orja", "urja", "hey", "hiyuja", "heyurja",
            "my urge", "the orja",
            "the weather is nice today", "I have an urge to read", "",
        ]:
            ok, _, span, sim, _ = confirm_wake_transcript(bad, phrases, threshold=0.78, allow_fused=False)
            self.assertFalse(ok, (bad, span, sim))

        # Default WAKE_PHRASES: 2-word phrases only ("hilda" removed from defaults);
        # single-word transcripts NEVER confirm when allow_fused=False, and real 2-word
        # phrases like "hi hilda" must NEVER match a single-word alias.
        from urja.config import Settings
        default_phrases = [p.strip() for p in Settings().wake_phrases.split(",") if p.strip()]
        self.assertIn("hi urja", default_phrases)
        self.assertIn("hey uja", default_phrases)
        self.assertNotIn("hilda", default_phrases)
        for p in ("Hi, Urja!", "Hey uja."):
            ok, _, _, _, _ = confirm_wake_transcript(p, default_phrases, threshold=0.78)
            self.assertTrue(ok, p)
        # Fused tokens ("hiyuja", "heyurja") require strong Stage A (allow_fused=True)
        for fused in ("hiyuja", "heyurja"):
            ok_weak, _, _, _, _ = confirm_wake_transcript(fused, default_phrases, threshold=0.78, allow_fused=False)
            self.assertFalse(ok_weak, f"fused {fused!r} must be rejected without strong Stage A")
            ok_strong, _, span, sim, _ = confirm_wake_transcript(fused, default_phrases, threshold=0.78, allow_fused=True)
            self.assertTrue(ok_strong, (fused, span, sim))
        # "hilda" and "hi hilda" must NEVER confirm on defaults (weak or strong Stage A)
        for bad in ("Hilda.", "hilda", "hi hilda", "hello hilda", "Yeah, Hilda!"):
            for af in (False, True):
                ok_b, _, span, sim, _ = confirm_wake_transcript(bad, default_phrases, threshold=0.78, allow_fused=af)
                self.assertFalse(ok_b, (bad, af, span, sim))
        # Even if a user manually adds a single-word alias like "hilda" in .env:
        #   - allow_fused=False rejects lone "hilda"
        #   - multi-word "hi hilda" / "yeah hilda" is ALWAYS rejected (even with allow_fused=True)
        #   - lone "Hilda." confirms ONLY when allow_fused=True
        custom_phrases = [*default_phrases, "hilda"]
        self.assertFalse(confirm_wake_transcript("Hilda.", custom_phrases, threshold=0.78, allow_fused=False)[0])
        for multi in ("hi hilda", "hey hilda", "yeah hilda", "did hilda call"):
            for af in (False, True):
                self.assertFalse(
                    confirm_wake_transcript(multi, custom_phrases, threshold=0.78, allow_fused=af)[0],
                    (multi, af),
                )
        self.assertTrue(confirm_wake_transcript("Hilda.", custom_phrases, threshold=0.78, allow_fused=True)[0])
        # Lone "urja" / "urge" must remain rejected EVEN when allow_fused=True or misconfigured
        for lone in ("urja", "urge"):
            ok_lone, _, span, sim, _ = confirm_wake_transcript(lone, [*default_phrases, lone], threshold=0.78, allow_fused=True)
            self.assertFalse(ok_lone, (lone, span, sim))

    def test_confirm_ring_and_async_timeout_handling(self):
        import http.server, threading, time
        import httpx
        from urja.speech.stt import WhisperServer
        from urja.wake_eval import CandidateMeta, _AsyncConfirmer, _ConfirmRing

        ring = _ConfirmRing(10)
        ring.push(np.arange(6, dtype=np.float32))
        ring.push(np.arange(6, 14, dtype=np.float32))
        np.testing.assert_allclose(ring.snapshot(), np.arange(4, 14, dtype=np.float32))

        class SlowH(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                time.sleep(0.5)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SlowH)
        srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_th.start()
        self._servers.append((srv, srv_th))
        ws = WhisperServer("x.exe", "m.bin")
        ws._proc = unittest.mock.MagicMock()
        ws._proc.poll.return_value = None
        ws._client = httpx.Client(base_url=f"http://127.0.0.1:{srv.server_address[1]}", trust_env=False)
        self._clients.append(ws._client)

        conf = _AsyncConfirmer()
        meta = CandidateMeta("m", 0.1, 2, 0.1, 0.2, 0.2, 0.5)
        conf.start(meta, np.ones(1600, dtype=np.float32), ws, ["hey urja"], 0.78, "Urja.", 0.15)
        res = None
        for _ in range(40):
            res = conf.poll()
            if res is not None:
                break
            time.sleep(0.05)
        self.assertIsNotNone(res)
        _, (ok, raw, _, _, _, _) = res
        self.assertFalse(ok)
        self.assertIn("error/timeout", raw)

    def test_end_to_end_continuous_and_detect_candidate_paths(self):
        import contextlib
        import http.server
        import io
        import json
        import sys
        import threading
        import time
        import types
        import httpx
        from urja.speech.stt import WhisperServer
        from urja.wake_eval import run_lwake_continuous, run_lwake_detect

        with tempfile.TemporaryDirectory() as d:
            ref_dir = Path(d)
            n_samp = int(1.2 * SAMPLE_RATE)
            t = np.arange(n_samp, dtype=np.float32) / SAMPLE_RATE
            clip = (0.35 * np.sin(2 * np.pi * 240 * t) + 0.18 * np.sin(2 * np.pi * 620 * t)).astype(np.float32)
            save_wav_16k_mono(ref_dir / "ref-01.wav", clip)
            save_wav_16k_mono(ref_dir / "ref-02.wav", clip)

            rng = np.random.default_rng(11)
            quiet_chunk = rng.normal(0.0, 0.004, 800).astype(np.float32)
            # 2.0s calibration + 1.2s wake clip + 0.35s post-pad (>200ms) + 0.1s quiet tail
            feed_chunks = (
                [quiet_chunk] * 40
                + [clip[i : i + 800] for i in range(0, clip.size, 800)]
                + [clip[:800] * 0.25 for _ in range(7)]
                + [quiet_chunk] * 2
            )

            streams_ref = self._streams

            class _FakeStream:
                def __init__(self, *, samplerate, channels, dtype, blocksize, callback):
                    self._cb = callback
                    self._stop = threading.Event()
                    self._th = None
                    streams_ref.append(self)

                def __enter__(self):
                    def _run():
                        for ch in feed_chunks:
                            if self._stop.is_set():
                                break
                            self._cb(ch[:, None], ch.size, None, None)
                            time.sleep(0.002)
                        while not self._stop.is_set():
                            time.sleep(0.01)

                    self._th = threading.Thread(target=_run, daemon=True)
                    self._th.start()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    self._stop.set()
                    if self._th is not None:
                        self._th.join(timeout=1.0)

            fake_sd = types.SimpleNamespace(InputStream=_FakeStream)

            server_state = {"text": "Hey Urja.", "delay": 0.0, "reqs": 0, "wav_bytes": b""}

            class MockWhisperH(http.server.BaseHTTPRequestHandler):
                def do_POST(self):
                    n = int(self.headers.get("Content-Length", 0))
                    body = self.rfile.read(n)
                    server_state["reqs"] += 1
                    server_state["wav_bytes"] = body
                    if server_state["delay"] > 0:
                        time.sleep(server_state["delay"])
                    payload = json.dumps({"text": server_state["text"]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

                def log_message(self, *a):
                    pass

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockWhisperH)
            srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_th.start()
            self._servers.append((srv, srv_th))
            ws = WhisperServer("x.exe", "m.bin")
            ws._proc = unittest.mock.MagicMock()
            ws._proc.poll.return_value = None
            ws._client = httpx.Client(base_url=f"http://127.0.0.1:{srv.server_address[1]}", trust_env=False)
            self._clients.append(ws._client)

            try:
                scenarios = [
                    ("confirmed", "yeah hey urja open chrome", 0.0, "CONFIRMED=YES", "Confirmed wake: 1"),
                    ("rejected", "Good morning everyone", 0.0, "CONFIRMED=NO", "Confirmed wake: 0"),
                    ("timeout", "Hey Urja.", 0.4, "CONFIRMED=NO", "Confirmed wake: 0"),
                ]
                for label, resp_text, delay_s, expect_cand, expect_sum in scenarios:
                    det = LWakeDetector(
                        ref_dir=ref_dir, threshold=0.25, buffer_size=1.2, slide_size=0.25,
                        min_gate_rms=0.015, max_gate_rms=0.045, gate_multiplier=2.5,
                        min_speech_rms=0.05, consensus="2",
                    )
                    det.load()
                    server_state.update({"text": resp_text, "delay": delay_s, "reqs": 0, "wav_bytes": b""})
                    buf = io.StringIO()
                    with unittest.mock.patch.dict(sys.modules, {"sounddevice": fake_sd}):
                        with contextlib.redirect_stdout(buf):
                            rc = run_lwake_continuous(
                                det, duration_s=0.45, title="E2E Test", instruction=label,
                                cooldown_s=3.0, ws=ws, wake_phrases=["hey urja", "hey urge"],
                                match_threshold=0.78, prompt_hint="Urja.",
                                confirm_buffer_s=2.2, post_ms=200, confirm_timeout_s=0.15,
                            )
                    out = buf.getvalue()
                    self.assertEqual(rc, 0, out)
                    self.assertEqual(server_state["reqs"], 1, (label, out))
                    self.assertIn(b"RIFF", server_state["wav_bytes"][:512])
                    self.assertIn("[CANDIDATE @", out, (label, out))
                    self.assertIn(expect_cand, out, (label, out))
                    self.assertIn(expect_sum, out, (label, out))
                    if label == "timeout":
                        self.assertIn("error/timeout", out, out)
                    else:
                        self.assertIn("span='hey urja'" if label == "confirmed" else "raw='Good morning everyone'", out)

                # Also exercise run_lwake_detect end-to-end through CandidateMeta -> _log_candidate -> WAKE
                det2 = LWakeDetector(
                    ref_dir=ref_dir, threshold=0.25, buffer_size=1.2, slide_size=0.25,
                    min_gate_rms=0.015, max_gate_rms=0.045, gate_multiplier=2.5,
                    min_speech_rms=0.05, consensus="2",
                )
                det2.load()
                # Add extra 0.6s silence chunks first for the 0.5s per-trial discard
                detect_chunks = [quiet_chunk] * 12 + feed_chunks

                class _DetectFakeStream(_FakeStream):
                    def __enter__(self):
                        def _run():
                            for ch in detect_chunks:
                                if self._stop.is_set():
                                    break
                                self._cb(ch[:, None], ch.size, None, None)
                                time.sleep(0.002)
                            while not self._stop.is_set():
                                time.sleep(0.01)

                        self._th = threading.Thread(target=_run, daemon=True)
                        self._th.start()
                        return self

                fake_sd_detect = types.SimpleNamespace(InputStream=_DetectFakeStream)
                server_state.update({"text": "Hey Urja.", "delay": 0.0, "reqs": 0})
                buf2 = io.StringIO()
                with unittest.mock.patch.dict(sys.modules, {"sounddevice": fake_sd_detect}):
                    with contextlib.redirect_stdout(buf2):
                        rc2 = run_lwake_detect(
                            det2, trials=1, window_s=4.0, phrase="Hey Urja",
                            ws=ws, wake_phrases=["hey urja"], match_threshold=0.78,
                            prompt_hint="Urja.", cooldown_s=3.0,
                            confirm_buffer_s=2.2, post_ms=200, confirm_timeout_s=0.5,
                        )
                out2 = buf2.getvalue()
                self.assertEqual(rc2, 0, out2)
                self.assertIn("CAND ->", out2)
                self.assertIn("CONFIRMED=YES", out2)
                self.assertIn("WAKE ->", out2)
            finally:
                ws._client.close()
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
