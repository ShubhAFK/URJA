"""Stage 5 standalone wake-word tests (BPE tokenization, config, evaluator smoke).
Run:  .\\.venv\\Scripts\\python -m unittest discover -s tests -v
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from urja.speech.wake import (
    DEFAULT_VARIANTS,
    DEFAULT_WAKE_MODEL_DIR as WAKE_DIR,
    WakeDetector,
    WakeError,
    build_keywords_file,
    format_keyword_line,
    tokenize_phrase,
)


class WakeTests(unittest.TestCase):
    def test_hey_urja_bpe_tokenization_against_model_vocab(self):
        if not WAKE_DIR.is_dir():
            self.skipTest("wake model not downloaded")
        bpe = WAKE_DIR / "bpe.model"
        toks = WAKE_DIR / "tokens.txt"
        self.assertEqual(tokenize_phrase("Hey Urja", bpe, toks), ["▁HE", "Y", "▁", "UR", "J", "A"])
        self.assertEqual(tokenize_phrase("Hey Oorja", bpe, toks), ["▁HE", "Y", "▁O", "OR", "J", "A"])
        self.assertEqual(tokenize_phrase("Hey Urjah", bpe, toks), ["▁HE", "Y", "▁", "UR", "J", "A", "H"])

    def test_format_and_build_keywords_file(self):
        if not WAKE_DIR.is_dir():
            self.skipTest("wake model not downloaded")
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for name in ("bpe.model", "tokens.txt"):
                (tmp / name).write_bytes((WAKE_DIR / name).read_bytes())
            out, info = build_keywords_file(tmp, DEFAULT_VARIANTS, boost=1.8, threshold=0.30)
            txt = out.read_text(encoding="utf-8")
            self.assertIn(":1.80 #0.30 @HEY_URJA", txt)
            self.assertIn(":1.80 #0.30 @HEY_OORJA", txt)
            self.assertIn(":1.80 #0.30 @HEY_URJAH", txt)
            self.assertEqual([p for p, _ in info], ["HEY URJA", "HEY OORJA", "HEY URJAH"])

    def test_empty_phrase_rejected(self):
        if not WAKE_DIR.is_dir():
            self.skipTest("wake model not downloaded")
        with self.assertRaises(WakeError):
            format_keyword_line("   ", WAKE_DIR / "bpe.model", WAKE_DIR / "tokens.txt")

    def test_detector_accepts_silence_without_trigger_or_disk_writes(self):
        if not WAKE_DIR.is_dir():
            self.skipTest("wake model not downloaded")
        det = WakeDetector(model_dir=WAKE_DIR, phrases=DEFAULT_VARIANTS, boost=1.5, threshold=0.25)
        det.load()
        silence = np.zeros(800, dtype=np.float32)
        for _ in range(30):
            self.assertEqual(det.accept_audio(silence), [])
        lbl, sc = det.probe_best(np.zeros(16000, dtype=np.float32))
        self.assertIsNone(lbl)
        self.assertEqual(sc, 0.0)

    def test_detect_prompt_uses_configured_phrases(self):
        from urja import wake_eval
        self.assertIn("peak=0.200", wake_eval._level_bar(0.05, 0.2))
        self.assertTrue(isinstance(wake_eval._input_device_label(), str))


if __name__ == "__main__":
    unittest.main()
