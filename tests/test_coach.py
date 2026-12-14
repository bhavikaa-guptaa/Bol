"""Tests for Hinglish speech coach: WAV acoustics, filler disambiguation, pacing, and unclear words."""

import os
import tempfile
import unittest

from hinglish_coach import WordTiming
from hinglish_coach.coach.analyzer import analyze_speech
from hinglish_coach.coach.audio_features import extract_wav_features
from hinglish_coach.coach.fillers import detect_fillers
from hinglish_coach.samples import SAMPLE_SCENARIOS, ensure_sample_wav


class TestSpeechCoach(unittest.TestCase):
    def test_filler_contextual_disambiguation(self):
        # Non-filler uses of 'like' and 'matlab' should NOT be flagged
        clean_words = [
            WordTiming("I", 0.0, 0.2, language="en"),
            WordTiming("like", 0.2, 0.4, language="en"),
            WordTiming("this", 0.4, 0.6, language="en"),
            WordTiming("iska", 0.7, 0.9, language="hi"),
            WordTiming("matlab", 0.9, 1.2, language="hi"),
            WordTiming("kya", 1.2, 1.4, language="hi"),
            WordTiming("hai", 1.4, 1.6, language="hi"),
        ]
        self.assertEqual(len(detect_fillers(clean_words)), 0)

        # Filler uses + STT split 'mat lab' SHOULD be flagged
        filler_words = [
            WordTiming("Toh", 0.0, 0.2, language="hi"),
            WordTiming("basically", 0.25, 0.6, language="en", is_switch_point=True),
            WordTiming("yaar", 0.7, 1.0, language="hi", is_switch_point=True),
            WordTiming("mat", 1.1, 1.3, language="en", is_switch_point=True),
            WordTiming("lab", 1.3, 1.5, language="en"),
            WordTiming("simple", 1.55, 1.75, language="en"),
            WordTiming("ho", 1.78, 1.9, language="hi", is_switch_point=True),
            WordTiming("na", 1.92, 2.05, language="hi"),
            WordTiming("theek", 2.1, 2.3, language="hi"),
            WordTiming("hai", 2.3, 2.5, language="hi"),
            WordTiming("na", 2.5, 2.7, language="hi"),
        ]
        found = detect_fillers(filler_words)
        phrases = [f.phrase.lower() for f in found]
        self.assertIn("toh", phrases)
        self.assertIn("basically", phrases)
        self.assertIn("yaar", phrases)
        self.assertIn("mat lab", phrases)
        self.assertIn("na", phrases)
        self.assertIn("theek hai na", phrases)

    def test_wav_acoustics_and_end_to_end_coach(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = ensure_sample_wav("standup_rushed", tmpdir)
            self.assertTrue(os.path.exists(wav_path))
            ac = extract_wav_features(wav_path)
            self.assertGreater(ac["duration_sec"], 8.0)
            self.assertGreater(len(ac["speech_segments"]), 2)

            scenario = SAMPLE_SCENARIOS[0]
            report = analyze_speech(audio_path=wav_path, transcript=scenario["transcript"])
            self.assertIn("scores", report)
            self.assertGreater(report["fillers"]["total_fillers"], 2)
            self.assertGreater(report["pacing"]["articulation_wpm"], 80.0)
            # Trailing low-energy ending in standup_rushed should trigger unclear word flags
            self.assertGreater(len(report["unclear_words"]), 0)
            self.assertGreater(len(report["coaching_tips"]), 0)
            # Silence gap around 4.7s-5.65s must be preserved in word alignment
            self.assertGreater(report["pacing"]["pause_count"], 0)
            for w in report["annotated_words"]:
                self.assertGreater(w["end"], w["start"])

    def test_acoustic_only_and_text_only_modes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = ensure_sample_wav("standup_rushed", tmpdir)
            acoustic_only = analyze_speech(audio_path=wav_path, engine="manual")
            self.assertIsNone(acoustic_only["scores"]["overall"])
            self.assertTrue(acoustic_only["pacing"]["pacing_measured"])
            self.assertEqual(acoustic_only["pacing"]["pace_band"], "acoustic_only")
            self.assertGreater(acoustic_only["pacing"]["pause_count"], 0)
            self.assertGreater(acoustic_only["acoustic"]["acoustic_syllables_per_sec"], 0.0)

        text_only = analyze_speech(transcript="Toh basically kal deployment ke time yaar")
        self.assertFalse(text_only["pacing"]["pacing_measured"])
        self.assertEqual(text_only["pacing"]["pace_band"], "text_only_unmeasured")
        self.assertGreater(text_only["fillers"]["total_fillers"], 1)


if __name__ == "__main__":
    unittest.main()
