"""Tests for Hinglish linguistics, STT failure taxonomy, and benchmark runner."""

import unittest

from hinglish_coach.benchmark.metrics import evaluate_utterance
from hinglish_coach.benchmark.runner import run_benchmark
from hinglish_coach.linguistics import (
    compute_code_mixing_index,
    normalize_tokens,
    tag_hinglish_tokens,
    tokenize,
)


class TestBenchmark(unittest.TestCase):
    def test_hinglish_tagging_and_cmi(self):
        tokens = tokenize("Toh basically kal deployment ke time backend crash ho gaya yaar")
        tagged = tag_hinglish_tokens(tokens)
        langs = [t["language"] for t in tagged]
        self.assertEqual(langs[0], "hi")   # Toh
        self.assertEqual(langs[1], "en")   # basically
        self.assertEqual(langs[2], "hi")   # kal
        self.assertEqual(langs[3], "en")   # deployment
        self.assertTrue(tagged[1]["is_switch_point"])
        cmi = compute_code_mixing_index(langs)
        self.assertGreater(cmi["cmi"], 30.0)
        self.assertGreaterEqual(cmi["switch_count"], 4)

    def test_devanagari_normalized_wer(self):
        ref = "Haan kal meeting mein milte hain"
        hyp = "हाँ कल meeting में milte हैं"
        ev = evaluate_utterance("u1", "whisper", "small", ref, hyp)
        self.assertGreater(ev.wer, 0.5)
        self.assertLess(ev.normalized_wer, ev.wer)
        self.assertGreater(ev.failure_counts.get("script_drift", 0), 0)

    def test_anglicization_and_filler_deletion_taxonomy(self):
        ref = "Toh basically kal deployment ke time yaar"
        hyp = "basically call deployment ke time your"
        ev = evaluate_utterance("u2", "whisper", "en", ref, hyp)
        self.assertGreater(ev.failure_counts.get("filler_deletion", 0), 0)
        self.assertGreater(ev.failure_counts.get("anglicized_mishearing", 0), 0)
        self.assertLess(ev.filler_retention_rate, 1.0)
        self.assertGreater(ev.switch_point_wer, ev.monolingual_wer)

    def test_corpus_benchmark_runner(self):
        res = run_benchmark()
        summaries = res["summary"]["engine_summaries"]
        self.assertEqual(len(summaries), 4)
        by_model = {s["model"]: s for s in summaries}
        self.assertGreater(
            by_model["whisper-en-prior"]["avg_wer"],
            by_model["hinglish-aware-prompted"]["avg_wer"],
        )


if __name__ == "__main__":
    unittest.main()
