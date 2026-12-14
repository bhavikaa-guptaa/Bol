"""Acoustic & lexical pacing, syllable rate, pause profile, and code-switch cadence analysis."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from hinglish_coach import PauseEvent, WordTiming
from hinglish_coach.linguistics import compute_code_mixing_index


def estimate_syllables(word: str) -> int:
    """Estimate syllable count for Romanized Hindi + English tokens via vowel nuclei."""
    clean = re.sub(r"[^a-zA-Z\u0900-\u097F]", "", word).lower()
    if not clean:
        return 1
    # Devanagari matra/vowel rough count
    if any("\u0900" <= c <= "\u097F" for c in clean):
        vowels = re.findall(r"[अआइईउऊएऐओऔािीुूेैोौ]", clean)
        return max(1, len(vowels))
    groups = re.findall(r"[aeiouy]+", clean)
    count = len(groups)
    if clean.endswith("e") and not clean.endswith(("le", "ee", "ye")) and count > 1:
        count -= 1
    return max(1, count)


def analyze_pacing(
    words: List[WordTiming],
    pauses: List[PauseEvent],
    duration_sec: float,
    window_sec: float = 5.0,
) -> Dict[str, Any]:
    """Compute WPM, articulation rate, syllables/sec, pause distribution, and switch cadence."""
    if not words:
        return {
            "total_words": 0,
            "duration_sec": round(duration_sec, 2),
            "total_wpm": 0.0,
            "articulation_wpm": 0.0,
            "syllables_per_sec": 0.0,
            "pace_band": "no_speech",
            "pause_count": len(pauses),
            "total_pause_sec": 0.0,
            "silence_ratio": 0.0,
            "hesitations_count": 0,
            "pauses_before_switch": 0,
            "switches_per_min": 0.0,
            "cmi": {"cmi": 0.0, "hi_ratio": 0.0, "en_ratio": 0.0, "switch_count": 0},
            "timeline": [],
        }

    eff_duration = max(duration_sec, words[-1].end, 0.5)
    total_pause_sec = sum(p.duration for p in pauses)
    speaking_sec = max(0.4, eff_duration - total_pause_sec)

    n_words = len(words)
    total_wpm = round((n_words / eff_duration) * 60.0, 1)
    articulation_wpm = round((n_words / speaking_sec) * 60.0, 1)

    total_syllables = sum(estimate_syllables(w.word) for w in words)
    syllables_per_sec = round(total_syllables / speaking_sec, 2)

    if articulation_wpm < 105:
        pace_band = "too_slow"
    elif articulation_wpm <= 155:
        pace_band = "optimal"
    elif articulation_wpm <= 180:
        pace_band = "slightly_fast"
    else:
        pace_band = "rushed"

    hesitations = [p for p in pauses if p.kind in {"hesitation", "long_stall"}]
    pauses_before_switch = sum(1 for p in pauses if p.before_switch)

    cmi = compute_code_mixing_index([w.language for w in words])
    switches_per_min = round((cmi["switch_count"] / eff_duration) * 60.0, 1)

    # Sliding/bucketed WPM timeline for chart rendering
    timeline: List[Dict[str, Any]] = []
    bucket = max(2.5, min(window_sec, eff_duration))
    t = 0.0
    while t < eff_duration - 0.1:
        t_end = min(eff_duration, t + bucket)
        win_words = [w for w in words if t <= (w.start + w.end) * 0.5 < t_end]
        span = max(0.5, t_end - t)
        win_wpm = round((len(win_words) / span) * 60.0, 1)
        win_switches = sum(1 for w in win_words if w.is_switch_point)
        timeline.append(
            {
                "start": round(t, 2),
                "end": round(t_end, 2),
                "label": f"{round(t, 1)}s",
                "wpm": win_wpm,
                "word_count": len(win_words),
                "switches": win_switches,
            }
        )
        t += bucket

    return {
        "total_words": n_words,
        "duration_sec": round(eff_duration, 2),
        "speaking_sec": round(speaking_sec, 2),
        "total_wpm": total_wpm,
        "articulation_wpm": articulation_wpm,
        "syllables_per_sec": syllables_per_sec,
        "pace_band": pace_band,
        "pause_count": len(pauses),
        "total_pause_sec": round(total_pause_sec, 2),
        "silence_ratio": round(total_pause_sec / eff_duration, 3),
        "hesitations_count": len(hesitations),
        "pauses_before_switch": pauses_before_switch,
        "switches_per_min": switches_per_min,
        "cmi": cmi,
        "timeline": timeline,
    }
