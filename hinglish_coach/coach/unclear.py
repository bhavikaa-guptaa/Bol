"""Unclear word detection calibrated to Hinglish STT failure profiles and acoustic clarity."""

from __future__ import annotations

from typing import Any, Dict, List

from hinglish_coach import UnclearWordFlag, WordTiming
from hinglish_coach.benchmark.metrics import ANGLICIZATION_HINTS
from hinglish_coach.coach.pacing import estimate_syllables
from hinglish_coach.linguistics import has_devanagari

# Build reverse lookup: English collision word -> possible intended Hindi words
_REVERSE_ANGLICIZATION: Dict[str, List[str]] = {}
for hi_word, en_lookalikes in ANGLICIZATION_HINTS.items():
    for en_w in en_lookalikes:
        _REVERSE_ANGLICIZATION.setdefault(en_w, []).append(hi_word)


def detect_unclear_words(
    words: List[WordTiming],
    word_acoustics: List[Dict[str, Any]],
) -> List[UnclearWordFlag]:
    """
    Identify unclear, mumbled, or STT-vulnerable words by fusing:
    1. STT confidence / switch-boundary uncertainty
    2. Acoustic energy drops (trailing off) & rushed syllable bursts
    3. Known Hinglish STT failure collisions (Anglicization / script drift)
    """
    flags: List[UnclearWordFlag] = []
    if not words:
        return flags

    has_devanagari_majority = sum(1 for w in words if has_devanagari(w.word)) > len(words) * 0.5

    for i, w in enumerate(words):
        ac = word_acoustics[i] if i < len(word_acoustics) else {}
        reasons: List[str] = []
        severity_points = 0

        conf = w.confidence
        drop_db = float(ac.get("drop_db") or 0.0)
        energy_db = ac.get("energy_db")
        dur = max(0.03, w.end - w.start)
        syl_rate = estimate_syllables(w.word) / dur

        # 1. STT confidence signal (stricter threshold at language switch boundaries)
        if conf is not None:
            if conf < 0.55:
                reasons.append(f"Very low STT confidence ({conf:.2f})")
                severity_points += 2
            elif conf < 0.72 and w.is_switch_point:
                reasons.append(f"Low confidence ({conf:.2f}) at code-switch boundary")
                severity_points += 2
            elif conf < 0.68:
                reasons.append(f"Uncertain STT recognition ({conf:.2f})")
                severity_points += 1

        # 2. Acoustic volume drop / trailing off
        if energy_db is not None and drop_db >= 11.0:
            reasons.append(f"Volume trailed off (-{drop_db:.1f} dB below median speech)")
            severity_points += 2
        elif energy_db is not None and drop_db >= 7.5:
            reasons.append(f"Soft articulation (-{drop_db:.1f} dB)")
            severity_points += 1

        # 3. Rushed / clipped articulation burst (ignore tiny 1-2 char function words unless extreme)
        if len(w.word) >= 4 and syl_rate >= 6.2 and dur < 0.35:
            reasons.append(f"Rushed articulation ({syl_rate:.1f} syl/sec)")
            severity_points += 1

        # 4. Hinglish STT failure-mode pattern checks
        low = w.word.strip(".,!?;:\"'()").lower()
        prev_lang = words[i - 1].language if i > 0 else "en"
        next_lang = words[i + 1].language if i + 1 < len(words) else "en"

        if low in _REVERSE_ANGLICIZATION and (prev_lang == "hi" or next_lang == "hi"):
            candidates = "/".join(_REVERSE_ANGLICIZATION[low][:2])
            if conf is None or conf < 0.80:
                reasons.append(
                    f"Possible STT Anglicization in Hindi context (did you mean '{candidates}'?)"
                )
                severity_points += 1

        if has_devanagari(w.word) and not has_devanagari_majority:
            reasons.append("Mixed-script STT drift (Devanagari token inside Romanized transcript)")
            severity_points += 1

        if severity_points > 0:
            severity = "high" if severity_points >= 3 else ("medium" if severity_points == 2 else "low")
            if energy_db is not None and drop_db >= 8.0:
                suggestion = "Project through the end of the phrase — avoid dropping volume on trailing Hindi/English words."
            elif syl_rate >= 6.0:
                suggestion = "Slow down slightly around this syllable cluster so consonants stay crisp."
            elif w.is_switch_point:
                suggestion = "Add a crisp 150ms micro-articulation pause when switching languages so listeners (and ASR) lock on."
            else:
                suggestion = "Enunciate vowel/consonant boundaries clearly."

            flags.append(
                UnclearWordFlag(
                    word=w.word,
                    word_index=i,
                    start=w.start,
                    end=w.end,
                    severity=severity,
                    reasons=reasons,
                    stt_confidence=conf,
                    local_energy_db=energy_db,
                    at_switch_point=w.is_switch_point,
                    suggestion=suggestion,
                )
            )

    return flags
