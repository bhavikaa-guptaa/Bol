"""Hinglish-specific filler detection with contextual disambiguation & STT-swallowed filler recovery."""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from hinglish_coach import FillerInstance, WordTiming

# Multi-word Hinglish & English filler phrases (checked on lowercased tokens)
MULTI_WORD_FILLERS: Dict[Tuple[str, ...], str] = {
    ("you", "know"): "english_filler",
    ("i", "mean"): "english_filler",
    ("kind", "of"): "english_filler",
    ("sort", "of"): "english_filler",
    ("so", "yeah"): "english_filler",
    ("or", "something"): "english_filler",
    ("kya", "bolte"): "hindi_filler",
    ("acha", "dekho"): "discourse_marker",
    ("accha", "dekho"): "discourse_marker",
    ("matlab", "ki"): "hindi_filler",
    ("theek", "hai", "na"): "discourse_marker",
    ("thik", "hai", "na"): "discourse_marker",
    ("samajh", "rahe", "ho"): "discourse_marker",
    ("mat", "lab"): "swallowed_filler_suspected",  # Common Whisper split of "matlab"
}

UNAMBIGUOUS_HINDI_FILLERS: Set[str] = {
    "yaar", "mtlb", "arre", "arey", "acha", "accha", "achha", "haan", "ekdum", "bhai",
}

UNAMBIGUOUS_ENGLISH_FILLERS: Set[str] = {
    "um", "uh", "erm", "er", "ah", "hmm", "basically", "actually", "literally",
}

# Context-dependent words requiring disambiguation
CONTEXTUAL_FILLERS: Set[str] = {"matlab", "toh", "na", "like", "right", "so", "well"}

# Tokens that frequently appear when English-biased STT mishears a Hindi filler
STT_MANGLED_FILLER_HINTS: Dict[str, str] = {
    "your": "yaar",
    "yard": "yaar",
    "to": "toh",
    "though": "toh",
    "huh": "haan",
    "deco": "dekho",
    "now": "na",
}


def _context_window(words: List[WordTiming], idx: int, radius: int = 3) -> str:
    lo = max(0, idx - radius)
    hi = min(len(words), idx + radius + 1)
    return " ".join(w.word for w in words[lo:hi])


def _is_contextual_filler(
    low: str,
    idx: int,
    words: List[WordTiming],
    lows: List[str],
) -> Tuple[bool, str, float]:
    prev_w = lows[idx - 1] if idx > 0 else ""
    next_w = lows[idx + 1] if idx + 1 < len(lows) else ""
    prev_lang = words[idx - 1].language if idx > 0 else "unknown"
    next_lang = words[idx + 1].language if idx + 1 < len(words) else "unknown"
    gap_before = (words[idx].start - words[idx - 1].end) if idx > 0 else 0.5

    if low == "matlab":
        # Non-filler when asking/stating meaning: "iska matlab kya", "ka matlab hai"
        if prev_w in {"iska", "uska", "ka", "kya", "no", "the"} or next_w in {"kya", "hai", "tha"}:
            return False, "", 0.0
        return True, "Clause-level Hinglish filler ('matlab')", 0.92

    if low == "toh":
        # Sentence-initial or adjacent to English filler ("toh basically", "ho na toh")
        if idx == 0 or next_w in {"basically", "actually", "yaar", "matlab"} or prev_w in {"na", "haan", "acha"}:
            return True, "Discourse particle 'toh' bridging clauses", 0.88
        if gap_before >= 0.35 or words[idx].is_switch_point:
            return True, "Hesitation / transition particle 'toh'", 0.82
        return False, "", 0.0

    if low == "na":
        # Tag question/filler at end of clause ("simple ho na", "theek hai na") vs negation ("na karo")
        if next_w in {"karo", "kar", "karna", "jao", "bolo", "de"}:
            return False, "", 0.0
        if idx == len(words) - 1 or next_w in {"toh", "yaar", "matlab", "so", "and", "bhai"} or prev_lang == "hi":
            return True, "Tag particle 'na' seeking confirmation", 0.86
        return False, "", 0.0

    if low == "like":
        # Verb usage: "I like", "would like", "looks like", "something like"
        if prev_w in {"i", "we", "you", "they", "would", "could", "looks", "seems", "something", "nothing", "anything", "feel"}:
            return False, "", 0.0
        if next_w in {"this", "that", "it", "him", "her", "them", "a", "an", "to"} and prev_w in {"don't", "didn't", "really"}:
            return False, "", 0.0
        return True, "Filler/quotative 'like'", 0.80

    if low == "so":
        if idx == 0 or next_w in {"basically", "actually", "yeah", "like", "toh", "matlab"} or gap_before >= 0.4:
            return True, "Transition filler 'so'", 0.78
        return False, "", 0.0

    if low == "well":
        if idx == 0 or gap_before >= 0.4:
            return True, "Hesitation marker 'well'", 0.76
        return False, "", 0.0

    if low == "right":
        if idx == len(words) - 1 or (idx + 1 < len(words) and (words[idx + 1].start - words[idx].end) >= 0.35):
            return True, "Tag filler 'right'", 0.78
        return False, "", 0.0

    return False, "", 0.0


def detect_fillers(words: List[WordTiming]) -> List[FillerInstance]:
    """Detect Hinglish, English, multi-word, and suspected STT-mangled fillers."""
    if not words:
        return []

    lows = [w.word.strip(".,!?;:\"'()").lower() for w in words]
    fillers: List[FillerInstance] = []
    consumed: Set[int] = set()

    # 1. Multi-word phrase pass (longest match first)
    sorted_phrases = sorted(MULTI_WORD_FILLERS.items(), key=lambda kv: len(kv[0]), reverse=True)
    for i in range(len(lows)):
        if i in consumed:
            continue
        for phrase_tuple, category in sorted_phrases:
            span = len(phrase_tuple)
            if i + span <= len(lows) and tuple(lows[i : i + span]) == phrase_tuple:
                if any(j in consumed for j in range(i, i + span)):
                    continue
                for j in range(i, i + span):
                    consumed.add(j)
                reason = (
                    "Likely STT split of Hinglish filler 'matlab'"
                    if category == "swallowed_filler_suspected"
                    else f"Multi-word filler '{' '.join(phrase_tuple)}'"
                )
                fillers.append(
                    FillerInstance(
                        phrase=" ".join(w.word for w in words[i : i + span]),
                        category=category,
                        word_index=i,
                        start=words[i].start,
                        end=words[i + span - 1].end,
                        context=_context_window(words, i),
                        confidence=0.9,
                        reason=reason,
                    )
                )
                break

    # 2. Single-word & STT-mangled filler pass
    for i, low in enumerate(lows):
        if i in consumed or not low:
            continue
        w = words[i]
        prev_lang = words[i - 1].language if i > 0 else "en"
        next_lang = words[i + 1].language if i + 1 < len(words) else "en"

        if low in UNAMBIGUOUS_HINDI_FILLERS:
            fillers.append(
                FillerInstance(
                    phrase=w.word,
                    category="hindi_filler",
                    word_index=i,
                    start=w.start,
                    end=w.end,
                    context=_context_window(words, i),
                    confidence=0.95,
                    reason=f"Hinglish discourse filler '{w.word}'",
                )
            )
        elif low in UNAMBIGUOUS_ENGLISH_FILLERS:
            fillers.append(
                FillerInstance(
                    phrase=w.word,
                    category="english_filler",
                    word_index=i,
                    start=w.start,
                    end=w.end,
                    context=_context_window(words, i),
                    confidence=0.96,
                    reason=f"English hesitation filler '{w.word}'",
                )
            )
        elif low in CONTEXTUAL_FILLERS:
            is_f, reason, conf = _is_contextual_filler(low, i, words, lows)
            if is_f:
                cat = "hindi_filler" if low in {"matlab", "toh", "na"} else "english_filler"
                fillers.append(
                    FillerInstance(
                        phrase=w.word,
                        category=cat,
                        word_index=i,
                        start=w.start,
                        end=w.end,
                        context=_context_window(words, i),
                        confidence=conf,
                        reason=reason,
                    )
                )
        elif low in STT_MANGLED_FILLER_HINTS and (
            (prev_lang == "hi" or next_lang == "hi")
            and (w.confidence is not None and w.confidence < 0.72)
        ):
            likely = STT_MANGLED_FILLER_HINTS[low]
            fillers.append(
                FillerInstance(
                    phrase=w.word,
                    category="swallowed_filler_suspected",
                    word_index=i,
                    start=w.start,
                    end=w.end,
                    context=_context_window(words, i),
                    confidence=0.72,
                    reason=f"Low-confidence '{w.word}' near Hindi context — likely STT mishearing of '{likely}'",
                )
            )

    fillers.sort(key=lambda f: f.word_index)
    return fillers
