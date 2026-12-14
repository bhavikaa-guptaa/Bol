"""Code-switched WER, Switch-Point Error Rate, and STT Failure Taxonomy."""

from __future__ import annotations

import difflib
from typing import Dict, List, Optional, Tuple

from hinglish_coach import TokenAlignment, UtteranceEval
from hinglish_coach.linguistics import (
    ENGLISH_FILLERS,
    HINDI_FILLERS,
    has_devanagari,
    normalize_tokens,
    tag_hinglish_tokens,
    transliterate_devanagari_word,
)

# Known Anglicization patterns where English-biased ASR maps Hindi words to English lookalikes
ANGLICIZATION_HINTS: Dict[str, Tuple[str, ...]] = {
    "toh": ("to", "though", "toe", "two", "the"),
    "na": ("no", "now", "nah", "not", "know"),
    "haan": ("huh", "on", "ha", "hand", "and", "hun"),
    "yaar": ("your", "year", "yard", "jar", "you"),
    "matlab": ("mat", "lab", "matlab", "mad", "love"),
    "kal": ("call", "car", "kill", "cul"),
    "bhai": ("by", "buy", "bye", "pie"),
    "acha": ("archer", "actually", "etch", "ah"),
    "dekho": ("deco", "day", "echo", "take"),
    "samjhe": ("some", "jay", "say"),
    "woh": ("whoa", "war", "wow", "woah", "go"),
    "yeh": ("yeah", "yes", "yay"),
    "mein": ("main", "men", "may", "man", "in"),
    "hai": ("hi", "high", "hey", "have"),
    "nahi": ("nigh", "knee", "nine", "no"),
    "kar": ("car", "care", "cur"),
    "kyunki": ("kooky", "queue", "key"),
    "thoda": ("soda", "though", "toad", "total"),
    "zyada": ("jada", "yada", "other"),
    "ekdum": ("eggdum", "dumb", "act"),
    "lekin": ("leaking", "looking", "lake", "like"),
}


def _edit_ops(ref: List[str], hyp: List[str]) -> List[Tuple[str, Optional[str], Optional[str], Optional[int]]]:
    """
    Compute minimum-edit-distance word alignment between ref and hyp.
    Returns list of (op, ref_word, hyp_word, ref_idx).
    """
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back: List[List[str]] = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "ins"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = "equal"
            else:
                choices = [
                    (dp[i - 1][j - 1] + 1, "sub"),
                    (dp[i - 1][j] + 1, "del"),
                    (dp[i][j - 1] + 1, "ins"),
                ]
                dp[i][j], back[i][j] = min(choices, key=lambda x: x[0])

    ops: List[Tuple[str, Optional[str], Optional[str], Optional[int]]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = back[i][j]
        if move == "equal":
            ops.append(("equal", ref[i - 1], hyp[j - 1], i - 1))
            i -= 1
            j -= 1
        elif move == "sub":
            ops.append(("sub", ref[i - 1], hyp[j - 1], i - 1))
            i -= 1
            j -= 1
        elif move == "del":
            ops.append(("del", ref[i - 1], None, i - 1))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1], i - 1 if i > 0 else 0))
            j -= 1

    ops.reverse()
    return ops


def _char_error_rate(ref_text: str, hyp_text: str) -> float:
    ref_chars = list(ref_text.strip().lower())
    hyp_chars = list(hyp_text.strip().lower())
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    n, m = len(ref_chars), len(hyp_chars)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            if ref_chars[i - 1] == hyp_chars[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return round(dp[m] / max(1, n), 4)


def _classify_failure(
    op: str,
    ref_word: Optional[str],
    hyp_word: Optional[str],
    ref_lang: str,
    at_switch: bool,
) -> Tuple[Optional[str], str]:
    """Categorize an STT error into Hinglish-specific failure modes."""
    if op == "equal":
        return None, ""

    if hyp_word and has_devanagari(hyp_word) and ref_word and not has_devanagari(ref_word):
        translit = transliterate_devanagari_word(hyp_word)
        if translit == ref_word.lower():
            return "script_drift", f"Transcribed Romanized Hindi '{ref_word}' in Devanagari '{hyp_word}'."
        return "script_drift", f"Script switched to Devanagari '{hyp_word}' for '{ref_word}'."

    if op == "del" and ref_word:
        low = ref_word.lower()
        if low in HINDI_FILLERS or low in ENGLISH_FILLERS:
            return "filler_deletion", f"STT fluency smoothing swallowed filler '{ref_word}'."
        if at_switch:
            return "switch_boundary_error", f"Dropped '{ref_word}' at language switch boundary."
        return "word_deletion", f"Dropped '{ref_word}'."

    if op == "sub" and ref_word and hyp_word:
        ref_low = ref_word.lower()
        hyp_low = hyp_word.lower()
        if ref_lang in {"hi", "mixed"}:
            if hyp_low in ANGLICIZATION_HINTS.get(ref_low, ()):
                return "anglicized_mishearing", f"Hindi word '{ref_word}' Anglicized to '{hyp_word}'."
            # Also check high phonetic similarity to an unrelated English word
            sim = difflib.SequenceMatcher(None, ref_low, hyp_low).ratio()
            if sim >= 0.45 and hyp_low.isascii():
                return "anglicized_mishearing", f"Hindi token '{ref_word}' mapped to English-prior '{hyp_word}'."
        if at_switch:
            return "switch_boundary_error", f"Misrecognized '{ref_word}' as '{hyp_word}' across switch point."
        return "lexical_substitution", f"Substituted '{ref_word}' -> '{hyp_word}'."

    if op == "ins" and hyp_word:
        if at_switch:
            return "switch_boundary_error", f"Inserted/split token '{hyp_word}' near switch boundary."
        return "hallucinated_insertion", f"Inserted extra token '{hyp_word}'."

    return "other_error", ""


def evaluate_utterance(
    utterance_id: str,
    engine: str,
    model: str,
    reference: str,
    hypothesis: str,
    token_languages: Optional[List[str]] = None,
    mode: str = "live",
) -> UtteranceEval:
    """
    Evaluate STT hypothesis against Hinglish reference transcript.
    Computes strict WER, transliteration-normalized WER, switch-point WER,
    per-language WER, filler retention, and categorized failure taxonomy.
    """
    ref_tokens = normalize_tokens(reference, transliterate=False)
    hyp_tokens = normalize_tokens(hypothesis, transliterate=False)

    ref_norm = normalize_tokens(reference, transliterate=True)
    hyp_norm = normalize_tokens(hypothesis, transliterate=True)

    tagged = tag_hinglish_tokens(ref_tokens)
    if token_languages and len(token_languages) == len(ref_tokens):
        for idx, lang in enumerate(token_languages):
            tagged[idx]["language"] = lang
            tagged[idx]["is_switch_point"] = (
                idx > 0 and token_languages[idx] != token_languages[idx - 1]
            ) or lang == "mixed"

    strict_ops = _edit_ops(ref_tokens, hyp_tokens)
    norm_ops = _edit_ops(ref_norm, hyp_norm)

    strict_errs = sum(1 for op, _, _, _ in strict_ops if op != "equal")
    norm_errs = sum(1 for op, _, _, _ in norm_ops if op != "equal")
    n_ref = max(1, len(ref_tokens))

    wer = round(strict_errs / n_ref, 4)
    normalized_wer = round(norm_errs / max(1, len(ref_norm)), 4)
    cer = _char_error_rate(reference, hypothesis)

    alignments: List[TokenAlignment] = []
    failure_counts: Dict[str, int] = {}

    switch_ref_count = 0
    switch_err_count = 0
    mono_ref_count = 0
    mono_err_count = 0

    lang_ref_counts: Dict[str, int] = {"en": 0, "hi": 0}
    lang_err_counts: Dict[str, int] = {"en": 0, "hi": 0}

    filler_ref_count = 0
    filler_retained_count = 0

    for op, r_tok, h_tok, r_idx in strict_ops:
        idx = r_idx if (r_idx is not None and 0 <= r_idx < len(tagged)) else None
        ref_lang = str(tagged[idx]["language"]) if idx is not None else "unknown"
        at_switch = bool(tagged[idx]["is_switch_point"]) if idx is not None else False
        # Also mark token immediately preceding a switch as switch-adjacent
        if idx is not None and idx + 1 < len(tagged) and tagged[idx + 1]["is_switch_point"]:
            at_switch = True

        category, notes = _classify_failure(op, r_tok, h_tok, ref_lang, at_switch)
        if category:
            failure_counts[category] = failure_counts.get(category, 0) + 1

        if op != "ins" and r_tok is not None:
            if at_switch:
                switch_ref_count += 1
                if op != "equal":
                    switch_err_count += 1
            else:
                mono_ref_count += 1
                if op != "equal":
                    mono_err_count += 1

            bucket = "hi" if ref_lang in {"hi", "mixed"} else "en"
            lang_ref_counts[bucket] += 1
            if op != "equal":
                lang_err_counts[bucket] += 1

            if r_tok in HINDI_FILLERS or r_tok in ENGLISH_FILLERS:
                filler_ref_count += 1
                if op == "equal":
                    filler_retained_count += 1
        elif op == "ins":
            if at_switch:
                switch_err_count += 1
            else:
                mono_err_count += 1

        alignments.append(
            TokenAlignment(
                op=op,
                ref_word=r_tok,
                hyp_word=h_tok,
                ref_lang=ref_lang,
                at_switch_point=at_switch,
                failure_category=category,
                notes=notes,
            )
        )

    switch_wer = round(switch_err_count / max(1, switch_ref_count), 4) if switch_ref_count else 0.0
    mono_wer = round(mono_err_count / max(1, mono_ref_count), 4) if mono_ref_count else 0.0
    filler_retention = (
        round(filler_retained_count / filler_ref_count, 4) if filler_ref_count else 1.0
    )

    per_lang_wer = {
        lang: round(lang_err_counts[lang] / max(1, lang_ref_counts[lang]), 4)
        if lang_ref_counts[lang]
        else 0.0
        for lang in ("en", "hi")
    }

    return UtteranceEval(
        utterance_id=utterance_id,
        engine=engine,
        model=model,
        reference=reference,
        hypothesis=hypothesis,
        wer=wer,
        normalized_wer=normalized_wer,
        cer=cer,
        switch_point_wer=switch_wer,
        monolingual_wer=mono_wer,
        filler_retention_rate=filler_retention,
        per_language_wer=per_lang_wer,
        failure_counts=failure_counts,
        alignments=alignments,
        mode=mode,
    )


def aggregate_evaluations(evals: List[UtteranceEval]) -> Dict[str, object]:
    """Aggregate benchmark metrics across utterances grouped by engine."""
    grouped: Dict[str, List[UtteranceEval]] = {}
    for ev in evals:
        key = f"{ev.engine}:{ev.model}"
        grouped.setdefault(key, []).append(ev)

    summaries: List[Dict[str, object]] = []
    for key, items in grouped.items():
        n = len(items)
        failure_totals: Dict[str, int] = {}
        for item in items:
            for k, v in item.failure_counts.items():
                failure_totals[k] = failure_totals.get(k, 0) + v

        avg = lambda vals: round(sum(vals) / max(1, len(vals)), 4)
        summaries.append(
            {
                "engine_key": key,
                "engine": items[0].engine,
                "model": items[0].model,
                "mode": items[0].mode,
                "utterance_count": n,
                "avg_wer": avg([x.wer for x in items]),
                "avg_normalized_wer": avg([x.normalized_wer for x in items]),
                "avg_cer": avg([x.cer for x in items]),
                "avg_switch_point_wer": avg([x.switch_point_wer for x in items]),
                "avg_monolingual_wer": avg([x.monolingual_wer for x in items]),
                "avg_en_wer": avg([x.per_language_wer.get("en", 0.0) for x in items]),
                "avg_hi_wer": avg([x.per_language_wer.get("hi", 0.0) for x in items]),
                "avg_filler_retention": avg([x.filler_retention_rate for x in items]),
                "failure_totals": failure_totals,
            }
        )

    summaries.sort(key=lambda s: float(s["avg_wer"]))  # type: ignore[arg-type]
    return {"engine_summaries": summaries, "total_evaluations": len(evals)}
