"""End-to-end Hinglish speech coaching analyzer integrating STT, acoustic features, fillers, pacing, and unclear words."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from hinglish_coach import STTResult, WordTiming
from hinglish_coach.benchmark.engines import pick_auto_engine, transcribe_with_engine
from hinglish_coach.coach.audio_features import (
    align_tokens_to_speech_segments,
    detect_pauses,
    extract_wav_features,
    word_local_acoustic_stats,
)
from hinglish_coach.coach.fillers import detect_fillers
from hinglish_coach.coach.pacing import analyze_pacing
from hinglish_coach.coach.unclear import detect_unclear_words
from hinglish_coach.linguistics import tag_hinglish_tokens, tokenize


def _build_coaching_tips(
    pacing: Dict[str, Any],
    filler_summary: Dict[str, Any],
    unclear_words: List[Dict[str, Any]],
    stt_mode: str,
    has_audio: bool,
    has_words: bool,
    acoustic: Optional[Dict[str, Any]],
) -> List[Dict[str, str]]:
    tips: List[Dict[str, str]] = []

    if has_audio and not has_words:
        dur = float((acoustic or {}).get("duration_sec", 0.0))
        syl = float((acoustic or {}).get("acoustic_syllables_per_sec", 0.0))
        p_cnt = int(pacing.get("pause_count", 0))
        hes_cnt = int(pacing.get("hesitations_count", 0))
        tips.append(
            {
                "area": "Acoustic Recording Measured",
                "priority": "info",
                "message": (
                    f"Captured {dur:.1f}s of audio ({p_cnt} pauses, {hes_cnt} hesitations, ~{syl:.1f} acoustic syllables/sec). "
                    "Type what you said or configure Faster-Whisper / an API key in Engines for word-level filler and clarity coaching."
                ),
            }
        )
        if syl >= 5.2:
            tips.append(
                {
                    "area": "Pacing",
                    "priority": "medium",
                    "message": f"Acoustic syllable pulse rate is brisk (~{syl:.1f} syl/sec). Slowing slightly across clause boundaries improves clarity.",
                }
            )
        return tips

    if has_audio:
        pace_band = pacing.get("pace_band")
        art_wpm = float(pacing.get("articulation_wpm", 0.0))
        if pace_band == "rushed":
            tips.append(
                {
                    "area": "Pacing",
                    "priority": "high",
                    "message": f"Your articulation speed is {art_wpm} WPM (rushed). Target 125–155 WPM, especially across Hindi-to-English transitions.",
                }
            )
        elif pace_band == "slightly_fast":
            tips.append(
                {
                    "area": "Pacing",
                    "priority": "medium",
                    "message": f"Slightly brisk articulation at {art_wpm} WPM. Inserting brief 300ms breath pauses between clauses will boost clarity.",
                }
            )
        elif pace_band == "too_slow":
            tips.append(
                {
                    "area": "Pacing",
                    "priority": "medium",
                    "message": f"Your speaking pace is slow ({art_wpm} WPM) with frequent gaps. Try linking short Hinglish phrases more fluidly.",
                }
            )
        else:
            tips.append(
                {
                    "area": "Pacing",
                    "priority": "good",
                    "message": f"Well-balanced articulation pace at {art_wpm} WPM.",
                }
            )
    else:
        tips.append(
            {
                "area": "Pacing",
                "priority": "info",
                "message": "Text-only analysis: record or upload audio to measure true WPM, pauses, and volume drops.",
            }
        )

    filler_pct = float(filler_summary.get("filler_percentage", 0.0))
    if filler_pct >= 12.0:
        top = ", ".join(filler_summary.get("top_fillers", [])[:3]) or "fillers"
        tips.append(
            {
                "area": "Fillers",
                "priority": "high",
                "message": f"High filler density ({filler_pct:.1f}% of words, led by {top}). Replace clause-opening 'toh/matlab/basically' with a silent 0.3s pause.",
            }
        )
    elif filler_pct >= 6.0:
        tips.append(
            {
                "area": "Fillers",
                "priority": "medium",
                "message": f"Moderate filler usage ({filler_pct:.1f}%). Watch for tag fillers like 'na' or 'yaar' at the end of English points.",
            }
        )
    else:
        tips.append(
            {
                "area": "Fillers",
                "priority": "good",
                "message": f"Low filler density ({filler_pct:.1f}%). Clean transitions overall.",
            }
        )

    pauses_before_switch = int(pacing.get("pauses_before_switch", 0))
    if pauses_before_switch >= 2:
        tips.append(
            {
                "area": "Code-Switch Fluency",
                "priority": "medium",
                "message": f"Detected {pauses_before_switch} noticeable hesitations right before switching Hindi↔English. Practice keeping one anchor clause per language.",
            }
        )

    if unclear_words:
        switch_unclear = sum(1 for u in unclear_words if u.get("at_switch_point"))
        tips.append(
            {
                "area": "Word Clarity & STT Robustness",
                "priority": "high" if len(unclear_words) >= 3 else "medium",
                "message": (
                    f"Flagged {len(unclear_words)} unclear/vulnerable words ({switch_unclear} at code-switch points). "
                    "Standard English-biased STT often drops or Anglicizes Hindi words at switches—avoid trailing off on final syllables."
                ),
            }
        )

    cmi = float(pacing.get("cmi", {}).get("cmi", 0.0))
    if cmi >= 25.0:
        tips.append(
            {
                "area": "STT Failure Calibration",
                "priority": "info",
                "message": (
                    f"Code-Mixing Index is {cmi:.1f}%. Based on our STT benchmark, English-prior ASR drops ~30–50% of Hinglish fillers "
                    f"(mode: {stt_mode}); filler & switch diagnostics are calibrated accordingly."
                ),
            }
        )

    return tips


def analyze_speech(
    audio_path: Optional[str] = None,
    transcript: Optional[str] = None,
    engine: Optional[str] = None,
    model: Optional[str] = None,
    api_keys: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Analyze Hinglish speech from an audio file, a transcript, or both.
    """
    if not audio_path and not transcript:
        raise ValueError("Provide at least audio_path or transcript.")

    acoustic: Optional[Dict[str, Any]] = None
    has_acoustic = False
    if audio_path:
        try:
            acoustic = extract_wav_features(audio_path)
            has_acoustic = float(acoustic.get("duration_sec", 0.0)) > 0.0
        except Exception as exc:
            acoustic = {
                "error": str(exc),
                "duration_sec": 0.0,
                "frames": [],
                "speech_segments": [],
                "silence_segments": [],
            }

    selected_engine = engine
    if selected_engine in (None, "", "auto") and audio_path and not (transcript and transcript.strip()):
        selected_engine = pick_auto_engine(api_keys)

    stt_result: Optional[STTResult] = None
    if selected_engine and audio_path and selected_engine not in {"manual", "auto"}:
        stt_result = transcribe_with_engine(
            engine=selected_engine,
            audio_path=audio_path,
            model=model,
            api_keys=api_keys,
            reference_for_sim=transcript,
        )

    valid_stt_words = bool(
        stt_result
        and stt_result.words
        and any(w.end > w.start for w in stt_result.words)
    )

    if stt_result and valid_stt_words:
        words = stt_result.words
        final_transcript = stt_result.transcript
        duration_sec = max(
            stt_result.duration_sec,
            float(acoustic.get("duration_sec", 0.0)) if acoustic else 0.0,
            words[-1].end,
        )
        stt_mode = stt_result.mode
    else:
        final_transcript = (stt_result.transcript if stt_result else transcript) or ""
        tokens = tokenize(final_transcript)
        words = align_tokens_to_speech_segments(tokens, acoustic)
        tagged = tag_hinglish_tokens([w.word for w in words])
        for w, t in zip(words, tagged):
            w.language = str(t["language"])
            w.is_switch_point = bool(t["is_switch_point"])
        duration_sec = max(
            float(acoustic.get("duration_sec", 0.0)) if acoustic else 0.0,
            words[-1].end if words else 0.0,
        )
        stt_mode = stt_result.mode if stt_result else ("acoustic_only" if not words and has_acoustic else "transcript_aligned")

    word_acoustics = word_local_acoustic_stats(words, acoustic or {})
    pauses = detect_pauses(words, acoustic)
    fillers = detect_fillers(words)
    pacing = analyze_pacing(words, pauses, duration_sec)
    if not words and has_acoustic and acoustic:
        speech_segs = acoustic.get("speech_segments", [])
        speech_sec = sum(max(0.0, e - s) for s, e in speech_segs)
        total_pause = sum(p.duration for p in pauses)
        pacing["duration_sec"] = round(duration_sec, 2)
        pacing["speaking_sec"] = round(speech_sec, 2)
        pacing["total_pause_sec"] = round(total_pause, 2)
        pacing["silence_ratio"] = round(total_pause / max(0.1, duration_sec), 3)
        pacing["hesitations_count"] = sum(1 for p in pauses if p.kind in {"hesitation", "long_stall"})
        pacing["syllables_per_sec"] = float(acoustic.get("acoustic_syllables_per_sec", 0.0))
        pacing["pace_band"] = "acoustic_only"
    elif not has_acoustic:
        pacing["pace_band"] = "text_only_unmeasured"

    pacing["pacing_measured"] = bool(has_acoustic)
    unclear = detect_unclear_words(words, word_acoustics)

    filler_word_indices = {f.word_index for f in fillers}
    unclear_by_idx = {u.word_index: u for u in unclear}

    annotated_words: List[Dict[str, Any]] = []
    for idx, w in enumerate(words):
        ac = word_acoustics[idx] if idx < len(word_acoustics) else {}
        u = unclear_by_idx.get(idx)
        annotated_words.append(
            {
                "index": idx,
                "word": w.word,
                "start": w.start,
                "end": w.end,
                "language": w.language,
                "is_switch_point": w.is_switch_point,
                "confidence": w.confidence,
                "energy_db": ac.get("energy_db"),
                "is_filler": idx in filler_word_indices,
                "unclear": u.to_dict() if u else None,
            }
        )

    counts_by_cat: Dict[str, int] = {}
    phrase_counts: Dict[str, int] = {}
    for f in fillers:
        counts_by_cat[f.category] = counts_by_cat.get(f.category, 0) + 1
        key = f.phrase.lower()
        phrase_counts[key] = phrase_counts.get(key, 0) + 1
    top_fillers = [k for k, _ in sorted(phrase_counts.items(), key=lambda kv: -kv[1])]

    n_words = len(words)
    filler_pct = round((len(fillers) / n_words) * 100.0, 1) if n_words else 0.0
    fillers_per_min = round((len(fillers) / max(0.1, duration_sec)) * 60.0, 1) if n_words else 0.0

    filler_summary = {
        "total_fillers": len(fillers),
        "filler_percentage": filler_pct,
        "fillers_per_min": fillers_per_min,
        "by_category": counts_by_cat,
        "top_fillers": top_fillers,
        "instances": [f.to_dict() for f in fillers],
    }

    if n_words == 0:
        overall_score: Optional[int] = None
        clarity_score: Optional[int] = None
        pace_score: Optional[int] = None
        filler_score: Optional[int] = None
    else:
        filler_score = max(0, min(100, round(100 - filler_pct * 3.8)))
        if has_acoustic:
            art_wpm = float(pacing["articulation_wpm"])
            if 120 <= art_wpm <= 155:
                pace_score = 96
            else:
                dist = min(abs(art_wpm - 120), abs(art_wpm - 155))
                pace_score = max(35, min(95, round(95 - dist * 0.9 - pacing["hesitations_count"] * 4)))
            unclear_ratio = len(unclear) / n_words
            clarity_score = max(25, min(100, round(100 - unclear_ratio * 180)))
            overall_score = round(0.35 * clarity_score + 0.35 * pace_score + 0.30 * filler_score)
        else:
            pace_score = None
            clarity_score = None
            overall_score = filler_score

    unclear_dicts = [u.to_dict() for u in unclear]
    tips = _build_coaching_tips(
        pacing,
        filler_summary,
        unclear_dicts,
        stt_mode,
        has_audio=has_acoustic,
        has_words=n_words > 0,
        acoustic=acoustic,
    )

    raw_frames = (acoustic or {}).get("frames", [])
    stride = max(1, len(raw_frames) // 160) if raw_frames else 1
    energy_contour = [{"t": f["t"], "db": f["db"]} for f in raw_frames[::stride]]

    return {
        "transcript": final_transcript,
        "stt_engine": stt_result.engine if stt_result else ("acoustic_vad_only" if n_words == 0 else "manual_or_aligned"),
        "stt_model": stt_result.model if stt_result else "acoustic_vad_aligner",
        "stt_mode": stt_mode,
        "scores": {
            "overall": overall_score,
            "clarity": clarity_score,
            "pacing": pace_score,
            "filler_control": filler_score,
        },
        "pacing": pacing,
        "fillers": filler_summary,
        "pauses": [p.to_dict() for p in pauses],
        "unclear_words": unclear_dicts,
        "annotated_words": annotated_words,
        "acoustic": {
            "duration_sec": (acoustic or {}).get("duration_sec", duration_sec),
            "noise_floor_db": (acoustic or {}).get("noise_floor_db"),
            "speech_median_db": (acoustic or {}).get("speech_median_db"),
            "acoustic_syllables_per_sec": (acoustic or {}).get("acoustic_syllables_per_sec"),
            "energy_contour": energy_contour,
            "error": (acoustic or {}).get("error"),
        },
        "coaching_tips": tips,
    }
