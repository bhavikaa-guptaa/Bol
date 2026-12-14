"""Pure-Python WAV acoustic feature extraction, VAD pause detection, and word-energy alignment."""

from __future__ import annotations

import math
import os
import shutil
import statistics
import struct
import subprocess
import tempfile
import wave
from typing import Any, Dict, List, Optional, Tuple

from hinglish_coach import PauseEvent, WordTiming


def _convert_to_pcm_wav(audio_path: str) -> Optional[str]:
    """
    Convert non-PCM or compressed audio (.m4a, .mp3, .aac, etc.) to 16kHz mono 16-bit PCM WAV
    using macOS built-in `afconvert` or `ffmpeg` when available. Returns temp path or None.
    """
    fd, out_wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)

    afconvert = shutil.which("afconvert") or ("/usr/bin/afconvert" if os.path.exists("/usr/bin/afconvert") else None)
    if afconvert:
        try:
            proc = subprocess.run(
                [afconvert, "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", audio_path, out_wav],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0 and os.path.getsize(out_wav) > 44:
                return out_wav
        except Exception:
            pass

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        try:
            proc = subprocess.run(
                [ffmpeg, "-y", "-i", audio_path, "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", out_wav],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0 and os.path.getsize(out_wav) > 44:
                return out_wav
        except Exception:
            pass

    if os.path.exists(out_wav):
        os.remove(out_wav)
    return None


def read_wav_mono(audio_path: str) -> Tuple[int, List[float]]:
    """
    Read a PCM WAV file (8/16/32-bit int), falling back to afconvert/ffmpeg for other audio formats.
    Returns (sample_rate, normalized_mono_samples [-1, 1]).
    """
    temp_wav: Optional[str] = None
    target_path = audio_path
    try:
        try:
            with wave.open(target_path, "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
        except wave.Error:
            temp_wav = _convert_to_pcm_wav(audio_path)
            if not temp_wav:
                raise ValueError(
                    "Unsupported audio encoding for offline acoustic analysis. "
                    "Use PCM WAV or a browser-recorded/decoded audio file."
                )
            with wave.open(temp_wav, "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
    finally:
        if temp_wav and os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except OSError:
                pass

    if n_frames == 0:
        return framerate, []

    if sampwidth == 2:
        total = n_frames * n_channels
        ints = struct.unpack(f"<{total}h", raw[: total * 2])
        scale = 32768.0
    elif sampwidth == 1:
        ints = [b - 128 for b in raw[: n_frames * n_channels]]
        scale = 128.0
    elif sampwidth == 4:
        total = n_frames * n_channels
        ints = struct.unpack(f"<{total}i", raw[: total * 4])
        scale = 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels == 1:
        mono = [s / scale for s in ints]
    else:
        mono = [
            sum(ints[i + c] for c in range(n_channels)) / (n_channels * scale)
            for i in range(0, len(ints), n_channels)
        ]
    return framerate, mono


def extract_frame_features(
    samples: List[float],
    sample_rate: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> Dict[str, Any]:
    """Compute frame-level RMS energy (dBFS), ZCR, adaptive noise floor, VAD segments, and syllable pulses."""
    if not samples or sample_rate <= 0:
        return {
            "duration_sec": 0.0,
            "frames": [],
            "noise_floor_db": -60.0,
            "speech_median_db": -30.0,
            "vad_threshold_db": -45.0,
            "speech_segments": [],
            "silence_segments": [],
            "acoustic_syllables_per_sec": 0.0,
        }

    frame_len = max(1, int(sample_rate * frame_ms / 1000.0))
    hop_len = max(1, int(sample_rate * hop_ms / 1000.0))
    duration_sec = round(len(samples) / sample_rate, 3)

    frames: List[Dict[str, float]] = []
    db_values: List[float] = []

    for start in range(0, max(1, len(samples) - frame_len + 1), hop_len):
        chunk = samples[start : start + frame_len]
        if not chunk:
            continue
        rms = math.sqrt(sum(x * x for x in chunk) / len(chunk))
        db = 20.0 * math.log10(max(rms, 1e-6))
        zcr = sum(
            1 for i in range(1, len(chunk)) if (chunk[i - 1] >= 0) != (chunk[i] >= 0)
        ) / max(1, len(chunk) - 1)
        t_mid = (start + frame_len * 0.5) / sample_rate
        frames.append({"t": round(t_mid, 3), "db": round(db, 2), "zcr": round(zcr, 4)})
        db_values.append(db)

    sorted_db = sorted(db_values)
    p15 = sorted_db[max(0, int(0.15 * (len(sorted_db) - 1)))]
    p75 = sorted_db[max(0, int(0.75 * (len(sorted_db) - 1)))]
    vad_thresh = max(-52.0, min(p15 + max(6.0, (p75 - p15) * 0.35), p75 - 4.0))

    raw_active = [f["db"] >= vad_thresh for f in frames]
    smoothed = list(raw_active)
    hangover_frames = max(1, int(80.0 / hop_ms))
    hang = 0
    for i, act in enumerate(raw_active):
        if act:
            hang = hangover_frames
            smoothed[i] = True
        elif hang > 0:
            smoothed[i] = True
            hang -= 1

    speech_segments: List[Tuple[float, float]] = []
    silence_segments: List[Tuple[float, float]] = []
    step_sec = hop_ms / 1000.0

    cur_state = smoothed[0] if smoothed else False
    seg_start = 0.0
    for i, state in enumerate(smoothed):
        t = i * step_sec
        if state != cur_state:
            if t - seg_start >= 0.08:
                (speech_segments if cur_state else silence_segments).append(
                    (round(seg_start, 3), round(t, 3))
                )
            cur_state = state
            seg_start = t
    if duration_sec - seg_start >= 0.05:
        (speech_segments if cur_state else silence_segments).append(
            (round(seg_start, 3), round(duration_sec, 3))
        )

    speech_dbs = [f["db"] for f, act in zip(frames, smoothed) if act]
    speech_median = round(statistics.median(speech_dbs), 2) if speech_dbs else round(p75, 2)

    # Estimate acoustic syllable nuclei via local energy peaks inside active speech frames
    syllable_peaks = 0
    last_peak_t = -1.0
    min_peak_gap = 0.11  # max ~9 syllables/sec
    for i in range(1, len(frames) - 1):
        if not smoothed[i]:
            continue
        db_c = frames[i]["db"]
        if db_c >= frames[i - 1]["db"] and db_c > frames[i + 1]["db"]:
            local_min = min(f["db"] for f in frames[max(0, i - 5) : min(len(frames), i + 6)])
            if db_c - local_min >= 3.0 and (frames[i]["t"] - last_peak_t) >= min_peak_gap:
                syllable_peaks += 1
                last_peak_t = frames[i]["t"]

    total_speech_sec = sum(max(0.0, e - s) for s, e in speech_segments)
    acoustic_syl_rate = round(syllable_peaks / total_speech_sec, 2) if total_speech_sec > 0.2 else 0.0

    return {
        "duration_sec": duration_sec,
        "frames": frames,
        "noise_floor_db": round(p15, 2),
        "speech_median_db": speech_median,
        "vad_threshold_db": round(vad_thresh, 2),
        "speech_segments": speech_segments,
        "silence_segments": silence_segments,
        "acoustic_syllables_per_sec": acoustic_syl_rate,
    }


def extract_wav_features(audio_path: str) -> Dict[str, Any]:
    """Read audio file and extract acoustic VAD/energy features."""
    sr, samples = read_wav_mono(audio_path)
    return extract_frame_features(samples, sr)


def word_local_acoustic_stats(
    words: List[WordTiming],
    acoustic: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Attach local energy (dB), relative drop from speaker median, and ZCR to each timed word."""
    frames = acoustic.get("frames", [])
    speech_median = float(acoustic.get("speech_median_db", -25.0))
    results: List[Dict[str, Any]] = []

    for w in words:
        if not frames:
            results.append({"energy_db": None, "drop_db": 0.0, "zcr": None})
            continue
        in_win = [f for f in frames if w.start - 0.02 <= f["t"] <= w.end + 0.02]
        if not in_win:
            nearest = min(frames, key=lambda f: abs(f["t"] - (w.start + w.end) * 0.5))
            in_win = [nearest]
        avg_db = sum(f["db"] for f in in_win) / len(in_win)
        avg_zcr = sum(f["zcr"] for f in in_win) / len(in_win)
        results.append(
            {
                "energy_db": round(avg_db, 2),
                "drop_db": round(speech_median - avg_db, 2),
                "zcr": round(avg_zcr, 4),
            }
        )
    return results


def align_tokens_to_speech_segments(
    tokens: List[str],
    acoustic: Optional[Dict[str, Any]],
    fallback_wpm: float = 135.0,
) -> List[WordTiming]:
    """
    Distribute transcript tokens cleanly inside detected VAD speech segments without
    straddling silence gaps or piling tokens at the end.
    """
    if not tokens:
        return []

    raw_segments: List[Tuple[float, float]] = (
        acoustic.get("speech_segments", []) if acoustic else []
    )
    segments = [(s, e) for s, e in raw_segments if e - s >= 0.06]
    if not segments:
        sec_per_word = 60.0 / max(60.0, fallback_wpm)
        return [
            WordTiming(
                word=tok,
                start=round(i * sec_per_word, 3),
                end=round((i + 0.85) * sec_per_word, 3),
                confidence=None,
            )
            for i, tok in enumerate(tokens)
        ]

    # Allocate each token to a segment proportionally to segment duration so words never span silence gaps
    weights = [float(max(1, len(tok))) for tok in tokens]
    total_speech = sum(e - s for s, e in segments)
    seg_durations = [e - s for s, e in segments]

    # Partition tokens across segments by cumulative weight matching cumulative segment capacity
    seg_buckets: List[List[int]] = [[] for _ in segments]
    total_w = sum(weights)
    cum_w = 0.0
    seg_idx = 0
    cum_seg_cap = (seg_durations[0] / total_speech) * total_w

    for tok_idx, w in enumerate(weights):
        mid_w = cum_w + w * 0.5
        while seg_idx + 1 < len(segments) and mid_w > cum_seg_cap:
            seg_idx += 1
            cum_seg_cap += (seg_durations[seg_idx] / total_speech) * total_w
        seg_buckets[seg_idx].append(tok_idx)
        cum_w += w

    # Ensure non-empty speech segments don't leave overflowed tokens empty if weights were skewed
    words: List[Optional[WordTiming]] = [None] * len(tokens)
    for s_i, bucket in enumerate(seg_buckets):
        if not bucket:
            continue
        s_start, s_end = segments[s_i]
        seg_span = max(0.06, s_end - s_start)
        bucket_w = sum(weights[ti] for ti in bucket)
        cursor = s_start
        for ti in bucket:
            dur = seg_span * (weights[ti] / bucket_w)
            w_end = min(s_end, cursor + dur)
            words[ti] = WordTiming(
                word=tokens[ti],
                start=round(cursor, 3),
                end=round(max(cursor + 0.03, w_end), 3),
                confidence=None,
            )
            cursor = w_end

    return [w for w in words if w is not None]


def detect_pauses(
    words: List[WordTiming],
    acoustic: Optional[Dict[str, Any]] = None,
    min_pause_sec: float = 0.28,
) -> List[PauseEvent]:
    """Detect pauses from inter-word gaps and acoustic silence segments."""
    pauses: List[PauseEvent] = []

    def classify_kind(dur: float) -> str:
        if dur < 0.55:
            return "micro"
        if dur < 0.95:
            return "natural"
        if dur < 1.8:
            return "hesitation"
        return "long_stall"

    if len(words) >= 2:
        for i in range(1, len(words)):
            gap = words[i].start - words[i - 1].end
            if gap >= min_pause_sec:
                pauses.append(
                    PauseEvent(
                        start=round(words[i - 1].end, 3),
                        end=round(words[i].start, 3),
                        duration=round(gap, 3),
                        kind=classify_kind(gap),
                        before_switch=words[i].is_switch_point,
                        following_word=words[i].word,
                    )
                )
    elif acoustic:
        for s, e in acoustic.get("silence_segments", []):
            dur = e - s
            if dur >= min_pause_sec and s > 0.05:
                pauses.append(
                    PauseEvent(
                        start=s,
                        end=e,
                        duration=round(dur, 3),
                        kind=classify_kind(dur),
                    )
                )
    return pauses
