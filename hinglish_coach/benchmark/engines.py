"""Pluggable STT engine adapters for local open-source Whisper and cloud/LLM APIs."""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional

from hinglish_coach import STTResult, WordTiming
from hinglish_coach.linguistics import tag_hinglish_tokens, tokenize


def _package_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def list_engines(api_keys: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """Report available local and cloud STT engines and their readiness status."""
    keys = api_keys or {}
    openai_key = keys.get("openai") or os.environ.get("OPENAI_API_KEY", "")
    gemini_key = keys.get("gemini") or os.environ.get("GEMINI_API_KEY", "")
    deepgram_key = keys.get("deepgram") or os.environ.get("DEEPGRAM_API_KEY", "")
    fw_ready = _package_available("faster_whisper")

    return [
        {
            "id": "faster_whisper",
            "name": "Faster-Whisper (Local Open-Source)",
            "kind": "local",
            "default_model": "small",
            "ready": fw_ready,
            "status": "ready" if fw_ready else "install 'faster-whisper' to run locally",
            "supports_word_timestamps": True,
        },
        {
            "id": "openai_whisper",
            "name": "OpenAI Whisper API",
            "kind": "cloud",
            "default_model": "whisper-1",
            "ready": bool(openai_key),
            "status": "ready (API key configured)" if openai_key else "needs OPENAI_API_KEY",
            "supports_word_timestamps": True,
        },
        {
            "id": "gemini_stt",
            "name": "Google Gemini Multimodal STT",
            "kind": "cloud",
            "default_model": "gemini-2.5-flash",
            "ready": bool(gemini_key),
            "status": "ready (API key configured)" if gemini_key else "needs GEMINI_API_KEY",
            "supports_word_timestamps": True,
        },
        {
            "id": "deepgram",
            "name": "Deepgram Nova-2 (Multilingual)",
            "kind": "cloud",
            "default_model": "nova-2",
            "ready": bool(deepgram_key),
            "status": "ready (API key configured)" if deepgram_key else "needs DEEPGRAM_API_KEY",
            "supports_word_timestamps": True,
        },
        {
            "id": "simulated_profile",
            "name": "Offline Failure Profile (Benchmark Baseline)",
            "kind": "simulated",
            "default_model": "whisper-en-prior-profile",
            "ready": True,
            "status": "simulated offline baseline (no live audio decoding)",
            "supports_word_timestamps": True,
        },
    ]


def _guess_audio_mime(audio_path: str) -> str:
    ext = os.path.splitext(audio_path)[1].lower().lstrip(".") or "wav"
    return {
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "m4a": "audio/mp4",
        "mp4": "audio/mp4",
        "webm": "audio/webm",
        "ogg": "audio/ogg",
        "flac": "audio/flac",
    }.get(ext, f"audio/{ext}")


def _urlopen_json(req: urllib.request.Request, timeout: int = 60) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                err_obj = parsed.get("error")
                if isinstance(err_obj, dict):
                    detail = err_obj.get("message") or str(err_obj)
                else:
                    detail = str(err_obj or parsed.get("err_msg") or body[:240])
            else:
                detail = body[:240]
        except Exception:
            detail = str(exc)
        raise RuntimeError(f"STT API HTTP {exc.code}: {detail}") from exc


def pick_auto_engine(api_keys: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Return the first ready live STT engine ID if one is configured, else None."""
    statuses = {e["id"]: e for e in list_engines(api_keys)}
    for candidate in ("faster_whisper", "gemini_stt", "deepgram", "openai_whisper"):
        if statuses.get(candidate, {}).get("ready"):
            return candidate
    return None


def _encode_multipart(fields: Dict[str, str], files: Dict[str, tuple]) -> tuple[bytes, str]:
    boundary = f"----HinglishCoach{uuid.uuid4().hex}"
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(f"{value}\r\n".encode())
    for name, (filename, content, mime) in files.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode()
        )
        body.extend(f"Content-Type: {mime}\r\n\r\n".encode())
        body.extend(content)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def _enrich_word_tags(words: List[WordTiming]) -> List[WordTiming]:
    if not words:
        return words
    tagged = tag_hinglish_tokens([w.word for w in words])
    for w, t in zip(words, tagged):
        w.language = str(t["language"])
        w.is_switch_point = bool(t["is_switch_point"])
    return words


_WHISPER_MODEL_CACHE: Dict[str, Any] = {}


def transcribe_faster_whisper(
    audio_path: str,
    model_size: str = "small",
    language: Optional[str] = None,
) -> STTResult:
    """Transcribe audio locally using faster-whisper with word-level timestamps & probabilities."""
    if not _package_available("faster_whisper"):
        raise RuntimeError(
            "faster-whisper is not installed. Run `.venv/bin/pip install faster-whisper` to enable local open-source STT."
        )
    from faster_whisper import WhisperModel  # type: ignore

    t0 = time.perf_counter()
    model = _WHISPER_MODEL_CACHE.get(model_size)
    if model is None:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        _WHISPER_MODEL_CACHE[model_size] = model
    segments, info = model.transcribe(
        audio_path,
        language=language,
        word_timestamps=True,
        vad_filter=True,
    )
    words: List[WordTiming] = []
    texts: List[str] = []
    for seg in segments:
        texts.append(seg.text.strip())
        if getattr(seg, "words", None):
            for w in seg.words:
                words.append(
                    WordTiming(
                        word=w.word.strip(),
                        start=round(float(w.start), 3),
                        end=round(float(w.end), 3),
                        confidence=round(float(getattr(w, "probability", 0.0)), 3),
                    )
                )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    transcript = " ".join(t for t in texts if t).strip()
    return STTResult(
        engine="faster_whisper",
        model=model_size,
        transcript=transcript,
        words=_enrich_word_tags(words),
        duration_sec=round(float(getattr(info, "duration", 0.0)), 3),
        latency_ms=elapsed_ms,
        detected_language=getattr(info, "language", None),
        mode="live",
    )


def transcribe_openai_whisper(
    audio_path: str,
    api_key: str,
    model: str = "whisper-1",
    prompt: Optional[str] = None,
) -> STTResult:
    """Call OpenAI Audio Transcriptions API with word timestamps."""
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    filename = os.path.basename(audio_path)
    fields = {
        "model": model,
        "response_format": "verbose_json",
        "timestamp_granularities[]": "word",
    }
    if prompt:
        fields["prompt"] = prompt

    mime = _guess_audio_mime(audio_path)
    payload, content_type = _encode_multipart(
        fields, {"file": (filename, audio_bytes, mime)}
    )
    req = urllib.request.Request(
        "https://api.openai.com/v1/audio/transcriptions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": content_type,
        },
        method="POST",
    )
    t0 = time.perf_counter()
    data = _urlopen_json(req, timeout=60)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    words = [
        WordTiming(
            word=str(w.get("word", "")).strip(),
            start=round(float(w.get("start", 0.0)), 3),
            end=round(float(w.get("end", 0.0)), 3),
            confidence=None,
        )
        for w in data.get("words", [])
        if str(w.get("word", "")).strip()
    ]
    return STTResult(
        engine="openai_whisper",
        model=model,
        transcript=str(data.get("text", "")).strip(),
        words=_enrich_word_tags(words),
        duration_sec=round(float(data.get("duration", 0.0)), 3),
        latency_ms=elapsed_ms,
        detected_language=data.get("language"),
        mode="live",
    )


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def transcribe_gemini_stt(
    audio_path: str,
    api_key: str,
    model: str = "gemini-2.5-flash",
) -> STTResult:
    """Call Google Gemini generateContent REST API for verbatim Hinglish transcription."""
    with open(audio_path, "rb") as f:
        b64_audio = base64.b64encode(f.read()).decode("ascii")
    mime = _guess_audio_mime(audio_path)

    instruction = (
        "Transcribe this Hinglish (code-switched Hindi + English) speech verbatim. "
        "Do NOT omit fillers (um, uh, matlab, yaar, toh, na, haan, acha, like, basically). "
        "Keep Hindi words in Roman script. Return strict JSON with keys: "
        '{"transcript": string, "words": [{"word": string, "start": number, "end": number, "confidence": number}]}.'
    )
    body = json.dumps(
        {
            "contents": [
                {
                    "parts": [
                        {"text": instruction},
                        {"inline_data": {"mime_type": mime, "data": b64_audio}},
                    ]
                }
            ],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }
    ).encode("utf-8")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    raw = _urlopen_json(req, timeout=60)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    text_part = raw["candidates"][0]["content"]["parts"][0]["text"].strip()
    if text_part.startswith("```"):
        text_part = text_part.strip("`")
        if text_part.startswith("json"):
            text_part = text_part[4:].strip()
    parsed = json.loads(text_part)
    words: List[WordTiming] = []
    for w in parsed.get("words", []) or []:
        tok = str(w.get("word", "")).strip()
        if not tok:
            continue
        s_t = round(_safe_float(w.get("start"), 0.0), 3)
        e_t = round(max(s_t + 0.02, _safe_float(w.get("end"), s_t + 0.2)), 3)
        conf = _safe_float(w.get("confidence"), -1.0)
        words.append(
            WordTiming(
                word=tok,
                start=s_t,
                end=e_t,
                confidence=round(conf, 3) if conf >= 0.0 else None,
            )
        )
    return STTResult(
        engine="gemini_stt",
        model=model,
        transcript=str(parsed.get("transcript", "")).strip(),
        words=_enrich_word_tags(words),
        latency_ms=elapsed_ms,
        detected_language="hi-en",
        mode="live",
    )


def transcribe_deepgram(
    audio_path: str,
    api_key: str,
    model: str = "nova-2",
) -> STTResult:
    """Call Deepgram REST API with multilingual code-switching enabled."""
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    mime = _guess_audio_mime(audio_path)
    url = f"https://api.deepgram.com/v1/listen?model={model}&language=multi&smart_format=false&filler_words=true"
    req = urllib.request.Request(
        url,
        data=audio_bytes,
        headers={
            "Authorization": f"Token {api_key}",
            "Content-Type": mime,
        },
        method="POST",
    )
    t0 = time.perf_counter()
    data = _urlopen_json(req, timeout=60)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    alt = data["results"]["channels"][0]["alternatives"][0]
    words = [
        WordTiming(
            word=str(w.get("word", "")).strip(),
            start=round(float(w.get("start", 0.0)), 3),
            end=round(float(w.get("end", 0.0)), 3),
            confidence=round(float(w.get("confidence", 0.0)), 3),
        )
        for w in alt.get("words", [])
        if str(w.get("word", "")).strip()
    ]
    duration = float(data.get("metadata", {}).get("duration", 0.0))
    return STTResult(
        engine="deepgram",
        model=model,
        transcript=str(alt.get("transcript", "")).strip(),
        words=_enrich_word_tags(words),
        duration_sec=round(duration, 3),
        latency_ms=elapsed_ms,
        detected_language="multi",
        mode="live",
    )


def simulate_stt_failure_profile(reference_text: str, profile: str) -> STTResult:
    """
    Deterministic, clearly-labeled offline simulation of documented Hinglish STT failure patterns
    for benchmark exploration when live engines/keys are not configured.
    """
    tokens = tokenize(reference_text)
    tagged = tag_hinglish_tokens(tokens)
    out_words: List[WordTiming] = []

    anglicize_map = {
        "toh": "to",
        "yaar": "your",
        "matlab": "mat lab",
        "haan": "huh",
        "na": "now",
        "kal": "call",
        "bhai": "by",
        "acha": "actually",
        "dekho": "deco",
        "woh": "whoa",
        "yeh": "yeah",
        "thoda": "soda",
        "lekin": "leaking",
        "mein": "main",
        "hai": "hi",
        "nahi": "knee",
    }
    deva_map = {
        "haan": "हाँ",
        "toh": "तो",
        "matlab": "मतलब",
        "yaar": "यार",
        "nahi": "नहीं",
        "hai": "है",
        "kal": "कल",
        "mein": "में",
        "lekin": "लेकिन",
        "abhi": "अभी",
    }

    t = 0.0
    for item in tagged:
        tok = str(item["token"])
        low = tok.lower()
        lang = str(item["language"])
        at_switch = bool(item["is_switch_point"])
        step = 0.36

        if profile == "whisper-en-prior":
            # Drops Hindi fillers and Anglicizes Hindi switch tokens
            if low in {"toh", "na", "haan", "acha"} and at_switch:
                t += 0.18
                continue
            mapped = anglicize_map.get(low, tok) if lang == "hi" else tok
            conf = 0.48 if (lang == "hi" or at_switch) else 0.91
            for part in mapped.split():
                out_words.append(WordTiming(word=part, start=round(t, 2), end=round(t + step, 2), confidence=conf))
                t += step

        elif profile == "whisper-multi-script-drift":
            # Flips some Hindi words into Devanagari and drops short tag particles
            if low in {"na", "bhai"}:
                t += 0.15
                continue
            if lang == "hi" and low in deva_map:
                mapped = deva_map[low]
                conf = 0.69
            else:
                mapped = tok
                conf = 0.78 if at_switch else 0.92
            out_words.append(WordTiming(word=mapped, start=round(t, 2), end=round(t + step, 2), confidence=conf))
            t += step

        elif profile == "cloud-en-in-asr":
            # Indian-English ASR preserves English well, splits/corrupts Hindi verb endings
            if lang == "hi" and at_switch:
                mapped = anglicize_map.get(low, tok)
                conf = 0.56
            else:
                mapped = tok
                conf = 0.89
            for part in mapped.split():
                out_words.append(WordTiming(word=part, start=round(t, 2), end=round(t + step, 2), confidence=conf))
                t += step

        else:  # "hinglish-aware-prompted" (baseline target e.g. prompted multimodal)
            conf = 0.84 if at_switch else 0.95
            out_words.append(WordTiming(word=tok, start=round(t, 2), end=round(t + step, 2), confidence=conf))
            t += step

    transcript = " ".join(w.word for w in out_words)
    return STTResult(
        engine="simulated_profile",
        model=profile,
        transcript=transcript,
        words=_enrich_word_tags(out_words),
        duration_sec=round(t, 2),
        latency_ms=1.5,
        detected_language="hi-en",
        mode="simulated_profile",
    )


def transcribe_with_engine(
    engine: str,
    audio_path: Optional[str] = None,
    model: Optional[str] = None,
    api_keys: Optional[Dict[str, str]] = None,
    reference_for_sim: Optional[str] = None,
) -> STTResult:
    """Unified dispatcher for live local/cloud STT engines or labeled simulated profiles."""
    keys = api_keys or {}
    if engine == "faster_whisper":
        if not audio_path:
            raise ValueError("audio_path is required for faster_whisper")
        return transcribe_faster_whisper(audio_path, model_size=model or "small")
    if engine == "openai_whisper":
        if not audio_path:
            raise ValueError("audio_path is required for openai_whisper")
        key = keys.get("openai") or os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise ValueError("Missing OPENAI_API_KEY")
        return transcribe_openai_whisper(audio_path, api_key=key, model=model or "whisper-1")
    if engine == "gemini_stt":
        if not audio_path:
            raise ValueError("audio_path is required for gemini_stt")
        key = keys.get("gemini") or os.environ.get("GEMINI_API_KEY", "")
        if not key:
            raise ValueError("Missing GEMINI_API_KEY")
        return transcribe_gemini_stt(audio_path, api_key=key, model=model or "gemini-2.5-flash")
    if engine == "deepgram":
        if not audio_path:
            raise ValueError("audio_path is required for deepgram")
        key = keys.get("deepgram") or os.environ.get("DEEPGRAM_API_KEY", "")
        if not key:
            raise ValueError("Missing DEEPGRAM_API_KEY")
        return transcribe_deepgram(audio_path, api_key=key, model=model or "nova-2")
    if engine == "simulated_profile":
        if not reference_for_sim:
            raise ValueError("reference_for_sim is required for simulated_profile")
        return simulate_stt_failure_profile(reference_for_sim, profile=model or "whisper-en-prior")

    raise ValueError(f"Unknown STT engine: {engine}")
