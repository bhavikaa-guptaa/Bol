"""Benchmark runner for comparing STT engines on Hinglish code-switched datasets or uploaded audio."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from hinglish_coach import UtteranceEval
from hinglish_coach.benchmark.engines import transcribe_with_engine
from hinglish_coach.benchmark.metrics import aggregate_evaluations, evaluate_utterance

DEFAULT_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "data",
    "hinglish_benchmark.json",
)

DEFAULT_SIM_PROFILES = [
    "whisper-en-prior",
    "whisper-multi-script-drift",
    "cloud-en-in-asr",
    "hinglish-aware-prompted",
]


def load_benchmark_dataset(path: Optional[str] = None) -> List[Dict[str, Any]]:
    target = path or DEFAULT_DATASET_PATH
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


def run_benchmark(
    engines: Optional[List[Dict[str, str]]] = None,
    dataset_path: Optional[str] = None,
    custom_audio_items: Optional[List[Dict[str, Any]]] = None,
    api_keys: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Run STT failure benchmark across requested engines.
    - If `custom_audio_items` (each with `id`, `audio_path`, `reference`) are provided, runs live STT engines on them.
    - For dataset items without audio files, runs selected simulated failure profiles (explicitly labeled `mode="simulated_profile"`).
    """
    dataset = custom_audio_items if custom_audio_items else load_benchmark_dataset(dataset_path)
    selected = engines or [
        {"engine": "simulated_profile", "model": prof} for prof in DEFAULT_SIM_PROFILES
    ]

    evaluations: List[UtteranceEval] = []
    errors: List[Dict[str, str]] = []

    for item in dataset:
        utt_id = str(item.get("id", "custom"))
        ref = str(item["reference"])
        audio_path = item.get("audio_path")
        token_langs = item.get("token_languages")

        for spec in selected:
            eng = spec["engine"]
            model = spec.get("model", "")
            try:
                if eng == "simulated_profile":
                    stt_res = transcribe_with_engine(
                        "simulated_profile",
                        model=model or "whisper-en-prior",
                        reference_for_sim=ref,
                    )
                else:
                    if not audio_path:
                        continue
                    stt_res = transcribe_with_engine(
                        eng,
                        audio_path=audio_path,
                        model=model or None,
                        api_keys=api_keys,
                    )
                ev = evaluate_utterance(
                    utterance_id=utt_id,
                    engine=stt_res.engine,
                    model=stt_res.model,
                    reference=ref,
                    hypothesis=stt_res.transcript,
                    token_languages=token_langs,
                    mode=stt_res.mode,
                )
                evaluations.append(ev)
            except Exception as exc:
                errors.append({"utterance_id": utt_id, "engine": eng, "model": model, "error": str(exc)})

    agg = aggregate_evaluations(evaluations)
    return {
        "summary": agg,
        "evaluations": [e.to_dict() for e in evaluations],
        "errors": errors,
    }
