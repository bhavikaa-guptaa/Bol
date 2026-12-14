"""Sample Hinglish coaching scenarios and synthetic speech-cadence WAV generator for offline testing."""

from __future__ import annotations

import math
import os
import struct
import wave
from typing import Any, Dict, List

SAMPLE_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "standup_rushed",
        "title": "Standup Update (Fast + Fillers + Trailing Ending)",
        "transcript": "Toh basically kal deployment ke time backend service crash ho gayi thi yaar so we had to rollback quickly matlab logs bhi missing the",
        "cadence": [
            (0.05, 0.30, 0.45),  # Toh
            (0.35, 0.85, 0.55),  # basically
            (1.25, 1.50, 0.50),  # kal (after 400ms pause)
            (1.54, 2.05, 0.65),  # deployment
            (2.08, 2.24, 0.55),  # ke
            (2.26, 2.55, 0.60),  # time
            (2.58, 3.00, 0.62),  # backend
            (3.02, 3.40, 0.60),  # service
            (3.43, 3.72, 0.58),  # crash
            (3.74, 3.92, 0.50),  # ho
            (3.94, 4.18, 0.48),  # gayi
            (4.20, 4.38, 0.44),  # thi
            (4.42, 4.70, 0.40),  # yaar
            (5.65, 5.82, 0.52),  # so (950ms hesitation before switch!)
            (5.85, 6.02, 0.55),  # we
            (6.05, 6.26, 0.55),  # had
            (6.28, 6.42, 0.52),  # to
            (6.45, 6.85, 0.54),  # rollback
            (6.88, 7.22, 0.50),  # quickly
            (7.55, 7.88, 0.35),  # matlab
            (7.92, 8.15, 0.14),  # logs (trailing volume!)
            (8.18, 8.34, 0.11),  # bhi
            (8.36, 8.65, 0.10),  # missing
            (8.68, 8.85, 0.08),  # the
        ],
        "duration_sec": 9.1,
    },
    {
        "id": "client_pitch_balanced",
        "title": "Client Pitch (Balanced Pace + Occasional Tag Fillers)",
        "transcript": "Acha dekho our pricing tier is flexible matlab agar aap annual plan lete ho toh twenty percent discount mil jaayega",
        "cadence": [
            (0.10, 0.42, 0.55),
            (0.45, 0.85, 0.58),
            (1.15, 1.38, 0.62),
            (1.42, 1.85, 0.64),
            (1.90, 2.22, 0.60),
            (2.26, 2.42, 0.58),
            (2.45, 2.95, 0.62),
            (3.40, 3.78, 0.50),
            (3.82, 4.10, 0.55),
            (4.14, 4.38, 0.56),
            (4.42, 4.82, 0.60),
            (4.86, 5.15, 0.58),
            (5.18, 5.45, 0.55),
            (5.48, 5.68, 0.52),
            (5.72, 5.95, 0.50),
            (6.30, 6.68, 0.60),
            (6.72, 7.12, 0.62),
            (7.16, 7.62, 0.60),
            (7.66, 7.90, 0.52),
            (7.94, 8.40, 0.50),
        ],
        "duration_sec": 8.7,
    },
]


def ensure_sample_wav(scenario_id: str, out_dir: str) -> str:
    """Generate a lightweight 16kHz mono PCM WAV matching the scenario's speech/pause energy envelope."""
    scenario = next((s for s in SAMPLE_SCENARIOS if s["id"] == scenario_id), SAMPLE_SCENARIOS[0])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{scenario['id']}.wav")
    if os.path.exists(path):
        return path

    sr = 16000
    total_samples = int(scenario["duration_sec"] * sr)
    frames = [0.002 * math.sin(2.0 * math.pi * 60.0 * i / sr) for i in range(total_samples)]

    for idx, (s_t, e_t, amp) in enumerate(scenario["cadence"]):
        s_i = max(0, int(s_t * sr))
        e_i = min(total_samples, int(e_t * sr))
        f0 = 155.0 + (idx % 4) * 18.0
        for i in range(s_i, e_i):
            rel = (i - s_i) / max(1, e_i - s_i)
            env = math.sin(math.pi * rel) ** 0.5
            sig = (
                0.65 * math.sin(2.0 * math.pi * f0 * i / sr)
                + 0.25 * math.sin(2.0 * math.pi * (f0 * 2.1) * i / sr)
                + 0.10 * math.sin(2.0 * math.pi * (f0 * 3.4) * i / sr)
            )
            frames[i] += amp * env * sig

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        pcm = bytearray()
        for v in frames:
            clamped = max(-0.98, min(0.98, v))
            pcm.extend(struct.pack("<h", int(clamped * 32767)))
        wf.writeframes(bytes(pcm))

    return path
