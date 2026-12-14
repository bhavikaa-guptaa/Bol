# Hinglish Code-Switched Speech Coach & STT Failure Benchmark

A two-stage system for analyzing **Hindi–English (Hinglish)** code-switched speech:

1. **Stage 1 — Measure Where Existing STT Fails (`hinglish_coach/benchmark/`)**: Quantifies *why* and *where* standard Speech-to-Text (STT) engines degrade on Hinglish (code-switch boundaries, Hindi fillers, Devanagari vs. Roman script drift, and English-prior mishearings).
2. **Stage 2 — Code-Switched Speech Coach (`hinglish_coach/coach/`)**: Uses those STT failure profiles alongside pure-Python acoustic signal processing to analyze Hinglish speech for **fillers**, **pacing & pre-switch hesitations**, and **unclear / STT-vulnerable words**.

---

## Why Measure STT Failures Before Coaching?

Standard coaching tools assume the STT transcript is ground truth. On Hinglish, that assumption breaks in three systematic ways:

1. **Filler Deletion (Fluency Smoothing)**: Models like Whisper often swallow short Hindi/Hinglish fillers (`toh`, `na`, `haan`, `acha`) or hesitation particles, making a filler-heavy speaker look falsely clean.
2. **Anglicized Mishearings**: English-biased priors map Romanized Hindi tokens onto phonetically similar English words (`toh → to/though`, `yaar → your/year`, `kal → call`, `matlab → mat lab`, `haan → huh`).
3. **Switch-Boundary & Script Instability**: Error rates spike right at `HI⇄EN` switch points, or the decoder flips mid-sentence between Roman script and Devanagari (`हाँ`, `मतलब`, `कल`), breaking naive string-matching coaches.

Measuring these failure modes first lets the Speech Coach:
- Separate **speaker clarity issues** (volume trailing off, rushed syllable clusters, pre-switch pauses) from **STT artifacts** (low confidence at switch points, Anglicization collisions).
- Recover suspected STT-mangled fillers (e.g., `"mat lab"` → `matlab`, low-confidence `"your"` near Hindi context → `yaar`).

---

## End-to-End Architecture & Data Flow

```text
Browser (Mic / Audio Upload / Sample)
   │  Web Audio API decodes & resamples to 16 kHz mono PCM WAV
   ▼
HTTP Server (app/server.py)
   ├──► POST /api/benchmark/run  ──► STT Adapters (engines.py) ──► Alignment & Taxonomy (metrics.py)
   └──► POST /api/coach/analyze
           │
           ├──► 1. Acoustic VAD & Energy (audio_features.py)
           │       • 25ms frames / 10ms hop RMS energy (dBFS) & ZCR
           │       • Adaptive noise floor (p15) & speech level (p75)
           │       • Speech/silence segmentation & word-level energy drop
           │
           ├──► 2. STT Engine or VAD Aligner (engines.py / audio_features.py)
           │       • Live word timestamps & confidence (Whisper / OpenAI / Gemini / Deepgram)
           │       • Or proportional token alignment across acoustic VAD speech segments
           │
           ├──► 3. Hinglish Linguistics (linguistics.py)
           │       • Token tagging ('en', 'hi', 'mixed') + context resolution for 'to', 'main', 'is', 'do', 'par'
           │       • Switch-point detection & Code-Mixing Index (CMI)
           │
           ├──► 4. Speech Coach Analyzers
           │       • fillers.py  — Hinglish/English/multi-word fillers + contextual disambiguation
           │       • pacing.py   — Total & articulation WPM, syllables/sec, pauses before switches
           │       • unclear.py  — Fuses STT confidence, energy drop, rushed bursts, Anglicization hints
           │
           └──► 5. Coaching Report & Action Plan (analyzer.py)
                   • Composite scores (overall, clarity, pacing, filler_control) + targeted drills
```

---

## Module-by-Module Explanation

### 1. Hinglish Linguistics (`hinglish_coach/linguistics.py`)
- **Tokenization & Normalization**: Handles mixed ASCII/Romanized tokens and Devanagari (`\u0900-\u097F`). Includes a Devanagari-to-Roman transliteration map and Romanization normalizer (`nahin` → `nahi`, `bohot` → `bahut`, `mtlb` → `matlab`, `accha` → `acha`) so benchmark evaluation can report both **Strict WER** and **Transliteration-Tolerant Normalized WER**.
- **Language Tagging**: Uses `HINDI_LEXICON`, morphological/phonotactic cues, and hybrid compound detection (`adjust-kar`, `meeting-mein`). Ambiguous tokens shared between English and Hindi (`to`, `main`, `is`, `do`, `par`, `hum`) are resolved using surrounding neighbor language context.
- **Code-Mixing Index (CMI)**: Measures mixing intensity as `100 * (1 - max(n_hi, n_en) / n_total)` for mixed utterances, plus total language switch count.

### 2. STT Failure Benchmark (`hinglish_coach/benchmark/`)
- **`metrics.py`**:
  - Runs minimum-edit-distance word alignment (`_edit_ops`) and character error rate (`_char_error_rate`).
  - Splits error rates into **Switch-Point WER** (tokens at or immediately preceding a `HI⇄EN` boundary) vs. **Monolingual Span WER**, plus **Hindi WER**, **English WER**, and **Filler Retention Rate**.
  - Automatically classifies every substitution/deletion/insertion into a failure taxonomy: `anglicized_mishearing`, `filler_deletion`, `script_drift`, `switch_boundary_error`, `lexical_substitution`, `word_deletion`, `hallucinated_insertion`.
- **`engines.py`**:
  - `faster_whisper`: Local open-source Whisper via `faster-whisper` (`compute_type="int8"`, word timestamps + token probabilities).
  - `openai_whisper`: OpenAI `/v1/audio/transcriptions` (`verbose_json` + `word` timestamps).
  - `gemini_stt`: Google Gemini `generateContent` REST API with verbatim Hinglish JSON transcription prompt.
  - `deepgram`: Deepgram `/v1/listen` (`model=nova-2`, `language=multi`, `filler_words=true`).
  - `simulated_profile`: Clearly labeled (`mode="simulated_profile"`) deterministic failure baselines (`whisper-en-prior`, `whisper-multi-script-drift`, `cloud-en-in-asr`, `hinglish-aware-prompted`) for exploring the built-in corpus without API keys.
- **`runner.py` & `data/hinglish_benchmark.json`**:
  - Evaluates either the 6-utterance Hinglish corpus or user-uploaded `(audio, reference_transcript)` pairs across multiple engines and aggregates metrics.

### 3. Code-Switched Speech Coach (`hinglish_coach/coach/`)
- **`audio_features.py`**: Pure-Python WAV reader (8/16/32-bit PCM, mono/stereo). Computes 25ms-window RMS dB and Zero-Crossing Rate (ZCR), estimates noise floor (15th percentile) and median speech level (75th percentile), runs hangover-smoothed VAD (`~80ms`) to separate speech from pauses, and aligns transcript tokens onto speech segments when engine word timestamps aren't provided.
- **`fillers.py`**:
  - Multi-word phrases (`you know`, `i mean`, `theek hai na`, `kya bolte`, `acha dekho`) and single-word Hindi/English fillers (`yaar`, `mtlb`, `arre`, `acha`, `haan`, `um`, `uh`, `basically`).
  - **Contextual Disambiguation**: Avoids false positives on non-filler grammar — e.g., `"I like this"` or `"looks like"` is skipped while quotative/filler `"like"` is flagged; `"iska matlab kya"` is skipped while clause-level `"matlab we should..."` is flagged; `"na karo"` is skipped while tag-question `"simple ho na"` is flagged.
  - **STT-Mangled Filler Recovery**: Flags `"mat lab"` or low-confidence `"your"`/`"to"`/`"huh"` adjacent to Hindi tokens as `swallowed_filler_suspected`.
- **`pacing.py`**: Calculates total WPM, articulation WPM (excluding pauses $\ge$ 0.28s), estimated Hinglish syllables/sec, 5-second windowed WPM timeline, pause categories (`micro`, `natural`, `hesitation`, `long_stall`), and **pauses occurring right before a language switch**.
- **`unclear.py`**: Flags words using a severity point system across:
  1. Low STT confidence (with stricter threshold `< 0.72` at code-switch boundaries),
  2. Acoustic energy drops (`>= 7.5 dB` soft, `>= 11.0 dB` trailing off below speaker median),
  3. Rushed articulation bursts (`>= 6.2` syllables/sec in `< 0.35s`),
  4. Hinglish STT collision patterns (Anglicization lookalikes in Hindi context or unexpected Devanagari script drift).

### 4. Web App & CLI (`app/` + `frontend/`)
- **`app/server.py`**: Zero-dependency `ThreadingHTTPServer` serving the UI and JSON/multipart APIs (`/api/health`, `/api/samples`, `/api/sample-audio/<id>`, `/api/coach/analyze`, `/api/benchmark/run`, `/api/benchmark/compare-text`, `/api/engines/status`).
- **`frontend/app.js`**: Converts mic recordings and uploaded audio files (`.mp3`, `.webm`, `.ogg`, `.wav`) in-browser into 16 kHz mono 16-bit PCM WAV via `AudioContext` + `OfflineAudioContext`, renders the clickable word-level transcript (click any token to seek audio), draws the Canvas WPM + energy contour chart, and manages the Benchmark Lab & session API keys.

---

## Project Structure

```text
.
├── app/
│   ├── cli.py                 # CLI (`benchmark` and `coach` commands)
│   └── server.py              # HTTP API & static file server
├── data/
│   └── hinglish_benchmark.json # 6-utterance Hinglish evaluation corpus
├── frontend/
│   ├── index.html             # 3-tab UI (Speech Coach, Benchmark Lab, Engines)
│   ├── styles.css             # Dark-theme studio UI styling
│   └── app.js                 # Web Audio WAV encoder, Canvas chart, API client
├── hinglish_coach/
│   ├── __init__.py            # Shared dataclasses (STTResult, WordTiming, etc.)
│   ├── linguistics.py         # Token tagging, Devanagari map, Romanizer, CMI
│   ├── samples.py             # Sample Hinglish scenarios & synthetic WAV generator
│   ├── benchmark/
│   │   ├── engines.py         # Local & cloud STT adapters + simulated profiles
│   │   ├── metrics.py         # WER, CS-WER, Filler Retention, failure taxonomy
│   │   └── runner.py          # Corpus & custom audio benchmark runner
│   └── coach/
│       ├── analyzer.py        # End-to-end coaching pipeline & scoring
│       ├── audio_features.py  # Pure-Python WAV/VAD/energy/pause extraction
│       ├── fillers.py         # Contextual Hinglish filler detector
│       ├── pacing.py          # WPM, syllable rate, timeline, switch cadence
│       └── unclear.py         # Multi-signal unclear word diagnostics
├── tests/
│   ├── test_benchmark.py
│   ├── test_coach.py
│   └── test_server.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Run the Web App
No third-party dependencies are required for the core server, acoustic WAV analyzer, cloud REST adapters, or benchmark UI:

```bash
python3 -m app.server --port 8000
```

Open `http://127.0.0.1:8000` in your browser. Click **Standup (Fast + Fillers)** or **Client Pitch (Balanced)** to test immediately, or record/upload your own audio.

### 2. Optional: Enable Local Whisper & Cloud STT
- **Local open-source STT (`faster-whisper`)**:
  ```bash
  .venv/bin/pip install faster-whisper
  ```
- **Cloud STT APIs** (implemented with Python stdlib `urllib.request`, no extra packages needed — set env vars or paste in the **Engines & Keys** tab):
  - `OPENAI_API_KEY` — OpenAI Whisper (`whisper-1`)
  - `GEMINI_API_KEY` — Google Gemini (`gemini-2.5-flash`)
  - `DEEPGRAM_API_KEY` — Deepgram (`nova-2`, `language=multi`)

### 3. CLI Usage
Run the Hinglish STT failure benchmark:
```bash
python3 -m app.cli benchmark
```

Analyze a WAV audio file and/or transcript:
```bash
python3 -m app.cli coach --audio path/to/sample.wav --transcript "Toh basically kal deployment ke time..."
```

### 4. Run Tests
```bash
.venv/bin/python -m unittest discover -s tests -v
```
