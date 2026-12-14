"""Shared dataclasses and schemas for Hinglish STT benchmarking and speech coaching."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class WordTiming:
    """Single recognized or aligned word with timing, confidence, and language metadata."""

    word: str
    start: float
    end: float
    confidence: Optional[float] = None
    language: str = "unknown"  # "en", "hi", "mixed", "filler", "unknown"
    is_switch_point: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class STTResult:
    """Normalized output from any STT engine adapter (local or cloud)."""

    engine: str
    model: str
    transcript: str
    words: List[WordTiming] = field(default_factory=list)
    duration_sec: float = 0.0
    latency_ms: float = 0.0
    detected_language: Optional[str] = None
    mode: str = "live"  # "live" | "simulated_profile" | "manual"
    raw_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["words"] = [w.to_dict() for w in self.words]
        return data


@dataclass
class TokenAlignment:
    """Word-level alignment between reference and hypothesis tokens."""

    op: str  # "equal" | "sub" | "del" | "ins"
    ref_word: Optional[str]
    hyp_word: Optional[str]
    ref_lang: str = "unknown"
    at_switch_point: bool = False
    failure_category: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UtteranceEval:
    """Benchmark evaluation metrics for a single Hinglish utterance."""

    utterance_id: str
    engine: str
    model: str
    reference: str
    hypothesis: str
    wer: float
    normalized_wer: float
    cer: float
    switch_point_wer: float
    monolingual_wer: float
    filler_retention_rate: float
    per_language_wer: Dict[str, float]
    failure_counts: Dict[str, int]
    alignments: List[TokenAlignment] = field(default_factory=list)
    mode: str = "live"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["alignments"] = [a.to_dict() for a in self.alignments]
        return data


@dataclass
class FillerInstance:
    """Detected Hinglish or English filler word/phrase."""

    phrase: str
    category: str  # "hindi_filler" | "english_filler" | "discourse_marker" | "swallowed_filler_suspected"
    word_index: int
    start: float
    end: float
    context: str
    confidence: float = 1.0
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PauseEvent:
    """Detected pause or silence interval from acoustic VAD or word timestamps."""

    start: float
    end: float
    duration: float
    kind: str  # "micro" | "natural" | "hesitation" | "long_stall"
    before_switch: bool = False
    following_word: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class UnclearWordFlag:
    """Flagged unclear, mumbled, or STT-vulnerable code-switched word."""

    word: str
    word_index: int
    start: float
    end: float
    severity: str  # "high" | "medium" | "low"
    reasons: List[str]
    stt_confidence: Optional[float] = None
    local_energy_db: Optional[float] = None
    at_switch_point: bool = False
    suggestion: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
