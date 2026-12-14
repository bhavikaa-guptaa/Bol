"""STT failure benchmarking suite for code-switched Hinglish speech."""

from .metrics import evaluate_utterance, aggregate_evaluations
from .engines import list_engines, transcribe_with_engine
from .runner import load_benchmark_dataset, run_benchmark

__all__ = [
    "evaluate_utterance",
    "aggregate_evaluations",
    "list_engines",
    "transcribe_with_engine",
    "load_benchmark_dataset",
    "run_benchmark",
]
