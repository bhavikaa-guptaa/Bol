"""Command-line interface for Hinglish STT benchmarking and speech coaching."""

from __future__ import annotations

import argparse
import json
import sys

from hinglish_coach.benchmark.runner import run_benchmark
from hinglish_coach.coach.analyzer import analyze_speech


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hinglish Code-Switched Speech Coach & STT Benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    bench_p = sub.add_parser("benchmark", help="Run STT failure benchmark on Hinglish dataset")
    bench_p.add_argument("--dataset", help="Path to benchmark JSON dataset", default=None)
    bench_p.add_argument("--json", action="store_true", help="Output raw JSON")

    coach_p = sub.add_parser("coach", help="Analyze Hinglish audio and/or transcript")
    coach_p.add_argument("--audio", help="Path to WAV audio file", default=None)
    coach_p.add_argument("--transcript", help="Optional transcript text", default=None)
    coach_p.add_argument("--engine", help="STT engine (faster_whisper, openai_whisper, gemini_stt, deepgram)", default=None)
    coach_p.add_argument("--model", help="Model name/size", default=None)
    coach_p.add_argument("--json", action="store_true", help="Output raw JSON")

    args = parser.parse_args(argv)

    if args.command == "benchmark":
        res = run_benchmark(dataset_path=args.dataset)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print("=== Hinglish STT Failure Benchmark ===")
            for s in res["summary"]["engine_summaries"]:
                print(
                    f"- {s['engine']}:{s['model']} ({s['mode']}): "
                    f"WER={s['avg_wer']*100:.1f}% | Switch-WER={s['avg_switch_point_wer']*100:.1f}% | "
                    f"Filler-Retention={s['avg_filler_retention']*100:.1f}%"
                )
        return 0

    if args.command == "coach":
        res = analyze_speech(
            audio_path=args.audio,
            transcript=args.transcript,
            engine=args.engine,
            model=args.model,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            sc = res["scores"]
            p = res["pacing"]
            f = res["fillers"]
            print(f"Overall Score: {sc['overall']}/100 (Clarity {sc['clarity']}, Pacing {sc['pacing']}, Fillers {sc['filler_control']})")
            print(f"Pace: {p['articulation_wpm']} WPM ({p['pace_band']}) | CMI: {p['cmi']['cmi']}%")
            print(f"Fillers: {f['total_fillers']} ({f['filler_percentage']}%) | Unclear words: {len(res['unclear_words'])}")
            for tip in res["coaching_tips"]:
                print(f"  [{tip['area']}] {tip['message']}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
