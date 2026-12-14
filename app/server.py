"""Zero-dependency HTTP API server for the Hinglish Code-Switched Speech Coach web UI."""

from __future__ import annotations

import argparse
import base64
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from hinglish_coach.benchmark.engines import list_engines
from hinglish_coach.benchmark.metrics import evaluate_utterance
from hinglish_coach.benchmark.runner import load_benchmark_dataset, run_benchmark
from hinglish_coach.coach.analyzer import analyze_speech
from hinglish_coach.samples import SAMPLE_SCENARIOS, ensure_sample_wav

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")
SAMPLE_CACHE_DIR = os.path.join(tempfile.gettempdir(), "hinglish_coach_samples")


def _parse_multipart(content_type: str, body: bytes) -> Tuple[Dict[str, str], Dict[str, Tuple[str, bytes]]]:
    """Parse multipart/form-data cleanly using stdlib email parser."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_policy).parsebytes(header_bytes + body)
    fields: Dict[str, str] = {}
    files: Dict[str, Tuple[str, bytes]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if not name:
            continue
        if filename:
            files[name] = (filename, payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


def _read_request_payload(handler: BaseHTTPRequestHandler) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Read JSON or multipart request body, saving any uploaded audio to a temporary file.
    Returns (payload_dict, temp_audio_path_or_None).
    """
    length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(length) if length > 0 else b""
    ctype = handler.headers.get("Content-Type", "")

    if "multipart/form-data" in ctype:
        fields, files = _parse_multipart(ctype, raw)
        payload: Dict[str, Any] = dict(fields)
        for key in ("api_keys", "engines"):
            if key in payload and isinstance(payload[key], str):
                try:
                    payload[key] = json.loads(payload[key])
                except json.JSONDecodeError:
                    pass
        temp_path = None
        if "audio" in files:
            fname, fbytes = files["audio"]
            ext = os.path.splitext(fname)[1] or ".wav"
            fd, temp_path = tempfile.mkstemp(suffix=ext)
            with os.fdopen(fd, "wb") as f:
                f.write(fbytes)
        return payload, temp_path

    payload = json.loads(raw.decode("utf-8")) if raw else {}
    temp_path = None
    if payload.get("audio_base64"):
        b64 = str(payload["audio_base64"])
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        audio_bytes = base64.b64decode(b64)
        fname = str(payload.get("filename") or "recording.wav")
        ext = os.path.splitext(fname)[1] or ".wav"
        fd, temp_path = tempfile.mkstemp(suffix=ext)
        with os.fdopen(fd, "wb") as f:
            f.write(audio_bytes)
    return payload, temp_path


class CoachHTTPHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving static UI assets and Hinglish Coach JSON APIs."""

    server_version = "HinglishSpeechCoach/0.1"

    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep server output clean

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: str, content_type: Optional[str] = None) -> None:
        if not os.path.isfile(path):
            self._send_json(404, {"error": "Not found"})
            return
        ctype = content_type or mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._send_file(os.path.join(FRONTEND_DIR, "index.html"), "text/html; charset=utf-8")
            return

        if path.startswith("/static/"):
            rel = os.path.basename(path[len("/static/"):])
            self._send_file(os.path.join(FRONTEND_DIR, rel))
            return

        if path == "/api/health":
            self._send_json(200, {"ok": True, "engines": list_engines()})
            return

        if path == "/api/samples":
            self._send_json(
                200,
                {
                    "scenarios": SAMPLE_SCENARIOS,
                    "benchmark_dataset": load_benchmark_dataset(),
                },
            )
            return

        if path.startswith("/api/sample-audio/"):
            sid = os.path.basename(path[len("/api/sample-audio/"):])
            wav_path = ensure_sample_wav(sid, SAMPLE_CACHE_DIR)
            self._send_file(wav_path, "audio/wav")
            return

        self._send_json(404, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        temp_path: Optional[str] = None

        try:
            if path == "/api/engines/status":
                payload, _ = _read_request_payload(self)
                self._send_json(200, {"engines": list_engines(payload.get("api_keys"))})
                return

            if path == "/api/coach/analyze":
                payload, temp_path = _read_request_payload(self)
                audio_path = temp_path
                transcript = payload.get("transcript") or None
                sample_id = payload.get("sample_id")
                if not audio_path and sample_id:
                    audio_path = ensure_sample_wav(str(sample_id), SAMPLE_CACHE_DIR)
                    if not transcript:
                        match = next((s for s in SAMPLE_SCENARIOS if s["id"] == sample_id), None)
                        if match:
                            transcript = match["transcript"]

                result = analyze_speech(
                    audio_path=audio_path,
                    transcript=transcript,
                    engine=payload.get("engine") or None,
                    model=payload.get("model") or None,
                    api_keys=payload.get("api_keys") or None,
                )
                self._send_json(200, result)
                return

            if path == "/api/benchmark/run":
                payload, temp_path = _read_request_payload(self)
                engines = payload.get("engines")
                api_keys = payload.get("api_keys")
                if temp_path and payload.get("reference"):
                    custom = [
                        {
                            "id": payload.get("utterance_id") or "uploaded_audio",
                            "audio_path": temp_path,
                            "reference": str(payload["reference"]),
                        }
                    ]
                    res = run_benchmark(engines=engines, custom_audio_items=custom, api_keys=api_keys)
                else:
                    res = run_benchmark(engines=engines, api_keys=api_keys)
                self._send_json(200, res)
                return

            if path == "/api/benchmark/compare-text":
                payload, _ = _read_request_payload(self)
                ev = evaluate_utterance(
                    utterance_id=str(payload.get("utterance_id") or "manual_compare"),
                    engine=str(payload.get("engine") or "custom"),
                    model=str(payload.get("model") or "hypothesis"),
                    reference=str(payload.get("reference") or ""),
                    hypothesis=str(payload.get("hypothesis") or ""),
                    mode="manual",
                )
                self._send_json(200, ev.to_dict())
                return

            self._send_json(404, {"error": f"Unknown route: {path}"})
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), CoachHTTPHandler)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Hinglish Speech Coach Web Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    server = create_server(args.host, args.port)
    print(f"Hinglish Speech Coach running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
