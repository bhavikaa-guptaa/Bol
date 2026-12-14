"""In-process HTTP handler and CLI integration tests (no TCP socket required)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest

from app.cli import main as cli_main
from app.server import CoachHTTPHandler
from hinglish_coach.benchmark.engines import _encode_multipart
from hinglish_coach.samples import ensure_sample_wav


class _MockSocket:
    def __init__(self, raw_request: bytes):
        self._in = io.BytesIO(raw_request)
        self._out = io.BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        return self._in if "r" in mode else self._out

    def sendall(self, data: bytes) -> None:
        self._out.write(data)


def _dispatch_http(method: str, path: str, body: bytes = b"", headers: dict | None = None):
    hdrs = {"Host": "127.0.0.1:8000", "Content-Length": str(len(body))}
    if headers:
        hdrs.update(headers)
    head_lines = [f"{method} {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in hdrs.items()]
    raw_req = ("\r\n".join(head_lines) + "\r\n\r\n").encode("utf-8") + body

    sock = _MockSocket(raw_req)
    CoachHTTPHandler(sock, ("127.0.0.1", 50000), None)
    raw_resp = sock._out.getvalue()
    head_bytes, resp_body = raw_resp.split(b"\r\n\r\n", 1)
    status_line = head_bytes.split(b"\r\n", 1)[0].decode("utf-8")
    status_code = int(status_line.split()[1])
    return status_code, resp_body


class TestServerAndCLI(unittest.TestCase):
    def test_frontend_and_health(self):
        status, html = _dispatch_http("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Hinglish Speech Coach", html.decode("utf-8"))

        status, body = _dispatch_http("GET", "/api/health")
        self.assertEqual(status, 200)
        health = json.loads(body.decode("utf-8"))
        self.assertTrue(health["ok"])
        self.assertGreaterEqual(len(health["engines"]), 4)

    def test_coach_analyze_endpoint(self):
        payload = json.dumps({"sample_id": "standup_rushed"}).encode("utf-8")
        status, body = _dispatch_http(
            "POST",
            "/api/coach/analyze",
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertGreater(data["fillers"]["total_fillers"], 0)
        self.assertGreater(len(data["annotated_words"]), 10)

    def test_benchmark_endpoints(self):
        status, body = _dispatch_http(
            "POST",
            "/api/benchmark/run",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(len(data["summary"]["engine_summaries"]), 4)

        cmp_body = json.dumps(
            {
                "reference": "Toh basically kal meeting hai yaar",
                "hypothesis": "basically call meeting hai your",
            }
        ).encode("utf-8")
        status2, body2 = _dispatch_http(
            "POST",
            "/api/benchmark/compare-text",
            body=cmp_body,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(status2, 200)
        ev = json.loads(body2.decode("utf-8"))
        self.assertGreater(ev["wer"], 0.3)

    def test_multipart_wav_upload(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav = ensure_sample_wav("standup_rushed", tmpdir)
            with open(wav, "rb") as f:
                wav_bytes = f.read()
            body, ctype = _encode_multipart(
                {"transcript": "Toh basically kal deployment ke time yaar", "engine": "manual"},
                {"audio": ("recording.wav", wav_bytes, "audio/wav")},
            )
            status, resp = _dispatch_http(
                "POST",
                "/api/coach/analyze",
                body=body,
                headers={"Content-Type": ctype},
            )
            self.assertEqual(status, 200)
            data = json.loads(resp.decode("utf-8"))
            self.assertTrue(data["pacing"]["pacing_measured"])
            self.assertGreater(data["acoustic"]["duration_sec"], 8.0)
            self.assertGreater(data["fillers"]["total_fillers"], 1)

    def test_cli_commands(self):
        self.assertEqual(cli_main(["benchmark"]), 0)
        with tempfile.TemporaryDirectory() as tmpdir:
            wav = ensure_sample_wav("client_pitch_balanced", tmpdir)
            self.assertEqual(
                cli_main(["coach", "--audio", wav, "--transcript", "Acha dekho our pricing tier is flexible"]),
                0,
            )


if __name__ == "__main__":
    unittest.main()
