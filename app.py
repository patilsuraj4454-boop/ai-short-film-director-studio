"""Web server: dashboard at / and JSON API for film planning.

Run:  python app.py            (then open http://localhost:8000)
Env:  HOST (default 0.0.0.0), PORT (default 8000),
      MAX_BODY_BYTES (default 65536)

Endpoints:
    GET  /              dashboard.html
    GET  /health        {"status": "ok"}
    GET  /api/health    same, API namespace
    GET  /api/demo      plan for the bundled demo story
    GET  /api/status    which production providers are configured (booleans)
    POST /api/plan      {"story": "..."} -> full shot plan JSON.  When API
                        keys are configured, one production pass runs
                        (script/image/video/TTS); pass
                        {"use_providers": false} to stay local.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from film_director.cli import DEMO_STORY  # noqa: E402
from film_director.export import shot_list_rows  # noqa: E402
from film_director.planner import MAX_STORY_CHARS, plan_film  # noqa: E402
from film_director.providers import enhance_plan, provider_status  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
LOGGER = logging.getLogger(__name__)


def _log(event: str, **fields) -> None:
    LOGGER.info(json.dumps({"event": event, **fields}))


MAX_BODY = int(os.environ.get("MAX_BODY_BYTES", str(64 * 1024)))


def plan_payload(story: str, use_providers: bool = True) -> dict:
    plan = plan_film(story)
    data = plan.to_dict()
    data["shot_list"] = shot_list_rows(plan)
    data["providers"] = provider_status()
    if use_providers and data["providers"]["mode"] == "production":
        data["production"] = enhance_plan(story, data)
    else:
        data["production"] = {"status": data["providers"],
                              "note": "local mode: add API keys (see .env.example) "
                                      "for script/image/video/TTS providers"}
    return data


class Handler(BaseHTTPRequestHandler):
    server_version = "FilmDirectorStudio/0.1"

    def log_message(self, fmt, *args):  # keep stdout structured only
        _log("http", method=self.command, path=self.path)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/api/health"):
            self._json(200, {"status": "ok", "service": "ai-short-film-director-studio",
                             "providers": provider_status()})
        elif path == "/api/status":
            self._json(200, {"status": "ok", "providers": provider_status()})
        elif path == "/api/demo":
            self._json(200, plan_payload(DEMO_STORY))
        elif path in ("/", "/dashboard.html"):
            dashboard = ROOT / "dashboard.html"
            if dashboard.exists():
                self._send(200, dashboard.read_bytes(), "text/html; charset=utf-8")
            else:
                self._json(404, {"error": "dashboard.html not found"})
        else:
            self._json(404, {"error": "not found", "path": path})

    def do_POST(self) -> None:
        try:
            path = self.path.split("?", 1)[0]
            if path != "/api/plan":
                self._json(404, {"error": "not found", "path": path})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._json(400, {"error": "invalid Content-Length"})
                return
            if length <= 0 or length > MAX_BODY:
                self._json(413, {"error": f"request body must be 1..{MAX_BODY} bytes"})
                return
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._json(400, {"error": "body must be valid JSON"})
                return
            story = payload.get("story") if isinstance(payload, dict) else None
            if not isinstance(story, str) or not story.strip():
                self._json(400, {"error": "provide a non-empty 'story' string"})
                return
            if len(story) > MAX_STORY_CHARS:
                self._json(400, {"error": f"story is limited to {MAX_STORY_CHARS} characters"})
                return
            try:
                result = plan_payload(story, use_providers=payload.get("use_providers", True) is not False)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            _log("plan_created", mood=result["mood"], shots=result["total_shots"],
                 characters=[c["name"] for c in result["characters"]])
            self._json(200, result)
        except Exception:
            LOGGER.exception("unhandled error in do_POST")
            self._json(500, {"error": "internal server error"})


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), Handler)
    _log("server_start", host=host, port=port)
    print(f"AI Short-Film Director Studio: http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
