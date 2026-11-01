"""
server.py — mission control's data link. Standard library only.

Serves dashboard.html and the live telemetry on localhost. The dashboard polls
/api/ticks, so a browser opened halfway through a pass catches up on its own.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .flight import Telemetry

DASHBOARD = Path(__file__).with_name("dashboard.html")


def serve(telemetry: Telemetry, port: int = 8765) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value) -> None:
            self._send(json.dumps(value).encode("utf-8"), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self._send(DASHBOARD.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/meta":
                self._json(telemetry.meta)
            elif url.path == "/api/ticks":
                since = int(parse_qs(url.query).get("since", ["0"])[0])
                self._json(telemetry.since(since))
            else:
                self._send(b"not found", "text/plain", 404)

        def log_message(self, *args):
            pass  # the flight console stays quiet

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
