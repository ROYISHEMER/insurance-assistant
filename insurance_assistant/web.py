"""Local web demo: python -m insurance_assistant.web [--port 8000] [--no-llm]

A thin UI over the same answer() pipeline the CLI uses. Standard library only. It binds to
127.0.0.1 and is a demo for one agent on one machine, not a production server.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import date
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .assistant import answer
from .cli import load_sources, parse_as_of
from .llm import get_llm
from .models import DEFAULT_AS_OF, StartupError
from .policy_docs import DEFAULT_DOCS_DIR

PAGE = Path(__file__).with_name("web_page.html")
MAX_BODY = 8_000
MAX_QUESTION = 1_000


def _plain(value):
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    return str(value)


def ask(question: str, repo, llm, as_of: date, policies_dir) -> dict:
    """One question through the pipeline, as a JSON-ready dict."""
    response = answer(question, repo, llm=llm, as_of=as_of, policies_dir=policies_dir)
    decision = json.loads(json.dumps(asdict(response.decision), ensure_ascii=False, default=_plain))
    return {
        "decision": decision,
        "text": response.text,
        "latency_ms": response.latency_ms,
        "path": response.path,
        "banner": response.banner,
    }


def make_handler(repo, llm, policies_dir):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def do_GET(self):  # noqa: N802 (http.server naming)
            path = self.path.split("?", 1)[0]  # the page reads ?q= itself
            if path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/meta":
                self._json(200, {"mode": "llm" if llm is not None else "keywords",
                                 "as_of": DEFAULT_AS_OF.isoformat()})
            else:
                self._json(404, {"error": "לא נמצא"})

        def do_POST(self):  # noqa: N802
            if self.path != "/api/ask":
                self._json(404, {"error": "לא נמצא"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                self._json(400, {"error": "בקשה לא תקינה"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                question = body["question"]
                as_of = parse_as_of(body.get("as_of") or None)
            except StartupError as exc:
                self._json(400, {"error": str(exc)})
                return
            except Exception:
                self._json(400, {"error": "בקשה לא תקינה"})
                return
            if not isinstance(question, str) or not question.strip():
                self._json(400, {"error": "השאלה ריקה"})
                return
            if len(question) > MAX_QUESTION:
                self._json(400, {"error": "השאלה ארוכה מדי"})
                return
            try:
                self._json(200, ask(question, repo, llm, as_of, policies_dir))
            except Exception as exc:  # the detail goes to stderr only
                print(f"web: {type(exc).__name__}: {exc}", file=sys.stderr)
                self._json(500, {"error": "שגיאה פנימית"})

        def log_message(self, *args) -> None:  # keep questions out of the access log
            pass

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="insurance_assistant.web", description="ממשק הדגמה מקומי")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args(argv)
    try:
        repo = load_sources()
    except StartupError as exc:
        print(f"שגיאה: {exc}", file=sys.stderr)
        return 1
    llm = None if args.no_llm else get_llm()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(repo, llm, DEFAULT_DOCS_DIR))
    print(f"http://127.0.0.1:{args.port}  (מצב: {'מודל שפה' if llm is not None else 'מילות מפתח'})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
