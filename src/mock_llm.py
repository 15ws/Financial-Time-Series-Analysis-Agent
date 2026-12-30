"""A loopback OpenAI-compatible SSE endpoint for offline demonstrations/tests.

It is a deterministic test double for the model vendor only.  It does not
replace TaskWeaver or its sandbox: TaskWeaver receives the same streamed chat
completion format it uses with a hosted model.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse


class _MockHandler(BaseHTTPRequestHandler):
    server: "MockLLMServer"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path not in (
            "/v1/chat/completions",
            "/chat/completions",
        ):
            self._json(404, {"error": {"message": "unknown mock route"}})
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            json.loads(body)
        except json.JSONDecodeError:
            self._json(400, {"error": {"message": "invalid json"}})
            return
        response = self.server.next_response()
        if response is None:
            self._json(429, {"error": {"message": "mock reply queue exhausted"}})
            return
        self.server.requests.append(response)
        if self.server.fail_queue:
            self.send_response(500)
            self.end_headers()
            return
        chunks = [
            {
                "id": "chatcmpl-taskweaver-mock",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "mock-fin-analyst",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": response},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-taskweaver-mock",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "mock-fin-analyst",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            },
        ]
        payload = "".join(
            f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks
        ) + "data: [DONE]\n\n"
        raw = payload.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class MockLLMServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _MockHandler)
        self._queue: list[str] = []
        self._lock = threading.Lock()
        self.requests: list[str] = []
        self.fail_queue = False
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"

    def enqueue(self, responses: list[str]) -> None:
        with self._lock:
            self._queue.extend(responses)
            self.requests.clear()

    def next_response(self) -> str | None:
        with self._lock:
            return self._queue.pop(0) if self._queue else None

    def start_background(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
            )
            self._thread.start()

    def close(self) -> None:
        if self._thread is not None:
            self.shutdown()
            self.server_close()
            self._thread.join(timeout=5)
            self._thread = None
