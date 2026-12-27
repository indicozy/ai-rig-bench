#!/usr/bin/env python3
"""Fake OpenAI-compatible SSE server (stdlib only) for the sweep harness tests.

Emits one token every 1/decode_tps seconds after a prefill delay of prompt_words/prefill_tps.
Modes: ok (default), crash (prints an OOM-like error and exits 1),
unsupported (prints an unknown-argument error and exits 2), hang (never becomes ready).
Usage: python3 -I fake_server.py --port 8765 --decode-tps 50 --prefill-tps 2000
"""
import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_handler(args):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):  # keep the log quiet
            pass

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/health"):
                ready = args.mode != "hang" and time.monotonic() - START >= args.ready_delay
                self._json(200 if ready else 503, {"status": "ok" if ready else "loading"})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/tokenize":
                text = body.get("prompt") or body.get("content") or ""
                self._json(200, {"tokens": list(range(len(text.split())))})
                return
            if self.path != "/v1/chat/completions":
                self._json(404, {"error": "not found"})
                return
            content = body["messages"][-1]["content"]
            n_prompt = len(content.split())
            n_gen = int(body.get("max_tokens", 16))
            time.sleep(n_prompt / args.prefill_tps)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(obj):
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

            for i in range(n_gen):
                if i:
                    time.sleep(1.0 / args.decode_tps)
                send({"id": "x", "object": "chat.completion.chunk",
                      "choices": [{"index": 0, "delta": {"content": "tok "}, "finish_reason": None}]})
            if not args.no_usage:
                send({"id": "x", "object": "chat.completion.chunk", "choices": [],
                      "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_gen,
                                "total_tokens": n_prompt + n_gen}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


START = time.monotonic()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--decode-tps", type=float, default=50.0)
    ap.add_argument("--prefill-tps", type=float, default=2000.0)
    ap.add_argument("--ready-delay", type=float, default=0.5)
    ap.add_argument("--no-usage", action="store_true")
    ap.add_argument("--mode", choices=["ok", "crash", "unsupported", "hang"], default="ok")
    args = ap.parse_args()
    if args.mode == "crash":
        print("ggml_cuda: CUDA error: out of memory while allocating KV cache", file=sys.stderr)
        sys.exit(1)
    if args.mode == "unsupported":
        print("error: unrecognized arguments: --not-a-real-flag", file=sys.stderr)
        sys.exit(2)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args))
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    main()
