"""Standalone simulated llama-server used only by lifecycle tests."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def command(*arguments: str) -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, *arguments]
    return [sys.executable, __file__, *arguments]


def record(kind: str, **fields: object) -> None:
    target = os.environ.get("VASTARMORAI_FAKE_RECORD_FILE")
    if target:
        with Path(target).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"kind": kind, "pid": os.getpid(), **fields}) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--fake-fail", action="store_true")
    parser.add_argument("--fake-child", action="store_true")
    parser.add_argument("--fake-grandchild", action="store_true")
    parser.add_argument("--fake-spawn-child", action="store_true")
    parser.add_argument("--fake-exit-after", type=float, default=0)
    parser.add_argument("--fake-delay", type=float, default=0)
    parser.add_argument("--fake-bad-ui", action="store_true")
    args, _ = parser.parse_known_args()
    if args.fake_child or args.fake_grandchild:
        record("grandchild" if args.fake_grandchild else "child")
        if args.fake_child:
            subprocess.Popen(command("--fake-grandchild"), stdin=subprocess.DEVNULL)
        while True:
            time.sleep(0.1)
    record("server", arguments=sys.argv[1:], noUiEnvironment=os.environ.get("LLAMA_ARG_NO_UI"),
           homeHandoff=os.environ.get("_VASTARMORAI_HOME_HANDOFF"))
    print("fake llama stdout", flush=True)
    print("fake llama stderr", file=sys.stderr, flush=True)
    if args.fake_fail:
        return 17
    if args.fake_spawn_child:
        subprocess.Popen(command("--fake-child"), stdin=subprocess.DEVNULL)
    if args.fake_delay:
        time.sleep(args.fake_delay)
    if args.fake_exit_after:
        timer = threading.Timer(args.fake_exit_after, lambda: os._exit(19))
        timer.daemon = True
        timer.start()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] == "/health":
                body, content_type = b'{"status":"ok"}', "application/json"
            else:
                body = (b"not an HTML document" if args.fake_bad_ui else
                        b"<!doctype html><html><head><title>fake</title></head><body>fake llama</body></html>")
                content_type = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_: object) -> None:
            pass

    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.serve_forever(poll_interval=0.1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
