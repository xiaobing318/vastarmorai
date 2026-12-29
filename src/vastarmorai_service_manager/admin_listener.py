"""Serve the loopback administration app on a supervisor-owned socket."""

from __future__ import annotations

import socket
import threading
import time

import uvicorn

from .supervisor_shutdown import remaining


class AdminListener:
    def __init__(self, app, listener: socket.socket):
        self.listener = listener
        self.server = uvicorn.Server(uvicorn.Config(
            app, log_config=None, access_log=False, proxy_headers=False, server_header=False,
            timeout_graceful_shutdown=2,
        ))
        self.thread = threading.Thread(
            target=self.server.run, kwargs={"sockets": [listener]}, name="vastarmorai-admin",
            daemon=True,
        )

    def start(self, timeout: float) -> None:
        self.thread.start()
        deadline = time.monotonic() + timeout
        while self.thread.is_alive() and not self.server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        if not self.server.started:
            raise RuntimeError("管理服务未能启动")

    def stop(self, deadline: float | None = None) -> None:
        self.server.should_exit = True
        try:
            if self.thread.ident is not None:
                self.thread.join(remaining(deadline, 5))
                if self.thread.is_alive():
                    self.server.force_exit = True
                    self.thread.join(remaining(deadline, 2))
        finally:
            self.listener.close()
