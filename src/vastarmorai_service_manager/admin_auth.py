"""Local admin credentials and short-lived, process-local browser sessions."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from vastarmorai_mcp_runtime.paths import checked_path

from . import state


COOKIE_NAME = "vastarmorai_admin_session"
API_PATH = "/vastarmorai/admin/api"
SESSION_SECONDS = 8 * 60 * 60
PASSWORD_ITERATIONS = 600_000
MAX_FAILURES = 8
ATTEMPT_WINDOW = 60


class AdminError(Exception):
    def __init__(self, status: int, code: str, detail: str | None = None):
        super().__init__(code)
        self.status = status
        self.code = code
        self.detail = detail


def _password_bytes(value: object) -> bytes:
    try:
        raw = value.encode("utf-8") if isinstance(value, str) else b""
    except UnicodeError:
        raw = b""
    if not 1 <= len(raw) <= 1024:
        raise AdminError(400, "invalid_password")
    return raw


def _digest(password: bytes, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password, salt, PASSWORD_ITERATIONS)


@dataclass(frozen=True)
class Credential:
    salt: bytes
    digest: bytes

    @classmethod
    def create(cls, password: bytes) -> Credential:
        salt = secrets.token_bytes(16)
        return cls(salt, _digest(password, salt))

    def serialize(self) -> dict:
        return {"algorithm": "pbkdf2-sha256", "iterations": PASSWORD_ITERATIONS,
                "salt": self.salt.hex(), "digest": self.digest.hex()}

    @classmethod
    def parse(cls, raw: dict) -> Credential:
        if raw.get("algorithm") != "pbkdf2-sha256" or raw.get("iterations") != PASSWORD_ITERATIONS:
            raise ValueError
        salt, digest = bytes.fromhex(raw["salt"]), bytes.fromhex(raw["digest"])
        if len(salt) != 16 or len(digest) != 32:
            raise ValueError
        return cls(salt, digest)


@dataclass(frozen=True)
class Session:
    csrf: str
    expires: float


class AdminAuth:
    def __init__(self, directory: Path):
        self.path = checked_path(directory.absolute() / "admin-auth.json")
        self._lock = threading.Lock()
        self._sessions: dict[str, Session] = {}
        self._attempts: deque[tuple[float, object]] = deque()
        # The supervisor owns this configuration exclusively throughout its lifetime.
        try:
            raw = state.read_json(self.path)
            if raw is None:
                self._credential = Credential.create(b"xbyang")
                state.write_json(self.path, self._credential.serialize())
            else:
                self._credential = Credential.parse(raw)
        except (KeyError, TypeError, ValueError, UnicodeError):
            raise ValueError(f"Invalid admin credential file: {self.path}") from None

    def session(self, token: str | None) -> Session | None:
        if not token:
            return None
        with self._lock:
            session = self._sessions.get(token)
            if session and session.expires <= time.monotonic():
                self._sessions.pop(token, None)
                return None
            return session

    def _check_password(self, value: object) -> Credential:
        raw = _password_bytes(value)
        ticket = (time.monotonic(), object())
        with self._lock:
            while self._attempts and self._attempts[0][0] <= ticket[0] - ATTEMPT_WINDOW:
                self._attempts.popleft()
            if len(self._attempts) >= MAX_FAILURES:
                raise AdminError(429, "too_many_attempts")
            self._attempts.append(ticket)
            credential = self._credential
        if not hmac.compare_digest(_digest(raw, credential.salt), credential.digest):
            raise AdminError(401, "invalid_credentials")
        with self._lock:
            if ticket in self._attempts:
                self._attempts.remove(ticket)
        return credential

    def login(self, password: object) -> tuple[str, Session]:
        credential = self._check_password(password)
        now = time.monotonic()
        with self._lock:
            if credential is not self._credential:
                raise AdminError(401, "invalid_credentials")
            self._sessions = {k: s for k, s in self._sessions.items() if s.expires > now}
            if len(self._sessions) >= 128:
                del self._sessions[next(iter(self._sessions))]
            token = secrets.token_urlsafe(32)
            session = Session(secrets.token_urlsafe(32), now + SESSION_SECONDS)
            self._sessions[token] = session
            return token, session

    def logout(self, token: str | None) -> None:
        if token:
            with self._lock:
                self._sessions.pop(token, None)

    def change_password(self, token: str, current: object, new: object) -> None:
        raw = _password_bytes(new)
        verified = self._check_password(current)
        updated = Credential.create(raw)
        with self._lock:
            session = self._sessions.get(token)
            if verified is not self._credential or not session or session.expires <= time.monotonic():
                raise AdminError(401, "login_required")
            state.write_json(checked_path(self.path), updated.serialize())
            self._credential = updated
            self._sessions.clear()
