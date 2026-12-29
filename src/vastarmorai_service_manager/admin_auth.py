"""Local admin credentials and short-lived, process-local browser sessions."""
from __future__ import annotations

import hashlib
import hmac
import logging
import math
import os
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from vastarmorai_mcp_runtime.paths import checked_path

from . import admin_setup, state


COOKIE_NAME = "vastarmorai_admin_session"
API_PATH = "/vastarmorai/admin/api"
SESSION_SECONDS = 8 * 60 * 60
PASSWORD_ITERATIONS = 600_000
MAX_FAILURES = 8
MAX_RENEWALS = 8
ATTEMPT_WINDOW = 60
SETUP_SECONDS = 15 * 60
# For detecting old installations only. Never create or accept this credential.
_LEGACY_PASSWORD = b"xbyang"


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


def _new_password(value: object) -> bytes:
    raw = _password_bytes(value)
    if not isinstance(value, str) or len(value) < 15 or raw == _LEGACY_PASSWORD:
        raise AdminError(400, "invalid_password")
    return raw


def _digest(password: bytes, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password, salt, PASSWORD_ITERATIONS)


def _reserve_attempt(attempts: deque[tuple[float, object]], limit: int) -> tuple[float, object]:
    """Reserve under the lock that protects this operation's sliding window."""
    ticket = (time.monotonic(), object())
    while attempts and attempts[0][0] <= ticket[0] - ATTEMPT_WINDOW:
        attempts.popleft()
    if len(attempts) >= limit:
        raise AdminError(429, "too_many_attempts")
    attempts.append(ticket)
    return ticket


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
    _revoked: threading.Event = field(default_factory=threading.Event, init=False, repr=False, compare=False)

    @property
    def active(self) -> bool:
        """Recheck this exact session without extending it or waiting for credential I/O."""
        return self.expires > time.monotonic() and not self._revoked.is_set()


class AdminAuth:
    def __init__(self, directory: Path, *, run_directory: Path | None = None):
        self.path = checked_path(directory.absolute() / "admin-auth.json")
        self._lock = threading.Lock()
        self._setup_lock = threading.Lock()
        self._sessions: dict[str, Session] = {}
        self._attempts: deque[tuple[float, object]] = deque()
        self._renewals: deque[tuple[float, object]] = deque()
        self._code_path = run_directory.absolute() / admin_setup.CODE_NAME if run_directory else None
        self._code_file: os.stat_result | None = None
        self._code_digest: bytes | None = None
        self._deadline = 0.0
        # The supervisor owns this configuration exclusively throughout its lifetime.
        try:
            raw = state.read_json(self.path)
            credential = None if raw is None else Credential.parse(raw)
        except (KeyError, TypeError, ValueError, UnicodeError):
            raise ValueError(f"Invalid admin credential file: {self.path}，请恢复备份") from None
        if credential and hmac.compare_digest(_digest(_LEGACY_PASSWORD, credential.salt), credential.digest):
            credential = None
        self._credential = credential
        self._initial = raw if credential is None else None
        if credential is None and self._code_path:
            self._issue_code()

    def _discard_code(self) -> None:
        self._code_digest = None
        if self._code_file and self._code_path:
            admin_setup.discard(self._code_path, self._code_file)
        self._code_file = None

    def close(self) -> None:
        with self._setup_lock:
            self._discard_code()

    def _issue_code(self) -> None:
        assert self._code_path is not None
        code = secrets.token_urlsafe(32)
        try:
            self._code_file = admin_setup.publish(self._code_path, code)
        except (OSError, ValueError):
            self._discard_code()
            logging.getLogger(__name__).warning("管理功能已锁定，请修复运行目录权限并重启")
            return
        self._code_digest = hashlib.sha256(code.encode("ascii")).digest()
        self._deadline = time.monotonic() + SETUP_SECONDS

    def _setup_status(self) -> dict:
        location = None
        remaining = 0
        if self._code_path and self._code_digest:
            # Return only state/<profile>/<run>/admin-setup.code, never its contents.
            location = "/".join(self._code_path.parts[-4:])
            remaining = max(0, math.ceil(self._deadline - time.monotonic()))
        return {"setupRequired": self._credential is None, "codePath": location,
                "expiresInSeconds": remaining, "expired": location is not None and remaining == 0}

    def setup_status(self) -> dict:
        with self._setup_lock:
            return self._setup_status()

    def renew_setup(self) -> dict:
        with self._setup_lock:
            # Count every renewal POST, including duplicate tabs. Never consume
            # a verification attempt or rotate a code that is still valid.
            _reserve_attempt(self._renewals, MAX_RENEWALS)
            if self._code_digest and time.monotonic() >= self._deadline:
                self._issue_code()
            return self._setup_status()

    def setup(self, code: object, password: object) -> None:
        # Only a valid code can start password derivation. Serialize it with
        # renewal and shutdown, leaving unrelated browser requests responsive.
        with self._setup_lock:
            if self._credential is not None:
                raise AdminError(409, "setup_complete")
            if not self._code_digest or not self._code_file or not self._code_path:
                raise AdminError(503, "setup_unavailable")
            if time.monotonic() >= self._deadline:
                raise AdminError(409, "setup_expired")
            with self._lock:
                ticket = _reserve_attempt(self._attempts, MAX_FAILURES)
            if (not isinstance(code, str) or not code.isascii()
                    or not hmac.compare_digest(hashlib.sha256(code.encode("ascii")).digest(), self._code_digest)):
                raise AdminError(400, "invalid_setup_code")
            with self._lock:
                self._attempts.remove(ticket)
            updated = Credential.create(_new_password(password))
            if time.monotonic() >= self._deadline:
                raise AdminError(409, "setup_expired")
            try:
                admin_setup.check_identity(self._code_path, self._code_file)
            except (OSError, ValueError):
                self._discard_code()
                raise AdminError(503, "setup_unavailable") from None
            if state.read_json(self.path) != self._initial:
                raise AdminError(503, "credential_write_failed")
            state.write_json(self.path, updated.serialize())
            self._discard_code()
            self._initial = None
            with self._lock:
                self._credential = updated
                self._revoke_all()
                self._attempts.clear()

    def _revoke(self, token: str) -> None:
        # Called under _lock. In-flight responses hold the session, never its cookie.
        if session := self._sessions.get(token):
            session._revoked.set()
            del self._sessions[token]

    def _revoke_all(self) -> None:
        for session in self._sessions.values():
            session._revoked.set()
        self._sessions.clear()

    def session(self, token: str | None) -> Session | None:
        if not token:
            return None
        with self._lock:
            session = self._sessions.get(token)
            if session and not session.active:
                self._revoke(token)
                return None
            return session

    def _check_password(self, value: object) -> Credential:
        raw = _password_bytes(value)
        with self._lock:
            credential = self._credential
            if credential is None:
                raise AdminError(403, "setup_required")
            ticket = _reserve_attempt(self._attempts, MAX_FAILURES)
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
            for key, session in tuple(self._sessions.items()):
                if session.expires <= now:
                    self._revoke(key)
            if len(self._sessions) >= 128:
                self._revoke(next(iter(self._sessions)))
            token = secrets.token_urlsafe(32)
            self._revoke(token)
            session = Session(secrets.token_urlsafe(32), now + SESSION_SECONDS)
            self._sessions[token] = session
            return token, session

    def logout(self, token: str | None) -> None:
        if token:
            with self._lock:
                self._revoke(token)

    def change_password(self, token: str, current: object, new: object) -> None:
        raw = _new_password(new)
        verified = self._check_password(current)
        updated = Credential.create(raw)
        with self._lock:
            session = self._sessions.get(token)
            if verified is not self._credential or not session or not session.active:
                raise AdminError(401, "login_required")
            state.write_json(checked_path(self.path), updated.serialize())
            self._credential = updated
            self._revoke_all()
