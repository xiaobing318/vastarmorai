"""Decide whether a verified, loaded llama worker can be polled without waking it or logging slot data."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future
import ntpath
import os
from os import lstat
import posixpath
import re
import threading
from typing import TypeGuard


_WINDOWS = os.name == "nt"
_TRUE = ("1", "true", "on", "enabled")
_FALSE = ("0", "false", "off", "disabled")
_VERBOSITY = ("-lv", "--verbosity", "--log-verbosity")
_VERBOSE = ("-v", "--verbose", "--log-verbose", "--log-prompts-dir")
_SLEEP = "--sleep-idle-seconds"


def background_check[T](check: Callable[[], T]) -> Future[T]:
    """A stalled configuration mount must not occupy the usage loop's executor or block shutdown."""
    result = Future()

    def probe():
        if result.set_running_or_notify_cancel():
            try:
                result.set_result(check())
            except Exception as exc:
                result.set_exception(exc)

    threading.Thread(target=probe, name="resource-capability", daemon=True).start()
    return result


def allow_at_launch(env: Mapping[str, str]) -> bool:
    """Latch the implicit INI decision before native startup, even if the file later disappears."""
    try:
        return not background_check(lambda: external_config(env)).result(timeout=.1)
    except Exception:
        return False


def external_config(env: Mapping[str, str]) -> bool:
    """Check the native server's implicit config paths using metadata only.

    WPGVastarmorAI 3eedb032b common/arg.cpp loads both sets of INI files before
    parsing environment and CLI options. These settings need not appear in argv.
    """
    if not isinstance(env, Mapping) or not all(isinstance(key, str) for key in env):
        return True
    if _WINDOWS:
        paths = ntpath
        roots = [value for key, value in env.items() if key.upper() in ("PROGRAMDATA", "APPDATA") and value]
    else:
        paths = posixpath
        user = env.get("XDG_CONFIG_HOME")
        if not user:
            # llama falls back to getpwuid(getuid()) without HOME. The target uid
            # cannot be established from its environment alone.
            home = env.get("HOME")
            if not home or not isinstance(home, str):
                return True
            user = paths.join(home, ".config")
        roots = ["/etc", user]
    for root in roots:
        if not isinstance(root, str) or not paths.isabs(root):
            return True  # Relative paths depend on the target's working directory.
        for directory in ("llama.cpp", "llama"):
            try:
                lstat(paths.join(root, directory, "config.ini"))
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                return True
            return True
    return False


def _arguments(args: object) -> TypeGuard[list[str] | tuple[str, ...]]:
    return isinstance(args, (tuple, list)) and all(isinstance(arg, str) and "\0" not in arg for arg in args)


def _options(args: list[str] | tuple[str, ...]) -> Iterator[tuple[str, str]]:
    """Recognize both tokenized and joined options without modifying values or retaining the command line."""
    for i, arg in enumerate(args):
        if not arg.startswith("-"):
            continue
        name, joined, value = arg.partition("=")
        if name.startswith("--"):
            name = name.replace("_", "-")
        if not joined:
            value = args[i + 1] if i + 1 < len(args) else ""
            if name == "--slots" and (i + 1 == len(args) or re.match(r"^--?[a-zA-Z]", value)):
                value = "1"
        yield name, value


def _number(value: object) -> int | None:
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,10}", value):
        number = int(value)
        if number < 2**31:
            return number
    return None


def option(args: object, flags: tuple[str, str]) -> int | None:
    """Report an explicit positive context or slot count only if all spellings agree."""
    if _arguments(args):
        values = {_number(value) for name, value in _options(args) if name in flags}
        if len(values) == 1:
            return values.pop() or None
    return None


def _restriction(args: object, env: Mapping[str, str], *, worker: bool) -> str | None:
    if not _arguments(args) or not isinstance(env, Mapping):
        return "unverified"
    levels = set()
    slots = []
    sleep = []
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            return "unverified"
        key = key.upper() if _WINDOWS else key
        # common_arg::get_value_from_env treats even a negative flag set to "0" as a veto.
        if key == "LLAMA_ARG_NO_ENDPOINT_SLOTS":
            return "disabled"
        if key == "LLAMA_ARG_ENDPOINT_SLOTS":
            slots.append(value)
        elif key == "LLAMA_ARG_LOG_VERBOSITY":
            levels.add(_number(value))
        elif key == "LLAMA_SERVER_SLOTS_DEBUG" and _number(value) != 0:
            return "unsafe"

    for name, value in _options(args):
        if name == "--no-slots":
            return "disabled"
        if name == "--slots":
            slots.append(value)
        elif name == _SLEEP:
            sleep.append(value)
        elif name in _VERBOSE:
            return "unsafe"
        elif name in _VERBOSITY:
            levels.add(_number(value))
        elif name.startswith(("--sleep-idle", "--slots", "--no-slots", "--log-verb", "--verb", "-lv", "-v")):
            return "unverified"

    if any(value in _FALSE for value in slots):
        return "disabled"
    # At DEBUG, server-http.cpp can log the streamed chunks of a proxied slot response.
    if any(level is not None and level >= 5 for level in levels):
        return "unsafe"
    if None in levels or len(levels) > 1 or any(value not in _TRUE for value in slots):
        return "unverified"
    if any(_number(value) for value in sleep):
        return "sleep"
    if (worker and not sleep) or any(value != "-1" for value in sleep):
        return "unverified"
    return None


def restriction(router_args: list[str] | tuple[str, ...], worker_args: object,
                router_env: Mapping[str, str], worker_env: Mapping[str, str]) -> str | None:
    """Require explicit sleep opt-out on the worker. Either process can veto the probe."""
    return (_restriction(router_args, router_env, worker=False)
            or _restriction(worker_args, worker_env, worker=True))
