"""Bound read-only observation retries at publication cutovers. Never replay a mutation."""
import sqlite3
import time

import httpx


def _stale(exc):
    if exc.request.method != "GET":
        return False
    expected = {409: "stale_revision", 503: "materials_unavailable"}.get(exc.response.status_code)
    if expected is None:
        return False
    try:
        result = exc.response.json()
    except (ValueError, UnicodeError):
        return False
    return isinstance(result, dict) and result.get("error") == expected


def snapshot(read, *args):
    """Repeat the entire read so observations separated by a write are not mixed."""
    for wait in (.1, .2, .4, .8, 1, 1, 0):
        try:
            return read(*args)
        except sqlite3.OperationalError as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 255
            if not wait or code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
        except httpx.HTTPStatusError as exc:
            if not wait or not _stale(exc):
                raise
        time.sleep(wait)


def diagnostic(error, module):
    """Keep the failing check location without leaking raw SQL, paths, URLs or answer content."""
    row, trace = 0, error.__traceback__
    while trace:
        frame = trace.tb_frame
        if frame.f_globals.get("__name__") == module and (not row or frame.f_code.co_name != "_require"):
            row = trace.tb_lineno
        trace = trace.tb_next
    details = {"checkLine": row}
    if isinstance(error, httpx.HTTPStatusError):
        details["faultHTTP"] = error.response.status_code
    elif isinstance(error, sqlite3.Error):
        details["faultDatabase"] = getattr(error, "sqlite_errorcode", -1)
    elif isinstance(error, ValueError):
        details["faultValue"] = True
    elif isinstance(error, (KeyError, TypeError, IndexError)):
        details["faultShape"] = True
    elif isinstance(error, AssertionError):
        details["faultAssertion"] = True
    return details
