from __future__ import annotations

import asyncio
import os
from threading import Event

import httpx
import pytest

from vastarmorai_service_manager import admin, admin_auth, admin_logs, installation, state
from vastarmorai_service_manager.admin_auth import API_PATH
from vastarmorai_service_manager.admin_logs import RunLogs
from vastarmorai_service_manager.logging_utils import close_logger, create_role_logger


ORIGIN = "http://127.0.0.1:31811"
LOGS = API_PATH + "/logs"
RUN = "3d" * 16
INSTANCES = ("vastarmorai-mcp-materials", "vastarmorai-mcp-materials-2")
PAGE_BYTES = 64 * 1024


@pytest.fixture
async def reader(tmp_path, monkeypatch):
    monkeypatch.setattr(admin_auth, "PASSWORD_ITERATIONS", 20)
    monkeypatch.setenv("VASTARMORAI_HOME", str(tmp_path / "user"))
    config = installation.initialize()
    root = state.paths().state / "logs"
    logger = create_role_logger(root, RUN, "supervisor", {})
    logger.info("manager started")
    close_logger(logger)
    app = admin.create_admin_app(object(), config, state.data_dir(config), 31811,
                                 tmp_path, logs=RunLogs(root, RUN, INSTANCES, 3))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN,
                                 headers={"Origin": ORIGIN}) as client:
        login = await client.post(API_PATH + "/login", json={"password": "xbyang"})
        client.headers["X-CSRF-Token"] = login.raise_for_status().json()["csrfToken"]
        yield client, root / RUN


def file_url(source="supervisor", generation=0):
    return f"{LOGS}/{source}/files/{generation}"


async def sources(client):
    catalog = (await client.get(LOGS)).raise_for_status().json()
    assert catalog["runId"] == RUN
    return {source["id"]: source["files"] for source in catalog["sources"]}


async def page(client, identity, *, source="supervisor", generation=0, **cursor):
    response = await client.get(file_url(source, generation), params={"identity": identity, **cursor})
    result = response.raise_for_status().json()
    assert result["identity"] == identity
    assert len(result["text"].encode("utf-8")) <= PAGE_BYTES
    return result


async def test_log_requests_require_a_current_local_session(reader):
    client, _ = reader
    response = await client.get(LOGS)
    assert response.status_code == 200
    assert "no-store" in response.headers["cache-control"]
    assert (await client.get(LOGS, headers={"Host": "localhost:31810"})).status_code == 403
    (await client.post(API_PATH + "/logout", json={})).raise_for_status()
    for path in (LOGS, file_url()):
        result = await client.get(path)
        assert result.status_code == 401
        assert result.json()["error"] == "login_required"


@pytest.mark.skipif(os.name != "nt", reason="Tests Windows directory sharing.")
async def test_run_directory_is_pinned_without_blocking_child_rollover(reader):
    _, directory = reader
    logs = RunLogs(directory.parent, RUN, INSTANCES, 3)
    renamed = directory.with_name("retired-run")
    with logs._run():
        with pytest.raises(PermissionError):
            directory.rename(renamed)
        current = directory / "supervisor.log"
        current.rename(directory / "supervisor.log.1")
        current.write_bytes(b"new current file")
    directory.rename(renamed)
    assert (renamed / "supervisor.log").read_bytes() == b"new current file"


@pytest.mark.skipif(os.name != "nt", reason="Tests Windows file sharing.")
async def test_exclusive_backup_does_not_hide_readable_logs(reader):
    import _winapi

    client, directory = reader
    backup = directory / "gateway.log.1"
    backup.write_bytes(b"archived gateway message")
    handle = _winapi.CreateFile(str(backup), _winapi.GENERIC_READ, 0, 0, _winapi.OPEN_EXISTING, 0, 0)
    try:
        listing = await sources(client)
        supervisor = listing["supervisor"][0]["identity"]
        assert "manager started" in (await page(client, supervisor))["text"]
        previous = listing["gateway"][0]["identity"]
        denied = await client.get(file_url("gateway", 1), params={"identity": previous})
        assert denied.status_code == 503
    finally:
        _winapi.CloseHandle(handle)
    assert (await page(client, previous, source="gateway", generation=1))["text"] == "archived gateway message"


@pytest.mark.parametrize("boundary", ["marker", "run-directory"])
async def test_reader_requires_its_marked_direct_run_directory(reader, tmp_path, boundary):
    client, directory = reader
    identity = (await sources(client))["supervisor"][0]["identity"]
    if boundary == "marker":
        marker = directory / ".vastarmorai-log-run.json"
        marker.write_text('{"runId":"different"}', encoding="utf-8")
    else:
        # Same marker and files, but the formerly trusted directory has become a junction.
        moved = directory.rename(tmp_path / "moved-run")
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(moved), str(directory))
        else:
            directory.symlink_to(moved, target_is_directory=True)
    response = await client.get(file_url(), params={"identity": identity})
    assert response.status_code in (404, 409, 503)
    assert "manager started" not in response.text


async def test_nonregular_entries_are_not_offered_as_log_files(reader, tmp_path):
    client, directory = reader
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.txt").write_bytes(b"unrelated directory")
    entry = directory / "gateway.log"
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(entry))
    else:
        entry.symlink_to(outside / "private.txt")
    assert (await sources(client))["gateway"] == []
    assert (outside / "private.txt").read_bytes() == b"unrelated directory"


async def test_catalog_is_scoped_to_one_run_and_lists_real_files_per_instance(reader):
    client, directory = reader
    other = create_role_logger(directory.parent, "21" * 16, "launcher", {})
    other.info("different installation")
    close_logger(other)
    first, second = INSTANCES
    for name in (first + ".log", first + ".log.2", first + ".log.1", first + ".log.4",
                 first + ".log.01", "foreign.log", "llama.log.1.tmp"):
        (directory / name).write_text(name, encoding="utf-8")
    listing = await sources(client)
    assert set(listing) == {"launcher", "supervisor", "gateway", "llama", first, second}
    assert listing["launcher"] == listing["llama"] == listing[second] == []
    assert [(f["name"], f["generation"]) for f in listing[first]] == [
        (first + ".log", 0), (first + ".log.1", 1), (first + ".log.2", 2),
    ]
    assert len({f["identity"] for f in listing[first]}) == 3
    for source, generation in (("foreign", 0), ("launcher", 0), (first, 4), (second, 0)):
        response = await client.get(file_url(source, generation), params={"identity": listing[first][0]["identity"]})
        assert response.status_code in (400, 404)
    (directory / (second + ".log")).write_text("second instance", encoding="utf-8")
    current = (await sources(client))[second][0]
    assert (await page(client, current["identity"], source=second))["text"] == "second instance"


async def test_tail_and_paging_round_trip_utf8_crlf_and_long_line(reader):
    client, directory = reader
    path = directory / "supervisor.log"
    long_line = "长🔧" * 24000
    lines = [f"第{i}行  <span>原文</span>\r\n" for i in range(260)]
    content = "完整首行\r\n" + long_line + "\r\n" + "".join(lines)
    path.write_bytes(content.encode("utf-8"))
    identity = (await sources(client))["supervisor"][0]["identity"]
    last = await page(client, identity)
    assert last["text"] == "".join(lines[-200:])
    assert last["hasEarlier"] and not last["hasLater"]
    current = last
    parts = [last["text"]]
    while current["hasEarlier"]:
        current = await page(client, identity, before=current["before"])
        assert current["text"]
        parts.append(current["text"])
        assert len(parts) < 12
    assert "".join(reversed(parts)) == content
    parts = [current["text"]]
    while current["hasLater"]:
        current = await page(client, identity, after=current["after"])
        assert current["text"]
        parts.append(current["text"])
        assert len(parts) < 12
    assert "".join(parts) == content
    assert (await page(client, identity, after=current["after"]))["text"] == ""


async def test_live_cursor_handles_split_character_and_crlf_at_eof(reader):
    client, directory = reader
    path = directory / "supervisor.log"
    path.write_bytes(b"")
    identity = (await sources(client))["supervisor"][0]["identity"]
    current = await page(client, identity)
    assert current["text"] == "" and not current["hasEarlier"] and not current["hasLater"]
    appended = []
    # The log writer can flush between these reads. A reader must not replace the
    # first half of a four-byte UTF-8 scalar or turn one CRLF into two newlines.
    encoded = "例🔧".encode()
    for fragment in (encoded[:-2], encoded[-2:] + b"\r", b"\n  done"):
        with path.open("ab") as stream:
            stream.write(fragment)
        current = await page(client, identity, after=current["after"])
        appended.append(current["text"])
    assert "".join(appended) == "例🔧\r\n  done"


async def test_initial_tail_inside_one_oversize_line_can_recover_its_prefix(reader):
    client, directory = reader
    content = "中文🔧" * 12000
    (directory / "supervisor.log").write_bytes(content.encode())
    identity = (await sources(client))["supervisor"][0]["identity"]
    suffix = await page(client, identity)
    assert suffix["hasEarlier"] and not suffix["hasLater"]
    assert suffix["text"] and content.endswith(suffix["text"])
    prefix = await page(client, identity, before=suffix["before"])
    assert not prefix["hasEarlier"]
    assert prefix["text"] + suffix["text"] == content


async def test_malformed_launcher_utf8_is_decoded_consistently_across_pages(reader):
    client, directory = reader
    # Each sequence is one invalid UTF-8 prefix followed by a valid ASCII byte.
    # It straddles the 64 KiB boundary in a different place for each direction.
    raw = bytes.fromhex("e2 82 58") * 40000
    expected = raw.decode("utf-8", errors="replace")
    (directory / "launcher.log").write_bytes(raw)
    identity = (await sources(client))["launcher"][0]["identity"]

    async def read(**cursor):
        response = await client.get(file_url("launcher"), params={"identity": identity, **cursor})
        return response.raise_for_status().json()

    current = await read()
    chunks = [current["text"]]
    while current["hasEarlier"]:
        current = await read(before=current["before"])
        assert current["text"]
        chunks.append(current["text"])
        assert len(chunks) < 6, "Backward paging did not finish"
    assert "".join(reversed(chunks)) == expected
    current = await read(after=current["before"])
    chunks = [current["text"]]
    while current["hasLater"]:
        current = await read(after=current["after"])
        assert current["text"]
        chunks.append(current["text"])
        assert len(chunks) < 6, "Forward paging did not finish"
    assert "".join(chunks) == expected


async def test_truncate_regrow_with_identical_size_and_cursor_suffix(reader):
    client, directory = reader
    active = directory / "supervisor.log"
    footer = b"repeatable shutdown status ok " * 3 + b"\n"
    active.write_bytes(b"A" * 90 + footer)
    original = active.stat()
    identity = (await sources(client))["supervisor"][0]["identity"]
    cursor = (await page(client, identity))["after"]
    with active.open("r+b") as writer:
        writer.truncate(0)
        writer.write(b"B" * 90 + footer)
    rewritten = active.stat()
    assert os.path.samestat(original, rewritten)
    assert original.st_size == rewritten.st_size
    assert active.read_bytes()[-32:] == footer[-32:]
    response = await client.get(file_url(), params={"identity": identity, "after": cursor})
    assert response.status_code == 409 and response.json()["error"] == "log_file_changed"


async def test_same_size_rewrite_between_unchanged_cursor_anchors(reader):
    client, directory = reader
    active = directory / "supervisor.log"
    header = b"always the same startup status / " * 3
    active.write_bytes(header + b"worker diagnostics A\n")
    identity = (await sources(client))["supervisor"][0]["identity"]
    initial = await page(client, identity)
    footer = b"repeatable status: service ready\n" * 3
    with active.open("ab") as writer:
        writer.write(footer)
    appended = await page(client, identity, after=initial["after"])
    assert appended["text"] == footer.decode("ascii")

    original = active.stat()
    with active.open("r+b") as writer:
        writer.truncate(0)
        writer.write(header + b"worker diagnostics B\n" + footer)
    os.utime(active, ns=(original.st_atime_ns, original.st_mtime_ns + 2_000_000_000))
    rewritten = active.stat()
    assert os.path.samestat(original, rewritten) and original.st_size == rewritten.st_size
    response = await client.get(file_url(), params={"identity": identity, "after": appended["after"]})
    assert response.status_code == 409 and response.json()["error"] == "log_file_changed"

    # The earlier boundary itself still exists after truncation. It must not
    # reopen a stale snapshot just because that offset remains within the file.
    refreshed = await page(client, identity)
    with active.open("r+b") as writer:
        writer.truncate(rewritten.st_size - 1)
    response = await client.get(file_url(), params={"identity": identity, "after": refreshed["before"]})
    assert response.status_code == 409 and response.json()["error"] == "log_file_changed"


async def test_stale_backup_and_truncate_regrow_cursors_are_detected(reader):
    client, directory = reader
    active = directory / "supervisor.log"
    backup = directory / "supervisor.log.1"
    backup.write_bytes(b"older contents\n")
    backup_id = (await sources(client))["supervisor"][1]["identity"]
    active_id = (await sources(client))["supervisor"][0]["identity"]
    tail = await page(client, active_id)
    # Same open-file identity, but overwritten between successive polls and
    # already longer than the saved offset.
    active.write_bytes(b"new history " * 100 + b"\n")
    changed = await client.get(file_url(), params={"identity": active_id, "after": tail["after"]})
    assert changed.status_code == 409 and changed.json()["error"] == "log_file_changed"
    backup.rename(directory / "supervisor.log.2")
    active.rename(backup)
    response = await client.get(file_url(generation=1), params={"identity": backup_id})
    assert response.status_code == 409 and response.json()["error"] == "log_file_changed"
    active.write_bytes(b"fresh logfile\n")
    response = await client.get(file_url(), params={"identity": active_id, "after": tail["after"]})
    assert response.status_code == 409
    backup.unlink()
    response = await client.get(file_url(generation=1), params={"identity": backup_id})
    assert response.status_code == 404 and response.json()["error"] == "log_file_missing"


async def test_bad_cursor_and_overlapping_directions_are_rejected(reader):
    client, _ = reader
    identity = (await sources(client))["supervisor"][0]["identity"]
    initial = await page(client, identity)
    for params in ({}, {"identity": identity, "before": "x" * 8192},
                   {"identity": identity, "after": initial["after"], "before": initial["before"]}):
        result = await client.get(file_url(), params=params)
        assert result.status_code == 400, result.text


@pytest.mark.parametrize("mutation", ["rewrite", "rotate"])
async def test_backup_identity_during_page_read(reader, monkeypatch, mutation):
    client, directory = reader
    backup = directory / "supervisor.log.1"
    backup.write_bytes(b"old backup\n")
    original = backup.stat()
    identity = (await sources(client))["supervisor"][1]["identity"]
    entered, release = Event(), Event()
    original_read = admin_logs._read

    def hold_first_read(stream, start, stop):
        if not entered.is_set():
            entered.set()  # The reader has already opened and identified the file.
            assert release.wait(timeout=10), "Timed out waiting for the backup writer"
        return original_read(stream, start, stop)

    with monkeypatch.context() as patch:
        patch.setattr(admin_logs, "_read", hold_first_read)
        request = asyncio.create_task(client.get(file_url(generation=1), params={"identity": identity}))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            if mutation == "rotate":
                backup.rename(directory / "supervisor.log.2")
            backup.write_bytes(b"new backup\n")
            # Explicitly advance mtime even on filesystems with a coarse clock.
            os.utime(backup, ns=(original.st_atime_ns, original.st_mtime_ns + 2_000_000_000))
        finally:
            release.set()
            response = await request
    if mutation == "rewrite":
        assert response.status_code == 409 and response.json()["error"] == "log_file_changed"
    else:
        assert response.raise_for_status().json()["text"] == "old backup\n"
    replacement = (await sources(client))["supervisor"][1]["identity"]
    assert replacement != identity
    assert (await page(client, replacement, generation=1))["text"] == "new backup\n"


async def test_writer_can_rotate_while_reader_holds_the_file_open(reader, monkeypatch):
    client, directory = reader
    logger = create_role_logger(directory.parent, RUN, "gateway", {"backupCount": 3})
    entered, release = Event(), Event()
    try:
        logger.info("before rotation")
        identity = (await sources(client))["gateway"][0]["identity"]
        real_stat = os.fstat
        expected = real_stat(logger.handlers[0].stream.fileno())

        def hold_reader(fd):
            stat_info = real_stat(fd)
            if os.path.samestat(stat_info, expected) and not entered.is_set():
                entered.set()
                assert release.wait(timeout=10), "Timed out waiting for concurrent rotation"
            return stat_info

        # Pin the overlap at the real handle, instead of depending on timing
        # or running many iterations in hopes of detecting a Windows sharing error.
        monkeypatch.setattr(os, "fstat", hold_reader)
        request = asyncio.create_task(client.get(file_url("gateway"), params={"identity": identity}))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            logger.handlers[0].doRollover()
            logger.info("after rotation")
        finally:
            release.set()
            response = await request
        assert response.status_code in (200, 409)
        if response.status_code == 200:
            assert "before rotation" in response.json()["text"]
            assert "after rotation" not in response.json()["text"]
        current, previous = (await sources(client))["gateway"]
        assert current["identity"] != identity and previous["generation"] == 1
        assert "after rotation" in (await page(client, current["identity"], source="gateway"))["text"]
        assert "before rotation" in (await page(client, previous["identity"], source="gateway", generation=1))["text"]
    finally:
        close_logger(logger)
