"""Upload windows cover incomplete transfers while a full session awaits publication."""

from types import SimpleNamespace

from tests.fixtures.session_archive import body, browser, header, manifest, message, packets, post, stage
from vastarmorai_service_manager import session_archive as archive


def test_verified_files_release_transfer_window_before_atomic_publication(tmp_path, monkeypatch):
    database = tmp_path / "sessions.sqlite3"
    window = 2 * archive.CHUNK
    monkeypatch.setattr(archive, "SOURCE_TRANSFER_LIMIT", window)
    monkeypatch.setattr(archive, "TOTAL_TRANSFER_LIMIT", window)
    records = {"header": header(), "message:u1": body(message("u1", "user", "Four attached files"))}
    links = []
    for index in range(4):
        key = f"original:attachment-{index}"
        records[key] = bytes([index + 1]) * (archive.CHUNK + 8192)
        links.append({"key": key, "messageId": "u1", "index": index,
                      "name": f"{index}.bin", "mime": "application/octet-stream"})
    assert sum(map(len, records.values())) > 2 * window
    with browser(database) as client:
        for key, contents in records.items():
            stage(client, 1, 1, {key: contents})
            # A lost last ACK replays exactly the same chunk and uses no quota.
            assert post(client, "chunk", packets(1, 1, key, contents)[-1]).is_success
            with archive.open_db(database) as db:
                assert db.execute("SELECT bytes FROM archive_batches").fetchone()[0] == 0
                assert db.execute("SELECT count(*) FROM archive_chunks").fetchone()[0] == 0
                assert db.execute("SELECT revision FROM archives").fetchone()[0] == 0
        assert post(client, "commit", manifest(1, 1, records, originals=links)).is_success
        with archive.open_db(database) as db:
            stored = {row["key"]: row["data"] for row in db.execute("SELECT key,data FROM archive_originals")}
            assert stored == {link["key"]: records[link["key"]] for link in links}
            assert db.execute("SELECT count(*) FROM archive_batches").fetchone()[0] == 0


def test_reserved_transfer_can_finish_and_unblock_other_partial_files(tmp_path, monkeypatch):
    database = tmp_path / "sessions.sqlite3"
    window = 2 * archive.CHUNK
    monkeypatch.setattr(archive, "SOURCE_TRANSFER_LIMIT", window)
    monkeypatch.setattr(archive, "TOTAL_TRANSFER_LIMIT", 2 * window)
    first = packets(1, 1, "original:a", b"a" * (archive.CHUNK + 3))
    second = packets(1, 1, "original:b", b"b" * (archive.CHUNK + 5))
    with browser(database) as client, browser(database, "03" * 32) as other:
        assert post(client, "chunk", first[0]).is_success
        refused = post(client, "chunk", second[0])
        assert refused.status_code == 429 and refused.json()["error"] == "archive_staging_full"
        # Another source can use the remaining half of the global transfer window.
        assert post(other, "chunk", second[0]).is_success
        assert post(other, "chunk", second[1]).is_success
        assert post(client, "chunk", first[1]).is_success
        assert post(client, "chunk", second[0]).is_success
        assert post(client, "chunk", second[1]).is_success
        with archive.open_db(database) as db:
            assert db.execute("SELECT sum(bytes) FROM archive_batches").fetchone()[0] == 0
            assert db.execute("SELECT count(*) FROM archive_files WHERE payload_id IS NOT NULL").fetchone()[0] == 3


def test_low_disk_is_retryable_without_charging_or_publishing(tmp_path, monkeypatch):
    database = tmp_path / "sessions.sqlite3"
    available = [0]
    monkeypatch.setattr(archive.shutil, "disk_usage", lambda _: SimpleNamespace(free=available[0]))
    packet = packets(1, 1, "header", header())[0]
    with browser(database) as client:
        refused = post(client, "chunk", packet)
        assert refused.status_code == 507 and refused.json()["error"] == "archive_disk_full"
        with archive.open_db(database) as db:
            assert db.execute("SELECT count(*) FROM archive_batches").fetchone()[0] == 0
        available[0] = 2 * 1024**3
        assert post(client, "chunk", packet).is_success
        assert post(client, "commit", manifest(1, 1, {"header": header()})).is_success
