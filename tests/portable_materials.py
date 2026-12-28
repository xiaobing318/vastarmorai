"""Localize a disposable test export before using it as a working repository."""

from pathlib import Path

from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import portable


def localize(path: Path, target: Path | None = None) -> str:
    transfer = portable.inspect_file(path)
    before = database.head(path)
    previous = database.head(target) if target is not None else None
    uid = portable.prepare_import(path, target, sha256=transfer.sha256)
    with database.reader(path) as db:
        head = database.read_head(db)
        assert head.uuid == uid and uid != transfer.uuid
        # Reapplying a target veto can also advance the safety epoch.
        assert head.active == transfer.active and head.epoch > before.epoch
        assert not db.execute("SELECT 1 FROM transfer_manifest").fetchone()
    if target is not None:
        assert previous == database.head(target) and uid != previous.uuid
    return uid
