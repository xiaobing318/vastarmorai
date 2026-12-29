"""Keep each original's retry budget and restrictions apart from the active website cursor."""

from . import official_wait


_INVALID = "官网历史限制与原件不匹配，请保留原库"


def _remember(db, path, value, data):
    from . import official_understanding as worker

    origin, binding = value.get("_origin"), value.get("binding")
    if not isinstance(origin, str) or not isinstance(binding, str):
        return
    # Changing the attachment is not a manual retry. Restore the budget only
    # when the ordered original, layout and authorized round still match.
    row = worker._park(data, (origin, binding))
    if not row:
        return
    db.execute("CREATE TABLE IF NOT EXISTS official_source_holds("
               "path TEXT,origin TEXT,data TEXT NOT NULL,PRIMARY KEY(path,origin)) STRICT")
    db.execute("INSERT INTO official_source_holds VALUES(?,?,?)", (path, origin, row))


def checked(data, origin):
    from . import official_understanding as worker

    value = worker._restore(data)
    if (value.get("_origin") != origin or not isinstance(value.get("binding"), str)
            or not isinstance(value.get("_round"), str)
            or value.get("_layoutKey") != official_wait.layout_key(origin)
            or worker._park(data, (origin, value["binding"])) != data.decode()):
        raise ValueError(_INVALID)
    return value


def select(db, path, identities):
    """Move limits and select the matching cursor in the same queue transaction."""
    from . import official_understanding as worker

    origin = identities[0] if identities else None
    current = db.execute("SELECT CAST(data AS BLOB) FROM official_drafts WHERE path=?", (path,)).fetchone()
    if current:
        official_wait.require_writable(db, path)
        previous = worker._restore(current[0])
        if origin is not None and previous.get("_origin") == origin:
            return current[0]
        _remember(db, path, previous, current[0])
        db.execute("DELETE FROM official_drafts WHERE path=?", (path,))
    if origin is None or not db.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='official_source_holds'").fetchone():
        return None
    row = db.execute("SELECT CAST(data AS BLOB) FROM official_source_holds WHERE path=? AND origin=?",
                     (path, origin)).fetchone()
    if not row:
        return None
    if checked(row[0], origin)["binding"] != identities[1]:
        raise ValueError(_INVALID)
    db.execute("INSERT INTO official_drafts VALUES(?,?)", (path, row[0].decode()))
    db.execute("DELETE FROM official_source_holds WHERE path=? AND origin=?", (path, origin))
    return row[0]
