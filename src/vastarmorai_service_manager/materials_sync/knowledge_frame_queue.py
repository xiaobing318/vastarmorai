"""Keep in-progress PNGs private until a claimed import seals the full manifest."""

from concurrent.futures import CancelledError
from contextlib import contextmanager
import json

from vastarmorai_mcp_materials import manual_frames

from .knowledge_frames import _size
from .knowledge_store import name_key
from .schema import encode, fingerprint


@contextmanager
def _piece(intake, job, i, *, writing=False):
    if type(i) is not int or not 0 <= i < len(job["items"]):
        raise ValueError("封存画面必须属于当前资料任务")
    item = job["items"][i]
    if not manual_frames.required(item):
        raise ValueError("此类原件不应有封存画面")
    key = job["id"], name_key(item["name"])
    with intake._db() as db:
        if intake._claim(db, job) is None:
            raise CancelledError
        row = db.execute("SELECT item,frame_set FROM pieces JOIN jobs ON jobs.id=pieces.job "
                         "WHERE job=? AND name=? AND action=? AND changed=1", (*key, job["action"])).fetchone()
        if not row or json.loads(row["item"]) != item:
            raise CancelledError
        if writing and (job["action"] != "import" or row["frame_set"] is not None):
            raise ValueError("不得改写已封存的画面")
        yield db, key, item, row["frame_set"]


def _check(db, key, item, manifest):
    expected = dict(manual_frames.references({**item, "frameSet": manifest}))
    actual = dict(db.execute("SELECT location,digest FROM piece_frames WHERE job=? AND name=?", key))
    if not expected or actual != expected:
        raise ValueError("暂存画面的清单不完整或与原件不符")


def read(intake, job, i) -> dict | None:
    with _piece(intake, job, i) as (db, key, item, saved):
        if saved is None:
            return None
        manifest = json.loads(saved)
        if job["action"] == "import":
            _check(db, key, item, manifest)
        else:
            manual_frames.references({**item, "frameSet": manifest})
        return manifest


def bind(intake, job, i, manifest):
    """Pin the published rendering for a later draft check without copying its PNGs."""
    if job["action"] == "import":
        raise ValueError("导入任务必须自行封存原件画面")
    with _piece(intake, job, i) as (db, key, item, saved):
        manual_frames.references({**item, "frameSet": manifest})
        if saved is None:
            db.execute("UPDATE pieces SET frame_set=? WHERE job=? AND name=?", (encode(manifest), *key))
        elif json.loads(saved) != manifest:
            raise ValueError("已发布原件的封存画面已变化")


def begin(intake, job, i):
    """Only incomplete conversions may be discarded on restart."""
    with _piece(intake, job, i, writing=True) as (db, key, _, _):
        db.execute("DELETE FROM piece_frames WHERE job=? AND name=?", key)


def write(intake, job, i, location, digest, png):
    _size(png)
    if not isinstance(location, str) or not 0 < len(location) <= 256 or fingerprint(png) != digest:
        raise ValueError("暂存画面或摘要无效")
    with _piece(intake, job, i, writing=True) as (db, key, item, _):
        limit = 8 if manual_frames.suffix(item["name"]) in manual_frames.MOTION else 512
        if db.execute("SELECT count(*) FROM piece_frames WHERE job=? AND name=?", key).fetchone()[0] >= limit:
            raise ValueError("单份资料封存画面过多")
        db.execute("INSERT INTO piece_frames VALUES(?,?,?,?,?)", (*key, location, digest, png))


def finish(intake, job, i, manifest):
    with _piece(intake, job, i, writing=True) as (db, key, item, _):
        _check(db, key, item, manifest)
        db.execute("UPDATE pieces SET frame_set=? WHERE job=? AND name=?", (encode(manifest), *key))


def png(intake, job, i, location, digest) -> bytes:
    if job["action"] != "import":
        raise ValueError("已发布画面必须从原资料版本读取")
    with _piece(intake, job, i) as (db, key, _, saved):
        row = db.execute("SELECT data FROM piece_frames WHERE job=? AND name=? AND location=? AND digest=? "
                         "AND length(data) BETWEEN 1 AND 16777216", (*key, location, digest)).fetchone()
    if not saved or not row or fingerprint(row[0]) != digest:
        raise ValueError("已封存的暂存画面缺失或已变化")
    return row[0]
