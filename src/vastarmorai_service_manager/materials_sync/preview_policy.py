"""Private generations for reference issuance and public visual review."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import secrets

from . import preview_continuity


@dataclass(frozen=True)
class Policy:
    barrier: str = ""
    generation: str = ""
    model: str = ""
    effort: str = ""
    levels: tuple[str, ...] = ()
    managed: str = ""

    def enabled(self, model):
        return not self.generation or bool(self.managed and self.model and self.model == model)

    def models(self, model):
        if not model:
            return ()
        from .reasoning_policy import compatible

        return tuple(dict.fromkeys(row["visual"] for row in compatible({"visual": model}, self.levels)))

    def write(self, db):
        db.execute("CREATE TABLE IF NOT EXISTS preview_policy("
                   "id INTEGER PRIMARY KEY CHECK(id=1), barrier TEXT NOT NULL, generation TEXT NOT NULL, "
                   "model TEXT NOT NULL, effort TEXT NOT NULL, levels TEXT NOT NULL, managed TEXT NOT NULL) STRICT")
        # Only reached after verification of the existing proof under BEGIN IMMEDIATE.
        if not any(row[1] == "managed" for row in db.execute("PRAGMA table_xinfo(preview_policy)")):
            db.execute("ALTER TABLE preview_policy ADD COLUMN managed TEXT NOT NULL DEFAULT ''")
        db.execute("INSERT OR REPLACE INTO preview_policy VALUES(1,?,?,?,?,?,?)",
                   (self.barrier, self.generation, self.model, self.effort, json.dumps(self.levels), self.managed))


def read(db):
    if not db.execute("SELECT 1 FROM sqlite_schema WHERE name='preview_policy'").fetchone():
        return Policy()
    row = db.execute("SELECT * FROM preview_policy WHERE id=1").fetchone()
    if not row:
        raise preview_continuity.Unavailable()
    return Policy(*row[1:5], tuple(json.loads(row[5])), row[6] if len(row) == 7 else "")


def invalidate_refs(db):
    # Called while the materials database still has a pending version. Readers
    # cannot obtain a new view of the old edition after this barrier moves.
    replace(read(db), barrier=secrets.token_hex(16)).write(db)


def change(db, model="", effort="", levels=(), *, managed=""):
    previous = read(db)
    # Remember even unusual legacy names when the model stops advertising
    # them. They are aliases for vetoes and observations, never UI choices.
    known = tuple(dict.fromkeys((*previous.levels, *levels, effort)))
    # The managed identity includes the alias, unlike the stable visual model
    # used by completed copies and vetoes. An unbound old pass cannot be reused.
    same = (managed and model and previous.managed == managed
            and (previous.model, previous.effort) == (model, effort))
    token = previous.generation if same else secrets.token_hex(16)
    current = Policy(previous.barrier, token, model, effort, known, managed)
    if current != previous:
        current.write(db)
    return token
