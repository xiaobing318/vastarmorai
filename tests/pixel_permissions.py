"""Read an isolated installation's private review decisions for offline index diagnostics."""

from vastarmorai_mcp_materials import pixel_access
from vastarmorai_service_manager.materials_sync import pixel_access as supervisor, preview_policy, preview_store
from vastarmorai_service_manager.materials_sync.knowledge_intake import Intake
from vastarmorai_service_manager.materials_sync.repository import Repository


def current(db, revision):
    queue = Intake(Repository(db))
    if not queue.path.is_file():
        return pixel_access.NONE
    with preview_store.reader(queue) as connection:
        policy = preview_policy.read(connection)
    queue.preview_generation = policy.generation
    return supervisor.approved(queue, revision, policy.model, policy.generation)


def allowed(revision, manual, official=None):
    """Isolate channel-planning tests from the runtime approval worker."""
    return pixel_access.Permits(revision, "a" * 64, frozenset(
        pixel_access.source(owner, item, i)
        for library in (manual, official or {})
        for owner, item in library.items()
        for i, part in enumerate(item["fragments"]) if part.get("visual")
    ))


def fixture(repository, revision):
    from vastarmorai_mcp_materials.database_index import build_snapshot

    source = repository.snapshot()
    if source.head.revision != revision:
        return pixel_access.NONE
    snapshot = build_snapshot(source)
    return allowed(revision, snapshot.knowledge, snapshot.official)


def peer(monkeypatch, repository):
    monkeypatch.setattr(pixel_access, "fetch", lambda rev, deadline: fixture(repository, rev))
