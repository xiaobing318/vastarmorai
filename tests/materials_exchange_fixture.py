"""One synthetic sealed frame and a denied reading shared by the two native exchange jobs."""
from base64 import b64decode
from hashlib import sha256

from tests.fixtures.manual_store import _ID, _publish, _request
from vastarmorai_mcp_materials import database, manual_frames
from vastarmorai_service_manager.materials_sync import knowledge_frames, knowledge_motion, knowledge_store, knowledge_worker
from vastarmorai_service_manager.materials_sync.repository import Repository


# A one-pixel GIF and its decoded white frame. Neither side needs a converter or model to create this fixture.
_GIF = b64decode("R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==")
_PNG = b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC")
_LOCATION = "图片 总览"
_APPROVED = "样例画面为白色"
_DENIED = "已否决的样例读数 7926"


def _reading(repo: Repository, *, repeat=False) -> dict:
    item = _request(repo, dataset="交换验收", data=_GIF)
    frame = dict(location=_LOCATION, frame=1, atUs=0, digest=sha256(_PNG).hexdigest())
    manifest = dict(source=item["digest"], policy=knowledge_motion.MOTION_POLICY, durationUs=100_000,
                    tools={"ffmpeg": knowledge_motion.FFMPEG_VERSION}, frames=[frame])
    approved = [_APPROVED, _DENIED] if repeat else [_APPROVED]
    # The pixels have no native text. Approval never turns an inference into a literal.
    part = dict(location=_LOCATION, text="", visual=True, literalCount=0, summary="合成样例", safety="allowed",
                facts=approved.copy(), approved=approved.copy(), automatic=approved.copy(),
                pending=[] if repeat else [_DENIED])
    item.update(name="合成画面.gif", model="second" if repeat else "first", frameSet=manifest,
                fragments=[part], hasVisual=True, related={})
    if repeat:
        del item["data"], item["related"]
    else:
        item["_frames"] = knowledge_frames.Reader(manifest, lambda *_: _PNG)
    return item


def publish(repo: Repository) -> None:
    _publish(repo, _reading(repo))
    item = knowledge_store.entry(repo, _ID)
    position = item["fragments"][0]["candidates"].index(_DENIED)
    knowledge_worker.review(item, dict(action="reject", fragment=0, kind="fact", fact=position))
    _publish(repo, dict(item, expected=item["digest"], expectedStamp=item["stamp"], baseRevision=repo.head().revision))


def verify_copy(repo: Repository) -> None:
    item = knowledge_store.entry(repo, _ID)
    view = repo.snapshot().knowledge[_ID]
    with database.reader(repo.path) as db:
        reader = knowledge_frames.read(db, repo.head().active, f"Knowledge/{_ID}.md", item)
    if (knowledge_store.original(repo, _ID)[0] != _GIF or reader is None or reader.png(_LOCATION) != _PNG
            or view["frameSeal"] != manual_frames.seal(_reading(repo))
            or _DENIED in str(item) or _APPROVED not in str(view)):
        raise ValueError("Synthetic frame, original or portable review differs")


def verify_reread(repo: Repository) -> None:
    # Submit the same discarded reading as a new automatic result after all producer-side state is gone.
    _publish(repo, _reading(repo, repeat=True))
    view = repo.snapshot().knowledge[_ID]
    if view["model"] != "second" or _DENIED in str(view) or _APPROVED not in str(view):
        raise ValueError("Reprocessing the same evidence bypassed its review")
