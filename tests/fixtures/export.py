"""Portable copies containing both public and private claims."""
from tests.evidence_fixtures import reviewed
from tests.fixtures.manual_store import _publish, _request

from vastarmorai_service_manager.materials_sync import backup


_PUBLIC = "已核验的独立读数"
_PRIVATE = "私有候选不得出现在备份文件中"
_NOTE = "未公开的模型内部说明"


def _manual(repo):
    item = _request(repo)
    item.update(overview=_NOTE, prompt=_NOTE)
    part, = item["fragments"]
    part.update(visual=True, summary=_NOTE, uncertain=_NOTE, candidates=[_PRIVATE, _PUBLIC],
                pending=[_PRIVATE], deferred={_PRIVATE: _NOTE}, facts=[_PUBLIC], approved=[_PUBLIC],
                automatic=[_PUBLIC], literalCount=0)
    reviewed(item)
    part["witnesses"].update(pixels=[_NOTE])
    part["witnesses"]["fact"].append(_PRIVATE)
    part["proofs"][1]["prompt"] = _NOTE
    _publish(repo, item)


def _export(repo, folder, version=None):
    folder.mkdir()
    path = folder / "materials.sqlite3"
    backup.export_database(repo.path, path, version=version, revision=repo.head().revision)
    return path
