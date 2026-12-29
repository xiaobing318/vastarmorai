"""Official attachments and transferred restrictions during retries."""
from tests.fixtures.manual_inputs import _pdf, _picture, _record
from tests.fixtures.website_review import _prepare
from tests.fixtures.website_store import _MANUAL

from vastarmorai_mcp_materials import database
from vastarmorai_service_manager.materials_sync import adapters, repository, schema, veto
from vastarmorai_service_manager.materials_sync.adapters.contracts import ORIGIN


def _install(repo, name, data):
    page = adapters.Record(_MANUAL, ORIGIN + "/Manual/", "使用说明", "user_manual", "# 使用说明",
                           "user_manual:graphics_cards", ".manual", facts={"applies_to": "graphics_cards"},
                           asset_urls=(ORIGIN + "/static/upload/" + name,), source_only=True)
    _prepare(repo, [page], data)


_A, _B = "MOONLATCH", "RIVERBANK"


def _attachment(kind):
    if kind == "text":
        return "sample.txt", _A.encode()
    if kind == "chart":
        return "sample.png", _record(_picture(width=3400, height=900))
    if kind == "image":
        return "sample.png", _picture()
    markers = [_A, _B] if kind == "pair" else [_A]
    return "sample.pdf", _pdf([f"BT /F1 8 Tf 10 40 Td ({key} list) Tj ET".encode() for key in markers])


def _merge(current, incoming):
    with database.reader(current.path) as db:
        target = veto.project(db, target=True)
    with schema.writer(incoming.path) as db:
        veto.reconcile(db, target)
        repository._validate(db, full=True)
