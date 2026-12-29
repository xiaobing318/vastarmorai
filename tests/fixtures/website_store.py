"""Official page, image, PDF and spreadsheet observations."""
from hashlib import sha256

from tests.fixtures.manual_inputs import _pdf
from tests.fixtures.manual_store import _KEY

from vastarmorai_service_manager.materials_sync import official_store, originals


_URL = "https://www.vastarmor.com.cn/vga/"
_IMAGE = _URL + "chart.png"


class _Publisher:
    def __init__(self, repo):
        self.repo = repo

    def capture(self):
        return self.repo.head()

    def publish(self, targets, parent, version, cancelled, *, task, report):
        assert not cancelled()
        assert self.repo.head().revision == targets.revision
        assert self.repo.head().pending == version
        assert self.repo.snapshot(version).official
        self.repo.activate(version, parent, max_versions=5, task=task, report=report)


def _read(repo, key=_KEY):
    return official_store.read(repo, key, repo.head().revision)


def _copy(repo, *, state="ready", processor="P1"):
    record = _read(repo)
    return {"binding": record["binding"], "state": state, "processor": processor,
            "overview": "仅用于检索", "fragments": [
                {"url": record["url"], "name": "正文.md", "location": "第一段",
                 "sha256": sha256(record["body"].encode()).hexdigest(), "summary": "理解正文", "visual": False}
            ]}


def _install(repo, copy, cancelled=lambda: False):
    return official_store.publish(repo, _Publisher(repo), repo.head().revision, {_KEY: copy}, cancelled)


def _asset(repo, data):
    return {"sha256": originals.put_blob(repo.path, data), "mime": "image/png", "size": len(data)}


def _edit(repo, changes, **kwargs):
    parent = repo.head().active
    repo.activate(repo.stage(parent, changes, **kwargs), parent, max_versions=5)


_PDF = _URL + "two.pdf"


def _attach(repo, url, data):
    asset = _asset(repo, data)
    _edit(repo, {}, links={_KEY: [url]}, assets={url: asset})
    return asset["sha256"]


def _columns(changed=False):
    # Only the page number is extractable. Three bars are drawn directly on the PDF page.
    drawing = b"0 g 10 15 20 25 re f 40 15 20 40 re f 70 15 20 55 re f"
    if changed:
        drawing += b" 100 15 12 33 re f"
    return _pdf([drawing + b" BT /F1 6 Tf 55 4 Td (1) Tj ET"])


_MANUAL = "ServiceSupport/UserManual/index.md"
