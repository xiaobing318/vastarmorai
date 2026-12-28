"""Run the entire private synthetic corpus through the installed CPU converters, without inference."""

from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tests import materials_gold as gold, materials_synthetic as synthetic, scenario_fixtures
from tests.test_knowledge_intake import _draft, queue
from vastarmorai_mcp_materials import database, manual_frames
from vastarmorai_service_manager.materials_sync import (
    knowledge_files, knowledge_frames, knowledge_store, knowledge_worker,
)


_BUNDLE = os.environ.get("VASTARMORAI_TEST_CONVERTERS")
pytestmark = pytest.mark.skipif(not _BUNDLE, reason="requires packaged converters")
_KEYS = """txt gb utf16 utf32 md csv long product spec chart rotated alpha low docx external zip
xlsx pptx pdf missing huge_page scan locked gif broken_gif mp4 broken_mp4 webm long_video vp8 no_frame
policy copy attachment conflict width binary empty bad_csv fragments limit_bytes bytes limit_fragments
limit_duration""".split()
_REJECT = {
    "external": "外部引用", "zip": "Office 文件损坏",
    "missing": "PDF 无法读取", "huge_page": "页面尺寸",
    "locked": "已加密", "broken_gif": "动态画面格式", "broken_mp4": "动态画面格式",
    "no_frame": "动态画面格式", "long_video": "超过 5 分钟", "vp8": "VP9",
    "width": "图片无法解码", "binary": "控制字符",
    "empty": "文件为空", "bad_csv": "CSV 格式", "fragments": "超过 512", "bytes": "超过 32 MiB",
}


@pytest.fixture(scope="module")
def corpus():
    pack = scenario_fixtures.cases(seed=502, include_large=True)
    assert [case.key for case in pack] == _KEYS
    assert {case.key for case in pack if case.expected == "reject"} == _REJECT.keys()
    return {case.key: case for case in pack}


def _read(queue, uid, case):
    queue.upload(uid, "owner", case.name, case.data)
    queue.commit(uid, "owner")
    job = queue.next_job()
    item = queue.load(job, 0)
    assert item["digest"] == case.digest and item["data"] == case.data
    knowledge_frames.prepare(queue, job, 0, item)
    entry = knowledge_worker.initial(item, lambda: False)
    assert entry["state"] == "pending" and not entry["fragments"] and not entry["model"]
    loaded = queue.load(job, 0)
    assert loaded["data"] == case.data and loaded.get("frameSet") == item.get("frameSet")
    frames = loaded.get("_frames")
    views = list(knowledge_files.iter_fragments(case.name, loaded["data"], loaded["related"],
                                               manual=True, frames=frames))
    assert entry["hasVisual"] == any(view["image"] for view in views)
    # Rebuild the actual worker checkpoint, stopping before any inference or approval.
    identities = {"visual": "offline", "text": "offline"}
    draft = knowledge_worker._resume(loaded, None, identities, lambda: False, None, identities)
    assert [v["location"] for v in draft["layout"]] == [v["location"] for v in views]
    pair = {k: loaded[k] for k in ("id", "name", "digest", "relatedDigests", "frameSet") if k in loaded}
    pair.update(entry, skipLayout=draft["skipLayout"])
    pair["stamp"] = database.pair_stamp(pair)
    return views, frames, pair


def _check_frames(case, frames, views):
    pages = {"pdf": [1, 2, 3], "scan": [1], "pptx": [1, 2, 4]}
    if case.key not in pages and not case.frame_ms:
        assert frames is None
        return {}
    manifest = frames.manifest
    item = dict(name=case.name, digest=case.digest, frameSet=manifest)
    samples = manifest["frames"]
    if case.frame_ms:
        assert len(samples) == 8 and samples[0]["frame"] == 1 and samples[-1]["frame"] == len(case.frame_ms)
        assert {f.frame for f in case.facts} <= {s["frame"] for s in samples}
    else:
        assert [s["page"] for s in samples] == pages[case.key]
    images = {v["location"]: v["image"] for v in views if v["image"]}
    for position, digest in manual_frames.references(item):
        png = frames.png(position)
        knowledge_frames._validate_png(png, case.key in pages)
        assert sha256(png).hexdigest() == digest and position in images
        if case.key in pages:
            assert images[position] == png
        else:
            assert knowledge_frames.image(images[position]) == frames.image(position)
    return synthetic._measure(case, item) if case.frame_ms else {}


@pytest.mark.parametrize("key", _KEYS)
def test_manual_conversion_matrix(corpus, queue, monkeypatch, key):
    root = Path(_BUNDLE).resolve(strict=True)
    assert root.name == "converters"
    monkeypatch.setattr(knowledge_frames, "state", SimpleNamespace(application_root=lambda: root.parent))
    monkeypatch.setattr(knowledge_frames, "sys", SimpleNamespace(platform=sys.platform, frozen=True))
    case = corpus[key]
    uid = _draft(queue)
    if case.expected == "reject":
        with pytest.raises(ValueError, match=_REJECT[key]) as exc:
            _read(queue, uid, case)
        assert synthetic._expected_error(case, 0, str(exc.value), converters=root)
        with queue._db() as db:
            assert not db.execute("SELECT 1 FROM pieces WHERE frame_set IS NOT NULL").fetchone()
        assert not knowledge_store.list_entries(queue.repository)
        return
    views, frames, pair = _read(queue, uid, case)
    labels = [v["location"] for v in views]
    assert 0 < len(views) == len(set(labels)) <= 512
    if key == "limit_fragments":
        assert len(views) == 512
    timeline = _check_frames(case, frames, views)
    assert synthetic._timeline(case, views, timeline)
    report = gold.evaluate(case, pair, views, frames=timeline)
    assert report["metrics"]["bound"] and not report["metrics"]["forbiddenInput"]
    assert report["metrics"]["publicEvidence"] == 0
    assert len(report["facts"]) == len(case.facts)
    for result in report["facts"]:
        assert result["metrics"]["locationMatched"] and result["metrics"]["converted"]
    if frames:
        altered = deepcopy(pair)
        tools = altered["frameSet"]["tools"]
        tools[next(iter(tools))] = "1.0"
        altered["stamp"] = database.pair_stamp(altered)
        assert not gold.evaluate(case, altered, views, frames=timeline)["metrics"]["bound"]
