"""No running service is required for these diagnostic assertions."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests import knowledge_recall as recall
from tests import pixel_permissions
from tests.evidence_fixtures import accepted, reviewed
from tests.test_knowledge_search import _record
from vastarmorai_service_manager.materials_sync import knowledge_files, knowledge_understand


_PLATFORM = """操作系统 Ubuntu 26.04.1 LTS
Radeon AI PRO R9700 × 2 AMD Ryzen Threadripper PRO 7965WX 24-Cores 246.95 GiB 31.86 GiB"""
_MATRIX = """模型测试覆盖情况
模型 Radeon AI PRO
R9700 × 1
Radeon AI PRO
R9700 × 2
Radeon AI PRO
R9700 × 3
Radeon 8060S
Graphics × 1
Radeon AI PRO
R9600D × 1
Radeon AI PRO
R9600D × 2
Qwen4-35B-A3B — 有实测 有实测 有实测 — 有实测"""
_MARKDOWN = """37 个组合有实测。

**操作系统** Ubuntu 26.04.1 LTS

| 显卡配置 | 处理器 | 系统内存 | 单 GPU 显存 |
| --- | --- | ---: | ---: |
| Radeon AI PRO R9700 × 2 | AMD Ryzen Threadripper PRO 7965WX 24-Cores | 246.95 GiB | 31.86 GiB |

## 模型测试覆盖情况

| 模型 | Radeon AI PRO R9700 × 1 | Radeon AI PRO R9700 × 2 | Radeon AI PRO R9700 × 3 |
| --- | :---: | :---: | :---: |
| Qwen4-35B-A3B | — | 有实测 | 有实测 |
| **有实测的模型数** | **3** | **9** | **9** |"""


def _markdown(omit=(), *, device="Radeon AI PRO R9700 × 2"):
    text = _MARKDOWN.replace("Radeon AI PRO R9700 × 2", device, 1)
    if "8060S" in device:
        text = text.replace("AMD Ryzen Threadripper PRO 7965WX 24-Cores | 246.95 GiB | 31.86 GiB",
                            "AMD RYZEN AI MAX+ 395 with Radeon 8060S | 61.43 GiB | 64.00 GiB")
    fragment, = knowledge_files.iter_fragments("overview.md", text.encode())
    part = knowledge_understand.extract(fragment)
    entry = accepted({"dataset": "test", "name": "overview.md", "fragments": [part]})
    part["proofs"] = [p for p in part["proofs"] if part["rows"][p["index"]] not in omit]
    return entry


def _chart(pp, metric="total_tps"):
    row = _record(median=123.4 if pp == 512 else 567.8, pp=pp, metric=metric, gpu="R9700",
                  channel="fixed" if metric == "latency_s" else "batched")
    return {"location": "总览", "facts": [], "records": [row], "summary": f"总览 {pp} {metric}", "visual": True}


@pytest.fixture
def source():
    parts = {"a": [{"text": _PLATFORM, "location": "一"}, {"text": _MATRIX, "location": "二"}],
             "b": [_chart(512)], "c": [_chart(2048)], "d": [_chart(512, "latency_s")]}
    for part in parts["a"]:
        part.update(visual=True, facts=[part["text"]], summary=part["text"])
    for i in range(93):
        parts[str(i)] = [_chart(512, "prompt_tps")]
    entries = {
        key: reviewed({"dataset": "test", "state": "ready", "overview": "资料",
                       "name": key + (".pdf" if key == "a" else ".png"), "digest": key, "fragments": group})
        for key, group in parts.items()
    }
    entries = {owner: recall.database.serving_pair(item) for owner, item in entries.items()}
    return recall.database.Snapshot(recall.database.Head(2, 1, None, 4, "1" * 32), 2, {}, {}, {}, knowledge=entries)


def test_no_false_top_one_credit_for_a_tie_or_below_threshold():
    tied = recall._rank({"a": .8, "b": .8}, {"b"}, .7)
    assert tied["firstRelevantRank"] == 1 and tied["ties"] == 2 and not tied["top1"]
    weak = recall._rank({"a": .6}, {"a"}, .7)
    assert weak["rawTop1"] and not weak["accepted"] and not weak["top1"]
    assert recall._rank({}, {"a"}, .7)["firstRelevantRank"] is None


def test_pdf_controls_require_approved_hardware_and_six_aligned_statuses(source):
    entries = source.knowledge
    assert recall._expected(entries)["platform"] == {("a", 0)}
    assert recall._expected(entries)["matrix"] == {("a", 1)}
    platform, matrix = entries["a"]["fragments"]
    assert platform["facts"] == platform.pop("literals")
    matrix["literals"] = matrix["facts"] = [_MATRIX.rsplit(" ", 1)[0]]
    assert not recall._expected(entries)["platform"] and not recall._expected(entries)["matrix"]
    matrix["literals"] = matrix["facts"] = [_MATRIX.replace("R9700 × 1", "R9700 × 2")]
    assert not recall._expected(entries)["matrix"]


@pytest.mark.parametrize("name", ["environment.MD", "notes.markdown"])
def test_one_markdown_fragment_can_identify_both_environment_and_matrix(name):
    item = recall.database.serving_pair(_markdown())
    item["name"] = name
    entries = {"a": item}
    expected = recall._expected(entries)
    assert expected["platform"] == expected["matrix"] == {("a", 0)}
    for ref in item["fragments"][0]["factRefs"]:
        ref["row"] = 0
    assert not recall._expected(entries)["matrix"] and not recall._expected(entries)["platform"]


@pytest.mark.parametrize("device", ["Radeon AI PRO R9700 × 1", "Radeon AI PRO R9700 × 2", "Radeon AI PRO R9700 × 3",
                                    "Radeon 8060S Graphics × 1", "Radeon AI PRO R9600D × 1", "Radeon AI PRO R9600D × 2"])
def test_any_single_approved_configuration_supports_the_general_platform_question(device):
    item = recall.database.serving_pair(_markdown((13, 14), device=device))
    assert recall._expected({"a": item})["platform"] == {("a", 0)}
    for name in ("platform", "paraphrase"):
        line, = recall._table_rows(item["fragments"][0])[name]
        assert line.startswith(f"显卡配置 {device}\t处理器 ") and "\t系统内存 " in line


@pytest.mark.parametrize("omit", [(13,), (13, 14)])
def test_matrix_labels_cannot_come_from_overview_hardware_and_summary_rows(omit):
    item = recall.database.serving_pair(_markdown(omit))
    assert recall._expected({"a": item})["platform"]
    assert not recall._expected({"a": item})["matrix"]
    item = recall.database.serving_pair(_markdown((7,)))
    assert not recall._expected({"a": item})["platform"]


@pytest.fixture
def service(tmp_path, source, monkeypatch):
    settings = recall.EmbeddingSettings(12345, "1" * 64, 100, 1.0, "local",
                                        str(tmp_path / "materials-embedding-1234567812345678.key"),
                                        dimensions=6, vision=True)
    monkeypatch.setattr(recall, "_instance", lambda *_: ("run", settings))
    monkeypatch.setattr(recall.database, "snapshot", lambda *_: source)
    monkeypatch.setattr(recall.database, "head", lambda *_: source.head)
    grants = pixel_permissions.allowed(source.head.revision, source.knowledge)
    monkeypatch.setattr(pixel_permissions, "current", lambda *_: grants)
    monkeypatch.setattr(recall.vector_store, "stamp", lambda *_: 1)
    index = {("a", 0): 0, ("a", 1): 1, ("b", 0): 2, ("c", 0): 3, ("d", 0): 4}

    def basis(n):
        return recall.retrieval.checked_vector([int(n == i) for i in range(6)])

    def read(path, target, deadline):
        packed = {}
        for owner, keys in target.documents.items():
            element, part = owner.split("/")
            for key in keys:
                packed[key] = (basis(index.get((element, int(part)), 4)),)
        return packed

    answers = {"platform": 0, "matrix": 1, "bars": 2, "latency": 4, "paraphrase": 0, "short": 2,
               "long": 2, "missing": 3, "unrelated": 5}
    questions = {recall.retrieval.query_prompt(case.question, settings): answers[case.name] for case in recall._CASES}
    questions[recall.knowledge_vectors.language_prompt(recall._CASES[4].question, settings)] = 5
    monkeypatch.setattr(recall.knowledge_vectors, "_read", read)
    monkeypatch.setattr(recall.embedding_client, "request_embeddings",
                        lambda s, prompts, **kw: [basis(questions[prompts[0]])])
    return tmp_path / "materials.sqlite3", "http://127.0.0.1:12000"


def test_measure_preserves_each_miss_and_actual_rank(service):
    result = recall.measure(*service)
    assert result["version"] == 2 and set(result["channels"]) == {"copy", "original", "image"}
    assert result["understood"] == result["citable"] == 97
    for kind, channel in result["channels"].items():
        rows = {row["name"]: row for row in channel["cases"]}
        assert channel["positives"] == 7 and channel["negatives"] == 2
        assert channel["falseRecall"] == 1 and channel["scopedFalseRecall"] == 0
        assert not rows["paraphrase"]["sharedTerms"]
        assert rows["paraphrase"]["scoped"]["top1"]
        assert not rows["paraphrase"]["withLanguageHint"]["top1"]
        assert not rows["long"]["unfiltered"]["top1"]
        assert not rows["missing"]["scoped"]["accepted"]
        if kind != "original":
            assert rows["short"]["unfiltered"]["top1"]
            assert rows["long"]["unfiltered"]["firstRelevantRank"] == 2


def test_unapproved_positive_cases_are_not_negative_controls(service, source):
    source.knowledge["a"]["fragments"][1].pop("literals")
    source.knowledge["d"]["fragments"][0]["records"][0]["channel"] = "batched"
    for channel in recall.measure(*service)["channels"].values():
        assert channel["positives"] == 5 and channel["negatives"] == 2
        missing = {row["name"] for row in channel["cases"] if row.get("result") == "notApproved"}
        assert missing == {"matrix", "latency"}


def test_ready_but_blocked_chart_is_counted_without_credit_for_its_measurements(source, service, monkeypatch):
    chart = dict(_chart(512, "latency_s"), safety="blocked")
    blocked = reviewed({"dataset": "test", "state": "ready", "name": "d.png", "digest": "d", "fragments": [chart]})
    source.knowledge["d"] = recall.database.serving_pair(blocked)
    result = recall.measure(*service)
    assert result["understood"] == 97 and result["citable"] == 96
    for channel in result["channels"].values():
        assert channel["positives"] == 6 and channel["negatives"] == 2
        missing = [row["name"] for row in channel["cases"] if row.get("result") == "notApproved"]
        assert missing == ["latency"]
    monkeypatch.setattr(recall.knowledge_vectors, "_read", lambda *_: {})
    with pytest.raises(RuntimeError, match="索引未就绪"):
        recall.measure(*service)


def test_literal_text_without_released_facts_is_not_a_citation(source, service):
    for part in source.knowledge["a"]["fragments"]:
        part["facts"] = []
    result = recall.measure(*service)
    assert result["understood"] == 97 and result["citable"] == 96
    for channel in result["channels"].values():
        missing = {row["name"] for row in channel["cases"] if row.get("result") == "notApproved"}
        assert missing == {"platform", "matrix", "paraphrase"}


def test_incomplete_or_stale_inputs_and_inference_failures_do_not_count_as_rejections(source, service, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(recall.knowledge_vectors, "_read", lambda *_: {})
        with pytest.raises(RuntimeError, match="未就绪"):
            recall.measure(*service)
    with monkeypatch.context() as patch:
        patch.setattr(recall.database, "head", lambda *_: replace(source.head, epoch=source.head.epoch + 1))
        with pytest.raises(RuntimeError, match="变化"):
            recall.measure(*service)
    with monkeypatch.context() as patch:
        def timeout(*args, **kwargs):
            raise TimeoutError

        patch.setattr(recall.embedding_client, "request_embeddings", timeout)
        with pytest.raises(TimeoutError):
            recall.measure(*service)
    source.knowledge["a"]["state"] = "pending"
    with pytest.raises(RuntimeError, match="理解副本"):
        recall.measure(*service)


def test_instance_requires_local_gateway_and_matching_profile(tmp_path, monkeypatch):
    home = tmp_path / "home"
    config = home / "config/vastarmorai.json"
    db = recall.state.data_dir(config, base=home / "data") / "materials.sqlite3"
    gateway = "http://127.0.0.1:12000"
    for path, url in ((db, "http://example.org:12000"), (db.with_name("other.db"), gateway)):
        with pytest.raises(ValueError):
            recall._instance(path, url)
    runtime = {"configPath": str(config), "endpoints": {"gateway": gateway}, "runId": "e" * 32,
               "supervisor": {}, "processes": {"embedding": {"pid": 123, "createTime": 1.0, "port": 4444}}}
    monkeypatch.setattr(recall.state, "read_state", lambda _: runtime)
    monkeypatch.setattr(recall.processes, "is_alive", lambda _: True)
    monkeypatch.setattr(recall, "current_embedding", lambda _: SimpleNamespace(pid=124, started=1.0, port=4444))
    with pytest.raises(RuntimeError, match="嵌入服务"):
        recall._instance(db, gateway)
