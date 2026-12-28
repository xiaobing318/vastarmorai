"""Validate the offline source documents and answer key without running a service or a model."""
from __future__ import annotations

import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import posixpath
import struct
import subprocess
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

import pytest

from tests import scenario_fixtures as fx
from vastarmorai_service_manager.materials_sync import knowledge_understand
from vastarmorai_service_manager.materials_sync.knowledge_files import iter_fragments

SEED = 37


@pytest.fixture(scope="module")
def pack():
    return {case.key: case for case in fx.cases(SEED)}


def test_generation_is_local_repeatable_and_evaluator_only(pack, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("ordinary fixture construction must not start a process")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    samples = fx.samples(SEED)
    manifest = json.loads(json.dumps(fx.manifest(SEED), ensure_ascii=False))
    replay = fx.cases(SEED)
    assert not list(tmp_path.iterdir())
    assert manifest["seed"] == SEED and tuple(pack.values()) == replay
    assert len(pack) == len(replay) == len({c.name for c in replay}) == len(manifest["cases"])
    assert len(samples) == 20 and sum(map(len, samples.values())) < 2 << 20
    assert set(samples) == {c.name for c in replay if c.group == "normal"}
    for case in replay:
        record = manifest["cases"][case.key]
        assert record["sha256"] == sha256(case.data).hexdigest() and record["bytes"] == len(case.data)
        assert "data" not in record and "/" not in case.name and "\\" not in case.name
        assert all(f.location and f.original and f.question and f.answer for f in case.facts)
        if case.expected == "accept":
            assert case.facts and tuple(record["public"]) == tuple(f.answer for f in case.facts)
        else:
            assert case.name not in samples and case.reason and record["public"] == []
            assert case.source or case.facts
        if case.expected == "reject":
            assert not case.facts
        assert not set(case.public) & set(case.forbidden)


def test_seed_changes_real_evidence_in_every_positive_format(pack):
    other = {case.key: case for case in fx.cases(SEED + 1)}
    for key, case in pack.items():
        if case.group == "normal":
            assert case.data != other[key].data and case.public != other[key].public
    assert len({fx.samples(n)["产品保修.txt"] for n in (0, 1, 543, 999)}) == 4


@pytest.mark.parametrize("bad", (-1, 1000, 0.5, "1", True))
def test_reject_invalid_seed_before_generation(bad):
    with pytest.raises(ValueError, match="seed"):
        fx.cases(bad)


@pytest.mark.parametrize("key,codec", [
    ("txt", "utf-8"), ("gb", "gb18030"), ("utf16", "utf-16"), ("utf32", "utf-32"), ("md", "utf-8"),
])
def test_text_models_have_distinct_near_matches_and_exact_positions(pack, key, codec):
    case = pack[key]
    lines = case.data.decode(codec).splitlines()
    fragment, = iter_fragments(case.name, case.data)
    assert fragment["text"] == "\n".join(lines)
    if key == "md":
        row = lines[4]
        assert row == case.facts[0].original
        assert row.split("|")[2].strip() == case.public[0] != row.split("|")[3].strip()
        assert lines[5] != row
    else:
        assert case.facts[0].original == lines[2] and case.facts[1].original in lines[6]
        assert lines[2].split()[0] + "S" == lines[3].split()[0]
        assert lines[2].split()[-2] != lines[3].split()[-2]


def test_bom_csv_and_late_fact_after_repeated_paragraphs(pack):
    case = pack["csv"]
    assert case.data.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(StringIO(case.data.decode("utf-8-sig"))))
    assert rows[2][1:3] == ["华北,直营", ""]
    assert rows[2][3] + " " + rows[2][4] == case.public[0] and rows[2][3] != rows[1][3]
    part, = iter_fragments(case.name, case.data)
    assert part["location"] == case.facts[0].location
    assert part["text"].splitlines()[-1] == "\t".join(rows[2])
    case = pack["long"]
    first, second, third = iter_fragments(case.name, case.data)
    assert first["text"] == second["text"] != third["text"]
    assert third["location"] == case.facts[0].location
    assert case.facts[0].original == third["text"] and case.public[0] not in first["text"]


def test_exact_limits_and_one_beyond_are_separate_cases(pack):
    assert not any(key.startswith("limit_") for key in pack)
    extended = {case.key: case for case in fx.cases(SEED, include_large=True)}
    limit, excess = extended["limit_bytes"], extended["bytes"]
    assert len(limit.data) == 32 << 20 and len(excess.data) == (32 << 20) + 1
    assert list(iter_fragments(limit.name, limit.data))[0]["text"] == limit.facts[0].original
    with pytest.raises(ValueError, match="32 MiB"):
        next(iter_fragments(excess.name, excess.data))
    limit = extended["limit_fragments"]
    parts = list(iter_fragments(limit.name, limit.data))
    assert len(parts) == 512 and parts[-1]["text"].endswith(limit.facts[0].original)
    assert limit.facts[0].location == parts[-1]["location"]
    assert len(limit.data.decode("utf-8")) == 4096 * 512
    assert limit.facts[0].original in knowledge_understand.extract(parts[-1])["candidates"]
    # Without a boundary the suffix is a clipped sentence and cannot be evidence.
    clipped = dict(parts[-1], text=parts[-1]["text"].replace("\n", "A"))
    assert not knowledge_understand.extract(clipped)["candidates"]
    assert sum(extended["limit_duration"].frame_ms) == 300000
    for boundary, ordinary in ((1, 1), (151, 5), (300, 9)):
        assert fx.reference_frame("limit_duration", boundary, SEED) == fx.reference_frame("webm", ordinary, SEED)
    assert extended["long_video"].expected == "reject"


@pytest.mark.parametrize("key,error", [
    ("binary", "控制字符"), ("empty", "为空"), ("bad_csv", "CSV"), ("fragments", "512"), ("zip", "损坏"),
    ("external", "外部引用"),
])
def test_corrupt_sources_really_exercise_rejection_paths(pack, key, error):
    case = pack[key]
    assert case.expected == "reject"
    with pytest.raises(ValueError, match=error):
        list(iter_fragments(case.name, case.data, manual=True))


def test_mixed_conflict_uses_different_locations_and_identical_resubmission(pack):
    policy, copy, conflict = (pack[key] for key in ("policy", "copy", "conflict"))
    assert policy.facts[0].original == copy.facts[0].original
    assert policy.facts[0].position != copy.facts[0].position and policy.data != copy.data
    assert conflict.facts[0].question == policy.facts[0].question and conflict.facts[0].answer != policy.public[0]
    assert conflict.public == ()
    active = {}
    steps = fx.mixed_steps(SEED)
    for step in steps:
        for key in step.keys:
            if step.action == "submit":
                active[key] = pack[key].digest
            else:
                assert active.pop(key) == pack[key].digest
        assert tuple(active) == step.active
        if "conflict" in active:
            assert step.expected == "conflict" and not step.warranty_answers
        else:
            assert step.expected == "consistent" and step.warranty_answers == policy.public
    assert steps[1] == steps[3] and steps[2].action == "withdraw"


def _archive(case):
    with ZipFile(BytesIO(case.data)) as archive:
        assert archive.testzip() is None
        return {name: archive.read(name) for name in archive.namelist()}


@pytest.mark.parametrize("key", ("docx", "xlsx", "pptx", "external"))
def test_office_relationships_resolve_inside_the_zip_except_explicit_control(pack, key):
    files = _archive(pack[key])
    external = []
    assert {"_rels/.rels", "[Content_Types].xml"} <= files.keys()
    for name, data in files.items():
        if name.endswith(".png"):
            assert data.startswith(b"\x89PNG")
            continue
        node = ET.fromstring(data)
        if name.endswith(".rels"):
            parent = posixpath.dirname(posixpath.dirname(name))
            for link in node:
                target = link.get("Target")
                if link.get("TargetMode") == "External":
                    external.append(target)
                    continue
                assert posixpath.normpath(posixpath.join(parent, target)) in files
    assert external == (["https://catalog.invalid/staff-only.png"] if key == "external" else [])


def test_office_controls_are_physically_present_and_disjoint_from_visible_evidence(pack):
    word = _archive(pack["docx"])
    root = ET.fromstring(word["word/document.xml"])
    assert root.find('.//{*}tbl//{*}tbl') is not None and root.find('.//{*}br') is not None
    assert root.find('.//{*}vanish') is not None and "word/media/spec.png" in word
    with pytest.raises(BadZipFile):
        _archive(pack["zip"])
    book = _archive(pack["xlsx"])
    sheet = ET.fromstring(book["xl/worksheets/sheet1.xml"])
    assert sheet.find('.//{*}c[@r="C2"]') is None and sheet.find('.//{*}mergeCell').get("ref") == "A4:E4"
    assert sheet.find('.//{*}row[@hidden="1"]') is not None
    assert sheet.find('.//{*}c[@r="E2"]/{*}f').text == "B2*D2"
    assert b'state="hidden"' in book["xl/workbook.xml"]
    deck = _archive(pack["pptx"])
    assert b'show="0"' in deck["ppt/slides/slide3.xml"]
    assert b"Fixture Missing CJK" in deck["ppt/slides/slide2.xml"]
    assert b"-NOTE" in deck["ppt/notesSlides/notesSlide1.xml"]
    assert b"-SHAPE" in deck["ppt/slides/slide2.xml"]
    for key, files in (("docx", word), ("xlsx", book), ("pptx", deck)):
        all_xml = b"\n".join(data for name, data in files.items() if name.endswith(".xml"))
        assert all(marker.encode() in all_xml for marker in pack[key].forbidden)
    for key, files, path in (("xlsx", book, "xl"), ("pptx", deck, "ppt")):
        chart = ET.fromstring(files[path + "/charts/chart1.xml"])
        values = [p.text for p in chart.findall(".//{*}val//{*}v")]
        assert len(values) == 2 and int(values[0]) < int(values[1])
        fact = next(f for f in pack[key].facts if "图表" in f.location)
        assert all(f"{kind} {number}" in fact.original for kind, number in zip(("ECO", "BOOST"), values, strict=True))


@pytest.mark.parametrize("key", ("docx", "xlsx", "pptx", "pdf", "scan"))
def test_only_visible_office_and_pdf_facts_match_reader_locations(pack, key):
    pytest.importorskip("PySide6.QtPdf")
    case = pack[key]
    parts = list(iter_fragments(case.name, case.data))
    assert all(marker not in part["text"] for marker in case.forbidden for part in parts)
    for fact in case.facts:
        part, = (part for part in parts if part["location"] == fact.location)
        if not fact.visual:
            assert fact.original in part["text"]
        elif "图表" in fact.location:
            assert fact.answer.split()[0] in part["text"]
        else:
            assert part["image"] and not part["text"]
    if key == "pdf":
        assert len(parts) == 3 and "售后服务手册" in parts[0]["text"]
    if key == "scan":
        assert len(parts) == 1 and not parts[0]["text"]


@pytest.mark.parametrize("key", ("locked", "missing", "huge_page", "width"))
def test_image_and_pdf_controls_cannot_be_fully_rendered(pack, key):
    pytest.importorskip("PySide6.QtPdf")
    case = pack[key]
    if key == "locked":
        assert b"/Encrypt" in case.data and b"CONFIDENTIAL DISCOUNT" not in case.data
    if key == "missing":
        assert b"99 0 R" in case.data and b"99 0 obj" not in case.data
    if key == "huge_page":
        assert b"/MediaBox [0 0 100001 240]" in case.data
    if key == "width":
        assert struct.unpack_from(">II", case.data, 16) == (32769, 1)
    with pytest.raises(ValueError):
        list(iter_fragments(case.name, case.data))
