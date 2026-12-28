"""A model comparison must retain the same original evidence in every arm."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import pytest

from tests import materials_cohort as cohort
from tests.validation_report import Report, digest_file


def _pool():
    return [cohort.Original(section, f"{section}/标题 {n}.md", sha256(f"{section}:{n}".encode()).hexdigest(),
                            True, False, 0, frozenset({"text"}))
            for section in cohort.CATEGORY_DIRECTORIES for n in range(3)]


def test_stratification_is_order_independent_and_covers_all_eligible_modalities():
    rows = _pool()
    for n, role in enumerate(("product", "table", "pdf", "workbook", "image")):
        rows[n] = replace(rows[n], roles=frozenset([role]), links=n + 1)
    rows[-1] = replace(rows[-1], eligible=False, restricted=True)
    expected = cohort.select(rows, 1337)
    assert expected == cohort.select(list(reversed(rows)), 1337)
    assert set(r.section for r in expected) == set(cohort.CATEGORY_DIRECTORIES)
    assert {role for r in expected for role in r.roles} == {"product", "table", "pdf", "workbook", "image", "text"}
    assert all(row.eligible and not row.restricted for row in expected)
    assert len({r.path for r in expected}) == len(expected)


def test_an_unavailable_section_is_a_labeled_control_not_an_eligible_example():
    rows = _pool()
    for n in range(3):
        rows[n] = replace(rows[n], eligible=False, restricted=n != 2)
    assert rows[2] in cohort.select(rows, 2)
    with pytest.raises(ValueError, match="分类"):
        cohort.select(rows[3:], 2)
    with pytest.raises(ValueError, match="可由后台"):
        cohort.select([replace(r, eligible=False) for r in rows], 2)
    with pytest.raises(ValueError, match="不唯一"):
        cohort.select(rows + rows[:1], 2)


@pytest.mark.parametrize("fault", ("journal", "identity", "exists"))
def test_never_replace_the_target_or_read_unsealed_bytes(tmp_path, fault):
    source, dest = tmp_path / "frozen", tmp_path / "sample"
    source.write_bytes(b"original")
    if fault == "journal":
        (tmp_path / "frozen-journal").touch()
    if fault == "exists":
        dest.write_bytes(b"private")
    with pytest.raises((FileExistsError, ValueError), match="目标已存在|摘要不匹配|侧文件"):
        cohort.create(source, dest, expected="a" * 64, seed=0, run=None)
    assert not list(tmp_path.glob("cohort-*"))
    assert source.read_bytes() == b"original"
    assert dest.read_bytes() == b"private" if dest.exists() else fault != "exists"


def test_seed_copy_keeps_complete_documents_and_no_private_draft(tmp_path):
    from tests.frozen_smoke import PROJECT

    library = cohort.repository.Repository(tmp_path / "test.sqlite3")
    library.initialize(PROJECT / "src/vastarmorai-materials")
    original = tmp_path / "原始 证据.sqlite3"
    cohort.backup.export_database(library.path, original)
    expected = digest_file(original)
    before = cohort.portable.inspect_file(original)
    dest = tmp_path / "分层样本.sqlite3"
    with Report(tmp_path, "S0", "cohort").recording() as run:
        selected = cohort.create(original, dest, expected=expected, seed=6742, run=run)
    assert digest_file(original) == expected
    assert before.complete and cohort.portable.inspect_file(original) == before
    after = cohort.portable.inspect_file(dest)
    assert not after.complete and len(after.versions) == 1 and before.uuid != after.uuid
    assert not list(tmp_path.glob("cohort-*"))
    assert cohort.inventory(dest).documents == len(selected) < cohort.inventory(original).documents
    assert {r.section for r in selected} == set(cohort.CATEGORY_DIRECTORIES)
    assert all(row.path not in run.path.read_text(encoding="utf-8") for row in selected)
    assert all(row.query and row.identifiers().keys() == {"item", "query", "expected"} for row in selected)
    assert all(all(digest in run.path.read_text(encoding="utf-8") for digest in row.identifiers().values())
               for row in selected)
    with cohort.database.reader(dest) as db:
        assert db.execute("SELECT count(*) FROM versions").fetchone() == (1,)
        assert not db.execute("SELECT 1 FROM tasks").fetchone()
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


def test_selection_refuses_working_databases_and_partial_exports(tmp_path):
    from tests import deep_samples

    working = deep_samples.snapshot(tmp_path / "样本")
    single = tmp_path / "单版.sqlite3"
    cohort.backup.export_database(working, single, version=cohort.database.head(working).active)
    dest = tmp_path / "抽样.sqlite3"
    for source in (working, single):
        original = digest_file(source)
        with pytest.raises(ValueError):
            cohort.create(source, dest, expected=original, seed=0, run=None)
        assert original == digest_file(source)
        assert not list(tmp_path.glob("cohort-*")) and not dest.exists()
