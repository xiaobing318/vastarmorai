"""Select complete, repeatable originals before any model sees the comparison set."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from tests.materials_capture import inventory
from tests.validation_report import Report, digest_file
from vastarmorai_mcp_materials import database, official_copies
from vastarmorai_mcp_materials.documents import _first_heading, _two_column_table_cells
from vastarmorai_mcp_materials.materials import CATEGORY_DIRECTORIES
from vastarmorai_mcp_runtime.paths import checked_path
from vastarmorai_service_manager.materials_sync import backup, official_store, portable, repository


@dataclass(frozen=True)
class Original:
    section: str
    path: str
    fingerprint: str
    eligible: bool
    restricted: bool
    links: int
    roles: frozenset[str]
    query: str = field(repr=False, default="")
    expected: tuple[str, ...] = field(repr=False, default=())

    def identifiers(self):
        return dict(item=self.fingerprint, query=sha256(self.query.encode()).hexdigest(),
                    expected=sha256(json.dumps(self.expected, separators=(",", ":")).encode()).hexdigest())


def _parameter(line):
    """Keep an exact field and value together, including the unit and qualifiers."""
    if table := _two_column_table_cells(line):
        return table
    if pair := re.fullmatch(r"(?:[-*+] )?([^：:|/\n]{1,36})[：:][ \t]*([^\n]{1,100})", line.strip()):
        return pair[1].strip(), pair[2].strip()
    return ()


def question(raw: str, source: dict) -> tuple[str, tuple[str, ...]]:
    """Choose once, before inference. Neither a later excerpt nor an answer can write the gold field."""
    metadata, body = official_copies.page(raw)
    title = str(metadata.get("title") or _first_heading(body) or metadata.get("source_url") or "未命名资料").strip()
    facts = source.get("facts", {})
    owner = next(iter(facts.get("skus", ())), title)
    fields = [pair for line in body.splitlines() if (pair := _parameter(line))]
    labels = []
    for name in ("specifications", "overview"):
        for pair in facts.get(name, ()):
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                labels.append((str(pair[0]).strip(), str(pair[1]).strip()))
    for label, value in (*labels, *fields):
        if (label and value and label not in ("参数", "字段", "项目", "型号", "产品编号")
                and re.search(r"\w", label) and value not in owner and "http" not in value
                and not value.startswith("//") and (label, value) in fields):
            return f"{owner[:96]} {label[:36]}", (label, value)
    return title[:128], ()


def _originals(store: repository.Repository) -> dict[str, Original]:
    """Derive eligibility from the application's ordinary backfill selection, including source-only pages."""
    revision, eligible = official_store.pending(store, "0" * 64)
    available = set(eligible)
    result = {}
    with database.reader(store.path) as db:
        head = database.read_head(db)
        if head.revision != revision:
            raise ValueError("抽取期间资料库已变化")
        for path, section, raw, source, restricted in db.execute(
                "SELECT path,section,raw,source,restriction FROM documents WHERE version=?", (head.active,)):
            if section not in CATEGORY_DIRECTORIES:
                raise ValueError("官网样本包含其他来源")
            meta, _ = official_copies.page(raw)
            links = list(db.execute(
                "SELECT l.position,l.url,a.digest,json_extract(a.metadata,'$.mime') FROM links AS l "
                "JOIN assets AS a USING(version,url) WHERE l.version=? AND l.path=? ORDER BY l.position",
                (head.active, path)))
            page = db.execute("SELECT digest FROM source_pages WHERE version=? AND path=?",
                              (head.active, path)).fetchone()
            roles = set()
            if meta.get("page_type") == "product_detail":
                roles.add("product")
            if not links:
                roles.add("text")
            if any(line.strip().startswith("|") and line.count("|") >= 3 for line in raw.splitlines()):
                roles.add("table")
            for _, _, _, mime in links:
                if (mime or "").startswith("image/"):
                    roles.add("image")
                if mime == "application/pdf":
                    roles.add("pdf")
                if "spreadsheet" in (mime or ""):
                    roles.add("workbook")
            # Paths and order participate in identity. Do not log them.
            original = json.loads(source)
            payload = [path, section, raw, original, restricted, page, links]
            digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            result[path] = Original(section, path, digest, path in available, bool(restricted),
                                    len(links), frozenset(roles), *question(raw, original))
    return result


def select(rows: list[Original], seed: int) -> list[Original]:
    """One representative per section plus uncovered modalities. Never select by model output."""
    if type(seed) is not int or len({row.path for row in rows}) != len(rows):
        raise ValueError("抽样种子或逻辑路径不唯一")
    selected = []

    def choose(pool):
        # Prefer an eligible original of median attachment count. A keyed tie break
        # keeps the result independent of filesystem, iteration and SQLite order.
        tier = min((not r.eligible, r.restricted) for r in pool)
        candidates = [r for r in pool if (not r.eligible, r.restricted) == tier]
        middle = sorted(r.links for r in candidates)[len(candidates) // 2]
        selected.append(min(candidates, key=lambda r: (
            abs(r.links - middle), sha256(f"{seed}\n{r.path}".encode()).digest())))

    for section in sorted(CATEGORY_DIRECTORIES):
        pool = [r for r in rows if r.section == section]
        if not pool:
            raise ValueError(f"官网样本缺少业务分类 {section}")
        choose(pool)
    for role in ("product", "workbook", "pdf", "image", "table", "text"):
        pool = [r for r in rows if role in r.roles and r.eligible]
        if pool and not any(r in selected for r in pool):
            choose(pool)
    if not any(r.eligible for r in selected):
        raise ValueError("无可由后台处理的原始资料")
    return selected


def create(source: Path, destination: Path, *, expected: str, seed: int, run: Report) -> list[Original]:
    """Fork an isolated version through normal staging. The frozen source is never opened for writing."""
    source = checked_path(source.absolute())
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("样本目标已存在")
    if any(source.with_name(source.name + suffix).exists() for suffix in ("-journal", "-wal", "-shm")):
        raise ValueError("冻结原件仍有数据库侧文件")
    with TemporaryDirectory(dir=destination.parent, prefix="cohort-") as temporary:
        scratch = Path(temporary) / "materials.sqlite3"
        with source.open("rb") as reader, scratch.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
        if digest_file(scratch) != expected:
            raise ValueError("原件快照摘要不匹配")
        # Only the independent copy may lose its transport seal and receive a new identity.
        if not portable.inspect_file(scratch).complete:
            raise ValueError("分层抽样需使用原件整库导出")
        original = inventory(scratch)
        portable.prepare_import(scratch, None, sha256=expected)
        if inventory(scratch) != original:
            raise ValueError("导入抽样副本时原件发生变化")
        store = repository.Repository(scratch)
        before = _originals(store)
        selected = select(list(before.values()), seed)
        keep = {r.path: r for r in selected}
        head = store.head()
        if removed := before.keys() - keep.keys():
            version = store.stage(head.active, dict.fromkeys(removed), expected_revision=head.revision)
            store.activate(version, head.active, max_versions=1)
        head = store.head()
        ready = scratch.parent / "sample.sqlite3"
        backup.export_database(scratch, ready, version=head.active, revision=head.revision)
        if _originals(repository.Repository(ready)) != keep or digest_file(source) != expected:
            raise ValueError("抽取后资料、证据、授权或后台处理范围发生变化")
        sample = inventory(ready)
        transfer = portable.inspect_file(ready)
        if transfer.complete or transfer.versions != (head.active,):
            raise ValueError("对比样本必须是剪枝后的单版导出")
        digest = transfer.sha256
        with ready.open("rb") as reader, destination.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
    if digest_file(destination) != digest:
        raise ValueError("样本文件写入后摘要不符")
    run.event("comparison-set", digests={"frozen": expected, "sourceCorpus": original.fingerprint,
              "sampleCorpus": sample.fingerprint, "sampleFile": digest}, seed=seed, total=len(before),
              eligible=sum(r.eligible for r in before.values()), selected=len(selected),
              comparison=sum(r.eligible for r in selected), pages=sample.pages, assets=sample.assets)
    for row in selected:
        run.event("sample-" + row.section, digests=row.identifiers(), eligible=row.eligible,
                  restricted=row.restricted, links=row.links, **dict.fromkeys(row.roles, True))
    return selected
