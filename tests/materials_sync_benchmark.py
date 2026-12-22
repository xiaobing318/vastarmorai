"""用相同的离线响应、初始库和业务时间对比历史版本和当前资料更新。

从仓库根目录运行 .venv/bin/python tests/materials_sync_benchmark.py
默认对照 99a2473 和 87cdd82，--baseline-only 只测 99a2473。
--matrix 另行对照 ded693e 和候选采集参数。计时覆盖任务启动到本地发布和收尾。
"""
from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import signal
from statistics import median
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import anyio
import httpcore


ROOT = Path(__file__).resolve().parents[1]
BASE = "99a2473"
PRIOR = "87cdd82"
SOURCES = ("src", "src/vastarmorai-mcp-materials/src", "src/vastarmorai-mcp-websearch/src")
PACKAGES = ("src/vastarmorai_service_manager", *SOURCES[1:])
SITE = "https://www.vastarmor.com.cn"
BRAND = SITE + "/brand/"
NEWS = SITE + "/news/"
SEED = f"""+++
title = "品牌愿景"
section = "AboutVASTARMOR"
source_url = "{BRAND}"
source_status = "body_verified"
verified_at = "2026-10-01"
transcription_status = "not_required"
page_type = "brand_vision"
+++

# 品牌愿景

更新前的愿景
"""


def fixtures() -> tuple[dict[str, bytes], dict[str, bytes]]:
    pages = {BRAND: """<html><div class="about-title">品牌愿景</div>
        <div class="about-con"><p>更新后的愿景</p><img src="/static/0.svg"></div></html>""".encode()}
    cards = []
    for i in range(1, 5):
        path = f"/news/News{i}.html"
        cards.append(f'''<li><a href="{path}"><span class="tit">产品新闻 {i}</span>
            <span class="tiem">2026-12-0{i}</span></a></li>''')
        pages[SITE + path] = f"""<html><div class="news-info"><div class="info-title">
            <div class="title">产品新闻 {i}</div><div class="tiem">2026-12-0{i}</div></div>
            <div class="info-con"><p>第 {i} 篇正文</p><img src="/static/{i}.svg">
            <img src="/static/0.svg"></div></div></html>""".encode()
    pages[NEWS] = f"""<html><div class="news-list"><ul class="ul">{''.join(cards)}</ul></div>
        <div class="Pages"><a href="/news/" class="page-num page-num-current">1</a></div></html>""".encode()
    assets = {f"{SITE}/static/{i}.svg": f'<svg xmlns="http://www.w3.org/2000/svg"><title>{i}</title></svg>'.encode()
              for i in range(5)}
    return pages, assets


PAGES, ASSETS = fixtures()


class Clock(datetime):
    """只固定业务日期。限速、等待和计时都使用真实时钟。"""

    day = 18

    @classmethod
    def now(cls, tz=None):
        return cls.fromisoformat(f"2026-12-{cls.day}T10:00:00+08:00").astimezone(tz)


class Replay:
    def __init__(self, pages=PAGES, assets=ASSETS):
        self.pages, self.assets = pages, assets
        self.starts = []
        self.status = {}
        self.active = self.peak = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    def delay(self, url, cached):
        # 第一篇详情较慢，让并发请求可乱序完成。
        return 1.6 if url.endswith("News1.html") else .1 if cached else .65

    @asynccontextmanager
    async def stream(self, method, url, *, headers, **kwargs):
        assert method == "GET" and url not in self.status, url
        self.starts.append(monotonic())
        self.active += 1
        self.peak = max(self.active, self.peak)
        try:
            data = self.pages[url] if url in self.pages else self.assets[url]
            tag = f'"{sha256(data).hexdigest()}"'
            cached = headers.get("if-none-match") == tag
            self.status[url] = 304 if cached else 200
            await anyio.sleep(self.delay(url, cached))
            yield httpcore.Response(self.status[url], headers={"etag": tag}, content=b"" if cached else data)
        finally:
            self.active -= 1


def evidence(repo, expected_pages=PAGES, expected_assets=ASSETS) -> str:
    from vastarmorai_mcp_materials import database
    from vastarmorai_service_manager.materials_sync import repository

    with database.reader(repo.path) as db:
        # 先分别验封并逐个检查 BLOB，再比较所有保留版本的实际证据。
        repository._validate(db, full=True)
        docs = [(v, p, raw, json.loads(source), status, verified, restriction)
                for v, p, raw, source, status, verified, restriction in db.execute(
                    "SELECT version,path,raw,source,status,verified,restriction FROM documents ORDER BY 1,2")]
        pages = db.execute("SELECT version,path,digest FROM source_pages ORDER BY 1,2").fetchall()
        assets = [(v, u, digest, json.loads(meta)) for v, u, digest, meta in db.execute(
            "SELECT version,url,digest,metadata FROM assets ORDER BY 1,2")]
        links = db.execute("SELECT version,path,position,url FROM links ORDER BY 1,2,3").fetchall()
        # 用首次出现的顺序替换随机标识，保留跨版本的身份关系。
        ids = {}
        identities = [(v, p, ids.setdefault(uid, len(ids)), alias, review) for v, p, uid, alias, review in db.execute(
            "SELECT version,path,identity,alias,review FROM identities ORDER BY 1,2")]
    sources = {(v, p): s for v, p, _, s, *_ in docs}
    assert len(pages) == len(expected_pages) and {
        sources[v, p]["url"]: digest for v, p, digest in pages
    } == {url: sha256(data).hexdigest() for url, data in expected_pages.items()}
    assert {u: digest for _, u, digest, _ in assets} == {
        u: sha256(data).hexdigest() for u, data in expected_assets.items()}
    data = [docs, pages, assets, links, identities]
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def seed_database(folder: Path) -> None:
    from vastarmorai_service_manager.materials_sync import repository

    seed = folder / "seed"
    doc = seed / "AboutVASTARMOR/BrandVision/index.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(SEED, encoding="utf-8")
    repository.Repository(folder / "cold.sqlite3").initialize(seed)


def measure(folder: Path, baseline: bool) -> dict:
    from vastarmorai_service_manager.materials_sync import adapters, engine, fetcher, repository

    cold, warm = folder / "cold.sqlite3", folder / "warm.sqlite3"
    seed = folder / "seed"
    if baseline:
        seed_database(folder)
    result = {}
    for mode, initial in (("cold", cold), ("warm", warm)):
        Clock.day = 18 if mode == "cold" else 19
        trials, signatures, peaks = [], set(), []
        for i in range(3):
            with TemporaryDirectory(dir=folder) as tmp:
                repo = repository.Repository(Path(tmp) / "materials.sqlite3")
                shutil.copyfile(initial, repo.path)
                repo.initialize(seed)
                replay = Replay()
                with (patch.object(adapters, "SEEDS", (BRAND, NEWS)), patch.object(engine, "datetime", Clock),
                      patch.object(repository, "datetime", Clock),
                      patch.object(fetcher, "public_connection_pool", lambda **_: replay)):
                    start = monotonic()
                    repo.start(mode, "update")
                    report = engine.run(repo, check=False, cancelled=lambda: False,
                                        progress=lambda row: repo.progress(mode, row))
                    if candidate := report["candidate"]:
                        repo.activate(candidate, 1, task=mode, report=report)
                    repo.finish(mode, "success", report)
                    trials.append(monotonic() - start)
                assert report["complete"] and not report["missingAssets"], report
                assert report["candidate"] == (2 if mode == "cold" else None)
                assert replay.status == {**dict.fromkeys(PAGES, 200), **dict.fromkeys(ASSETS, 200 if mode == "cold" else 304)}
                assert 0 < replay.peak <= (1 if baseline else 4)
                assert min(b - a for a, b in zip(replay.starts, replay.starts[1:])) >= (1 if baseline else .5) - .01
                peaks.append(replay.peak)
                signatures.add(evidence(repo))
                if baseline and mode == "cold" and i == 0:
                    shutil.copyfile(repo.path, warm)
        assert len(signatures) == 1, f"{mode} 三轮证据不同"
        result[mode] = {"seconds": trials, "median": median(trials), "peak": max(peaks),
                        "counts": report["counts"], "evidence": signatures.pop()}
    return result


def archive(folder: Path, revision: str) -> Path:
    source = folder / revision
    files = subprocess.check_output(["git", "archive", revision, *PACKAGES], cwd=ROOT)
    with tarfile.open(fileobj=BytesIO(files)) as tar:
        tar.extractall(source, filter="data")
    return source


def worker(folder: Path, source: Path, command: str, *args: str) -> dict:
    env = os.environ.copy()
    env.pop("_VASTARMORAI_HOME_HANDOFF", None)
    env["VASTARMORAI_HOME"] = str(folder / "home")
    raw = subprocess.check_output([sys.executable, "-IB", str(Path(__file__).resolve()), command,
                                   str(folder), *args], cwd=source, env=env)
    return json.loads(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--baseline-only", action="store_true", help="只测 99a2473")
    options.add_argument("--matrix", action="store_true", help="对照 ded693e，测采集参数、慢图和微信补采")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="materials-sync-") as tmp:
        folder = Path(tmp)
        if args.matrix:
            from tests.materials_sync_matrix import matrix
            return matrix(folder)

        def run(revision: str | None) -> dict:
            result = worker(folder, archive(folder, revision) if revision else ROOT, "_measure")
            print(revision or "工作区", json.dumps(result, ensure_ascii=False), flush=True)
            return result

        old = run(BASE)
        if args.baseline_only:
            return 0
        prior = run(PRIOR)
        new = run(None)
        passed = True
        for mode in old:
            gain = 1 - new[mode]["median"] / old[mode]["median"]
            recent = new[mode]["median"] / prior[mode]["median"] - 1
            same = all(old[mode][key] == prior[mode][key] == new[mode][key] for key in ("counts", "evidence"))
            print(f"{mode} 相对 {BASE} 耗时下降 {gain:.1%}，相对 {PRIOR} 耗时变化 {recent:+.1%}，"
                  f"三版证据和计数{'一致' if same else '不一致'}")
            passed &= same and gain >= .30
        return int(not passed)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    if sys.argv[1:2] in (["_measure"], ["_trial"]):
        sys.path[:0] = [str(Path.cwd() / path) for path in SOURCES]
    if sys.argv[1:2] == ["_measure"]:
        print(json.dumps(measure(Path(sys.argv[2]), Path.cwd().name == BASE)))
    elif sys.argv[1:2] == ["_trial"]:
        from tests.materials_sync_matrix import trial
        print(json.dumps(trial(Path(sys.argv[2]), *sys.argv[3:])))
    else:
        signal.signal(signal.SIGTERM, lambda sig, _: sys.exit(128 + sig))
        raise SystemExit(main())
