"""离线回放主站与微信，按实测耗时筛选采集档位。入口见 materials_sync_benchmark.py。"""
from __future__ import annotations

from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from hashlib import sha256
from html import escape
from itertools import pairwise
import json
from pathlib import Path
import shutil
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import anyio
import httpcore

from tests.materials_sync_benchmark import (
    ASSETS, BRAND, NEWS, PACKAGES, PAGES, ROOT, SITE, Clock, Replay, archive, evidence, seed_database, worker,
)


BASE = "ded693e"
PROFILES = {
    "A": (2, 4, 2, 2, 45, 2000),  # 归档基线，使用原版默认参数。
    "B": (2, 4, 2, 2, 120, 6000),
    "C": (3, 8, "auto", 3, 120, 6000),
    "D": (4, 8, "auto", 3, 120, 6000),
    "E": (4, 12, "auto", 3, 120, 6000),
    "F": (6, 16, "auto", 3, 120, 6000),
    "G": (8, 24, "auto", 3, 120, 6000),
}
MAIN = ("cold-update", "warm-update", "cold-check", "warm-check")
POOLS = {"balanced": "CDE", "performance": "FG"}
EXTRA = {"cold-update": ("D-parser2", "D-parser8"), "slow-assets": ("D-single",)}
ALBUM = "https://mp.weixin.qq.com/mp/appmsgalbum?__biz=abc%3D%3D&action=getalbum&album_id=12"
ARTICLE = "https://mp.weixin.qq.com/s?__biz=abc%3D%3D&mid=111&idx=1&sn=" + "1" * 32


def _gif(index: int) -> bytes:
    # 颜色各异的 1×1 GIF，每张图须独立通过校验并归档。
    return (b"GIF89a\x01\0\x01\0\x80\0\0" + bytes([index]) * 3
            + b"\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02D\x01\0;")


def _wechat() -> tuple[dict, dict]:
    photos = {f"https://mmbiz.qpic.cn/mmbiz_gif/p{i}/640?wx_fmt=gif": _gif(i) for i in range(8)}
    images = "".join(f'<img data-src="{url}">' for url in photos)
    # 保留首页导航、专辑身份、文章日期及正文核验。只替换最底层 HTTP 连接池。
    home = f"""<html><body><div class="header"><ul>
        <li><a href="/service/">服务支持</a><dl><dd><a href="/policy/">保修</a></dd></dl></li>
        <li><a href="/media/">社群媒体</a><dl><dd><a href="{escape(ALBUM)}">产品评测</a></dd></dl></li>
        </ul></div><div class="hoem-banner"><a href="/brand/"><img src="/static/top.png"></a></div>
        <div class="footer"><div class="haoma">400-000-0000</div><div class="code_box">
        <div><img src="/static/code.png"><div class="txt">二维码</div></div></div></div></body></html>"""
    album = f"""<html><script>window.cgiData={{albumId:'12',article_count:'1'}}</script>
        <li class="js_album_item" data-link="{escape(ARTICLE)}" data-title="产品评测首篇"
        data-pos_num="1" data-msgid="111" data-itemidx="1">
        <span class="js_article_create_time">1790754382</span></li></html>"""
    article = f"""<html><h1 id="activity-name">产品评测首篇</h1><a id="js_name">瀚铠</a>
        <div id="js_content"><p>评测正文</p>{images}</div><script>var ct = "1790754382"</script></html>"""
    return {SITE + "/": home.encode(), ALBUM: album.encode(), ARTICLE: article.encode()}, photos


class MatrixReplay(Replay):
    def __init__(self, scene):
        self.scene = scene
        if scene == "wechat":
            super().__init__(*_wechat())
        elif scene == "slow-assets":
            # 额外 15 张 GIF，首张很慢，令后续请求有机会填满一个或两个结果窗口。
            photos = {f"{SITE}/static/{i}.gif": _gif(i) for i in range(15)}
            tags = "".join(f'<img src="{url}">' for url in photos).encode()
            brand = PAGES[BRAND].replace(b"<img ", tags + b"<img ")
            super().__init__({**PAGES, BRAND: brand}, {**photos, **ASSETS})
        else:
            super().__init__()

    def delay(self, url, cached):
        if self.scene == "wechat":
            return .12 if url in self.pages else 1.65 if url == next(iter(self.assets)) else .95
        if url.endswith("/0.gif"):
            return 3.4
        if url.endswith("News1.html"):
            return .95
        return .08 if cached else .36

    def verify(self, profile, report):
        rate, concurrent, *_ = PROFILES[profile[0]]
        warm = self.scene.startswith("warm")
        expected = {**dict.fromkeys(self.pages, 200), **dict.fromkeys(self.assets, 304 if warm else 200)}
        assert self.status == expected, self.status
        counts = report["counts"]
        assert counts["requests"] == len(expected) and counts["assets"] == len(self.assets)
        assert counts["bytes"] == sum(map(len, self.pages.values())) + (0 if warm else sum(map(len, self.assets.values())))
        assert 0 < self.peak <= concurrent and not self.active
        interval = min(b - a for a, b in pairwise(self.starts))
        assert interval >= 1 / rate - .01, (profile, interval)
        metrics = {"peak": self.peak, "minInterval": interval}
        if profile != "A":
            stats = report["collection"]
            assert stats["peakInFlight"] == self.peak
            assert stats["notModified"] == (len(self.assets) if warm else 0)
            assert not any(stats[k] for k in ("retries", "redirects", "timeouts", "throttled", "budgetReasons"))
            assert 0 < stats["peakParsers"] <= stats["effectiveThreads"]
            metrics.update(peakParsers=stats["peakParsers"], effectiveThreads=stats["effectiveThreads"])
            if self.scene != "wechat":
                assets = stats["mainAssets"]
                assert assets["successful"] == assets["total"] == len(self.assets)
                assert not (assets["failed"] or assets["unattempted"])
                window = concurrent if concurrent <= 4 or profile == "D-single" else min(24, 2 * concurrent)
                assert 0 < assets["peakBuffered"] <= window
                metrics.update(peakBuffered=assets["peakBuffered"], peakBufferedBytes=assets["peakBufferedBytes"])
        if self.scene == "wechat":
            wx = report["external"]
            assert wx["complete"] and wx["articles"] == wx["verified"] == wx["albums"] == 1, wx
            assert wx["images"] == len(self.assets) and wx["requests"] == len(expected), wx
            assert list(self.status)[:3] == list(self.pages)
            assert self.peak <= (1 if profile == "A" else min(2, concurrent))
            metrics["wechatMinInterval"] = min(b - a for a, b in pairwise(self.starts[1:]))
            assert metrics["wechatMinInterval"] >= .5 - .01
        else:
            assert counts["pages"] == counts["records"] == len(self.pages)
        return metrics


def _run(repo, scene, profile, replay) -> tuple[float, dict, list]:
    from vastarmorai_service_manager.materials_sync import adapters, engine, external, fetcher, repository

    assert Path(engine.__file__).resolve().is_relative_to(Path.cwd()), engine.__file__
    options = {}
    window = nullcontext()
    if profile != "A":
        from vastarmorai_service_manager.materials_sync.limits import CrawlLimits
        limits = CrawlLimits(*PROFILES[profile[0]])
        if profile.startswith("D-parser"):
            limits = replace(limits, parser_threads=int(profile.removeprefix("D-parser")))
        if profile == "D-single":
            window = patch.object(engine._Round, "asset_window", property(lambda r: r.limits.max_in_flight))
        options["limits"] = limits
    action = "supplement" if scene == "wechat" else "check" if scene.endswith("check") else "update"
    parent = repo.head().active
    writes = []
    put_blob = repo.put_blob

    def save(data):
        digest = put_blob(data)
        writes.append(digest)
        return digest

    with (patch.object(adapters, "SEEDS", (BRAND, NEWS)), patch.object(engine, "datetime", Clock),
          patch.object(repository, "datetime", Clock), patch.object(external, "time", lambda: Clock.now().timestamp()),
          patch.object(fetcher, "public_connection_pool", lambda **_: replay), patch.object(repo, "put_blob", save),
          window):
        start = monotonic()
        repo.start(scene, action)
        report = engine.run(repo, check=action == "check", supplement=action == "supplement",
                            cancelled=lambda: False, progress=lambda row: repo.progress(scene, row), **options)
        if profile != "A":
            assert report["collection"]["settings"] == limits.as_dict()
            assert report["collection"]["effectiveThreads"] == limits.effective_threads
        assert report["complete"] and not report.get("missingAssets"), report
        assert report["candidate"] == (2 if action != "check" and parent == 1 else None), report
        if candidate := report["candidate"]:
            repo.activate(candidate, parent, task=scene, report=report)
        repo.finish(scene, "success", report)
        if action != "check":
            external.committed(repo, report)
        return monotonic() - start, report, writes


def trial(folder: Path, scene: str, profile: str = "") -> dict:
    if scene == "faults":
        return anyio.run(_faults)
    from vastarmorai_service_manager.materials_sync import repository

    warm, check = scene.startswith("warm"), scene.endswith("check")
    Clock.day = 19 if warm else 18
    if not (folder / "cold.sqlite3").exists():
        assert profile == "A" and scene == "cold-update"
        with patch.object(repository, "datetime", Clock):
            seed_database(folder)
    with TemporaryDirectory(dir=folder) as tmp:
        repo = repository.Repository(Path(tmp) / "materials.sqlite3")
        shutil.copyfile(folder / ("warm.sqlite3" if warm else "cold.sqlite3"), repo.path)
        repo.initialize(folder / "seed")
        replay = MatrixReplay(scene)
        pages = {ARTICLE: replay.pages[ARTICLE]} if scene == "wechat" else replay.pages
        assets = replay.assets
        if check and not warm:
            pages = assets = {}
        before = evidence(repo, pages, assets) if check else None
        seconds, report, writes = _run(repo, scene, profile, replay)
        metrics = replay.verify(profile, report)
        signature = evidence(repo, pages, assets)
        if check:
            assert before == signature and not writes
        if scene == "cold-update" and profile == "A" and not (folder / "warm.sqlite3").exists():
            shutil.copyfile(repo.path, folder / "warm.sqlite3")
        # 比较有序的变更及原件写入，不要求并行 HTTP 响应按同一顺序完成。
        ordered = [writes, report["changes"], report["external"], report.get("coverage"), report.get("discovery")]
        order = sha256(json.dumps(ordered, sort_keys=True).encode()).hexdigest()
        return dict(seconds=seconds, counts=report["counts"], evidence=signature, order=order, **metrics)


class FaultReplay(Replay):
    """仅故障及预算边界试验推进模拟时间，所有正常场景仍使用真实时钟。"""

    def __init__(self, *responses):
        super().__init__()
        self.now = 0.
        self.responses = iter(responses)

    async def sleep(self, seconds):
        self.now += seconds

    @asynccontextmanager
    async def stream(self, method, url, **kwargs):
        self.starts.append(self.now)
        response = next(self.responses, 200)
        if isinstance(response, Exception):
            raise response
        yield response if isinstance(response, httpcore.Response) else httpcore.Response(response, content=b"x")


@asynccontextmanager
async def _simulate(replay, **changes):
    from vastarmorai_service_manager.materials_sync import fetcher
    from vastarmorai_service_manager.materials_sync.limits import CrawlLimits

    limits = replace(CrawlLimits(*PROFILES["D"]), **changes)
    with (patch.object(fetcher, "public_connection_pool", lambda **_: replay),
          patch.object(fetcher, "monotonic", lambda: replay.now), patch.object(anyio, "sleep", replay.sleep)):
        async with fetcher.Fetcher(lambda: False, limits=limits) as client:
            yield client


async def _faults() -> dict:
    from vastarmorai_service_manager.materials_sync.fetcher import BudgetExceeded

    async def exhausted(client, reason):
        try:
            await client.get(BRAND)
        except BudgetExceeded:
            assert client.stats["budgetReasons"] == [reason], client.stats
        else:
            raise AssertionError(f"未执行预算限制 {reason}")

    data = {}
    for retries in (2, 3, 4):
        replay = FaultReplay(*(httpcore.ReadTimeout("离线超时") for _ in range(4)))
        async with _simulate(replay, network_retries=retries) as client:
            try:
                ok = (await client.get(BRAND)).status == 200
            except ValueError as exc:
                assert not isinstance(exc, BudgetExceeded) and "ReadTimeout" in str(exc)
                ok = False
            assert ok == (retries == 4) and client.stats["retries"] == retries
            assert replay.starts == [2 ** n - 1 for n in range(retries + 1)]
            data[f"retries{retries}"] = dict(starts=replay.starts, success=ok)
    for minutes in (45, 90, 120):
        replay = FaultReplay()
        async with _simulate(replay, max_round_minutes=minutes) as client:
            replay.now = minutes * 60 - 1
            await client.get(BRAND)
            replay.now += 1
            await exhausted(client, "time")
            assert client.requests == len(replay.starts) == 1
            data[f"minutes{minutes}"] = dict(last=replay.starts[-1], refused=replay.now)
    for count in (2000, 4000, 6000):
        replay = FaultReplay()
        async with _simulate(replay, max_requests=count) as client:
            for _ in range(count):
                await client.get(BRAND)
            await exhausted(client, "requests")
            assert client.requests == len(replay.starts) == count
            data[f"maxRequests{count}"] = dict(sent=client.requests, last=replay.starts[-1])
    for status in (429, 503):
        replay = FaultReplay(httpcore.Response(status, headers={"retry-after": "7"}))
        async with _simulate(replay) as client:
            await client.get(BRAND)
            await client.get(NEWS)
            assert replay.starts == [0., 7., 8.] and client.stats["throttled"] == 1
            data[f"http{status}"] = replay.starts
    replay = FaultReplay(httpcore.Response(429, headers={"retry-after": "9" * 5000}))
    async with _simulate(replay) as client:
        await exhausted(client, "wait")
        assert replay.starts == [0.]
        data["excessiveRetryAfter"] = dict(sent=client.requests, reasons=client.stats["budgetReasons"])
    return data


def _ranking(times: dict) -> dict:
    result = {}
    for pool, profiles in POOLS.items():
        eligible = {}
        for profile in profiles:
            if (all(times[scene][profile] <= .80 * times[scene]["A"] for scene in MAIN)
                    and times["wechat"][profile] <= .85 * times["wechat"]["A"]):
                eligible[profile] = sum(times[scene][profile] for scene in MAIN)
        result[pool] = []
        while eligible and len(result[pool]) < 2:
            bound = min(eligible.values()) * 1.05
            # The small replay can leave D and E indistinguishable. Break ties by load.
            name = min((p for p, elapsed in eligible.items() if elapsed <= bound),
                       key=lambda p: (PROFILES[p][1], PROFILES[p][0]))
            result[pool].append((name, eligible.pop(name)))
    return result


def _show(label, data):
    print(label, json.dumps(data, ensure_ascii=False), flush=True)


def matrix(folder: Path) -> int:
    # 两侧都冻结代码，导入、复制、验封和生成摘要不计入采集耗时。
    baseline = archive(folder, BASE)
    current = folder / "workspace"
    for package in PACKAGES:
        shutil.copytree(ROOT / package, current / package, ignore=shutil.ignore_patterns("__pycache__"))
    _show(f"A={BASE}，参数依次为每秒请求、并发、解析线程、网络重试、分钟和请求上限", PROFILES)
    _show("D 单因素故障与预算边界（模拟秒）", worker(folder, current, "_trial", "faults"))
    times = {}
    for scene in (*MAIN, "slow-assets", "wechat"):
        profiles = (*PROFILES, *EXTRA.get(scene, ()))
        results = {profile: [] for profile in profiles}
        for index in range(3):
            offset = index * len(profiles) // 3
            order = profiles[offset:] + profiles[:offset]
            print(f"{scene} 第 {index + 1} 轮 {' '.join(order)}", flush=True)
            for profile in order:
                sample = worker(folder, baseline if profile == "A" else current, "_trial", scene, profile)
                results[profile].append(sample)
                for key in ("counts", "evidence", "order"):
                    expected = results["A"][0][key]
                    assert sample[key] == expected, (scene, profile, index + 1, key, expected, sample[key])
        _show(f"{scene} 全组一致", {k: results["A"][0][k] for k in ("counts", "evidence", "order")})
        times[scene] = {}
        for profile, samples in results.items():
            seconds = [sample["seconds"] for sample in samples]
            elapsed = times[scene][profile] = median(seconds)
            measures = {key: min(row[key] for row in samples) for key in ("minInterval", "wechatMinInterval")
                        if key in samples[0]}
            for key in ("peak", "effectiveThreads", "peakParsers", "peakBuffered", "peakBufferedBytes"):
                if key in samples[0]:
                    measures[key] = max(row[key] for row in samples)
            _show(f"{scene} {profile}", dict(seconds=seconds, median=elapsed, gain=1 - elapsed / times[scene]["A"],
                                             **measures))
    _show("D 解析线程单因素，冷更新中位秒", {n: times["cold-update"][p] for n, p in
                                             ((2, "D-parser2"), (8, "D-parser8"), ("auto", "D"))})
    _show("D 原件窗口单因素，慢首图更新中位秒", {p: times["slow-assets"][p] for p in ("D-single", "D")})
    top = _ranking(times)
    _show("主站四项各降低至少 20% 且微信降低至少 15% 的各池前二（主站四项中位秒之和）", top)
    return int(not all(top.values()))
