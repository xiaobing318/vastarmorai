"""Cross-check public navigation and grouped downloads without importing orphan details."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import replace
import re
from urllib.parse import urlsplit

from lxml import etree

from . import adapters
from .adapters import Page, Record, products, social
from .adapters.columns import excluded
from .adapters.contracts import ORIGIN
from .column_inventory import Columns
from .fetcher import BudgetExceeded, Fetcher, Response
from .ordered import _Pending, _tasks

_DOWNLOAD = ORIGIN + "/download/"
_MAP = ORIGIN + "/sitemap.xml"
_ALIASES = {ORIGIN + path for path in ("/product/", "/service/", "/media/")}
_NUMERIC = re.compile(r"/(?:list_[1-9][0-9]{0,7}/(?:[0-9]{1,10}\.html)?|wallpaper/[0-9]{1,10}\.html)")


def _canonical(url: str) -> str:
    # A historical case alias remains in the public carousel.
    return url.replace(ORIGIN + "/SuperAlloy/", ORIGIN + "/superAlloy/")


def _locations(raw: bytes) -> set[str]:
    parser = etree.XMLParser(no_network=True, resolve_entities=False, load_dtd=False)
    try:
        root = etree.fromstring(raw, parser=parser)
    except etree.XMLSyntaxError:
        raise ValueError("站点地图不是有效 XML") from None
    if root.getroottree().docinfo.doctype or etree.QName(root).localname != "urlset":
        raise ValueError("无法确认站点地图结构")
    urls = set()
    for item in root.findall("./{*}url"):
        target = urlsplit(item.findtext("{*}loc", "").strip())
        if (target.scheme not in ("http", "https") or target.netloc != "www.vastarmor.com.cn"
                or excluded(target.path)):
            continue
        if len(target.path) > 1024 or len(urls) >= 2000:
            raise ValueError("站点地图超出本轮发现上限")
        urls.add(_canonical(ORIGIN + (target.path or "/") + ("?…" if target.query else "")))
    if not urls:
        raise ValueError("站点地图没有可核对的中文官网地址")
    return urls


class Discovery:
    """One round owns all URL and SKU claims. No dynamic paths survive the round."""

    def __init__(self, progress: Callable[[dict], None] | None = None):
        self._progress = progress
        self.urls = set(adapters.SEEDS)
        self.pages: set[str] = set()
        self.errors: list[str] = []
        self._references: set[str] = set()
        self._unsupported: set[str] = set()
        self._unlisted: set[str] = set()
        self._sitemap: dict = {}
        self.columns = Columns()
        self.map_roots: set[str] = set()
        self.map_responses: dict[str, Response] = {}
        self._directories: dict[str, Record] = {}
        self._rows: dict[str, Record] = {}
        self._by_sku: dict[str, str] = {}
        self._members: dict[str, set[str]] = defaultdict(set)
        self.driver_conflicts: set[str] = set()
        self.drivers_complete = False
        self.wallpaper_conflicts: set[str] = set()
        self._wall_filters: dict[str, list[Record]] = {}

    def observe(self, url: str, page: Page, *, buffered: bool = False, fetcher: Fetcher | None = None) -> Page:
        if not buffered:
            self.pages.add(url)
            self.urls.update((url, *page.links))
            self._references.update(_canonical(item) for item in page.references)
            if len(self._references) > 2000:
                raise BudgetExceeded("官网关联地址数量超出限制")
            if fetcher and any(r.key == "catalog:products" for r in page.records):
                # The product adapter already verified all listed series and their leaves.
                fetcher.product_pages.update(page.links)
        if page.records and page.records[-1].page_type == "wallpaper_filter_catalog":
            if not buffered:
                self._wall_filters[url] = list(page.records[:-1])
            # A filter can corroborate the unfiltered listing, but cannot restore an absent item.
            return replace(page, records=(page.records[-1],))
        directory = next((r for r in page.records if r.page_type in {"driver_catalog", "driver_group"}
                          and "directory" in r.facts), None)
        if not directory:
            return page
        base = directory.facts["directory"]
        if not buffered:
            self._directories[url] = directory
        keep = []
        for row in page.records:
            if row.page_type != "driver_entry":
                keep.append(row)
                continue
            key = row.key
            previous = self._rows.get(key)
            overlap = {self._by_sku[s] for s in row.facts["skus"] if s in self._by_sku}
            if overlap and (not previous or row.title != previous.title or row.facts != previous.facts
                            or key in self._members[base]):
                # One overlapping SKU invalidates the binding of the whole grouped card.
                self.driver_conflicts.update({key, *overlap})
            if not buffered:
                self._members[base].add(key)
                for sku in row.facts["skus"]:
                    self._by_sku.setdefault(sku, key)
                self._rows.setdefault(key, row)
            if not previous:
                keep.append(row)
        return replace(page, records=tuple(keep))

    def _check_wallpapers(self, records: dict[str, Record]) -> None:
        groups = defaultdict(set)
        for url in self._wall_filters:
            groups[urlsplit(url).query].add(url)
        seen = {}
        for item in records.values():
            if item.page_type != "wallpaper_filter_catalog":
                continue
            query = urlsplit(item.source_url).query
            if set(item.facts["pages"]) != groups[query]:
                self.errors.append(f"壁纸筛选分页未互相印证 {item.source_url}")
                self.wallpaper_conflicts.add(item.key)
            for row in self._wall_filters[item.source_url]:
                prior = seen.setdefault((query, row.key), item.key)
                full = records.get(row.key)
                if prior != item.key or not full or row.facts != full.facts:
                    self.wallpaper_conflicts.update((row.key, item.key, prior))
        if self.wallpaper_conflicts:
            self.errors.append("壁纸筛选结果与官网完整列表存在差异")

    def _check_drivers(self, records: dict[str, Record]) -> bool:
        root = self._directories.get(_DOWNLOAD)
        if not root:
            return False
        groups = root.facts["groups"]
        bases = set(groups) or {_DOWNLOAD}
        pages = {base: {url for url, r in self._directories.items() if r.facts["directory"] == base}
                 for base in bases}
        consistent = (bases <= self._directories.keys()
                      and all(r.key in records and r.facts["groups"] == groups
                              and set(r.facts["pages"]) == pages.get(r.facts["directory"])
                              for r in self._directories.values()))
        if not consistent:
            self.errors.append("驱动总表、分组菜单或分页未能互相印证")
        if self.driver_conflicts:
            self.errors.append("驱动的型号、系统或下载记录在官网分组中不一致")
        return consistent and not self.driver_conflicts

    async def _audit_map(self, fetcher: Fetcher) -> None:
        """Check sitemap-only numeric paths without granting them authority over any live record."""
        try:
            response = await fetcher.get(_MAP)
            if response.status in (404, 410):
                self._sitemap = {"status": "absent"}
                return
            if response.url != _MAP:
                raise ValueError("站点地图发生跳转")
            urls = _locations(response.body)
        except BudgetExceeded:
            raise
        except ValueError as exc:
            self._sitemap = {"status": "unavailable", "reason": str(exc)}
            self.errors.append(f"站点地图未完成核对，{exc}")
            return
        extra = urls - self.urls - _ALIASES
        numeric = {item for item in extra if _NUMERIC.fullmatch(urlsplit(item).path) and "?" not in item}
        self._references.update(extra - numeric)
        pending = deque(sorted(numeric))
        missing, live, failed = [], [], []
        remaining = 8 * 1024 * 1024
        # Admit up to N responses and allocate cache space in discovery order.
        slots: deque[_Pending[Response]] = deque()
        async with _tasks() as group:
            while pending or slots:
                while pending and len(slots) < fetcher.limits.max_in_flight:
                    slot = _Pending[Response](pending.popleft())
                    group.start_soon(slot.run, fetcher.get)
                    slots.append(slot)
                if self._progress:
                    done = len(self.pages) + len(missing) + len(live) + len(failed)
                    self._progress({"phase": "pages", "done": done, "total": len(self.pages) + len(numeric),
                                    "bytes": fetcher.bytes})
                slot = slots.popleft()
                url = slot.url
                await slot.ready.wait()
                try:
                    result = slot.result()
                except BudgetExceeded:
                    raise
                except ValueError:
                    failed.append(url)
                    continue
                if result.url != url:
                    failed.append(url)
                elif result.status in (404, 410):
                    missing.append(url)
                else:
                    live.append(url)
                    if url.endswith("/") and len(result.body) <= remaining:
                        self.map_responses[url] = result
                        remaining -= len(result.body)
                del result
        self._references.update(live)
        self.map_roots = (extra - numeric) | set(live)
        self._sitemap = {"status": "partial" if failed else "checked", "discovered": len(urls),
                         "numericMissing": len(missing), "numericLive": sorted(live),
                         "failed": sorted(failed)}
        if failed:
            self.errors.append("站点地图部分历史数字地址无法核实")

    def validate(self, records: dict[str, Record]) -> None:
        self._check_wallpapers(records)
        self.drivers_complete = self._check_drivers(records)

    async def survey_map(self, fetcher: Fetcher) -> None:
        if ORIGIN + "/" in self.pages and self._references:
            await self._audit_map(fetcher)

    async def finish(self, fetcher: Fetcher, records: dict[str, Record], survey: bool = True) -> None:
        self.validate(records)
        if survey:
            await self.survey_map(fetcher)
        self.errors.extend(self.columns.validate())
        self._unsupported.update(self.columns.unsupported)
        products_index = records.get("catalog:products")
        series = set(products_index.facts.get("series", ())) if products_index else set()
        for reference in self._references - self.urls - _ALIASES:
            path = urlsplit(reference).path
            if (social.ARTICLE.fullmatch(path) or self.columns.unlisted(reference)
                    or products.DETAIL.fullmatch(path) and reference.rsplit("/", 1)[0] + "/" in series):
                self._unlisted.add(reference)
            else:
                self._unsupported.add(reference)
        if self._unsupported:
            self.errors.append(f"发现 {len(self._unsupported)} 个未适配的官网业务入口，详见覆盖报告")
            self.urls.update(self._unsupported)

    def report(self) -> dict:
        total = self._members.get(_DOWNLOAD, set())
        grouped = set().union(*(rows for key, rows in self._members.items() if key != _DOWNLOAD))
        groups = [{"url": url, "title": self._directories[url].facts["groups"][url], "entries": len(rows)}
                  for url, rows in self._members.items() if url != _DOWNLOAD and url in self._directories]
        return {"pages": len(self.pages), "unsupported": sorted(self._unsupported), "unlisted": sorted(self._unlisted),
                "sitemap": self._sitemap, "columns": self.columns.report(),
                "wallpapers": {"filterPages": len(self._wall_filters),
                               "conflicts": sorted(self.wallpaper_conflicts)},
                "drivers": {"groups": groups, "total": len(total), "groupOnly": sorted(grouped - total),
                            "totalOnly": sorted(total - grouped) if groups else [],
                            "conflicts": sorted(self.driver_conflicts), "complete": self.drivers_complete}}
