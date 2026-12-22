"""本轮新增公开栏目的归属、分页及详情核对。历史链接不能授予目录成员资格。"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import replace
from hashlib import sha256
import re

from .adapters import Page, Record
from .adapters.columns import eligible, eligible_single, section_for
from .fetcher import BudgetExceeded


KINDS = {"site_column", "site_article"}


def origin_key(role: str, url: str) -> str:
    """Preserve the required evidence type without retaining a pruned URL or its content."""
    return sha256(f"{role}\0{url}".encode()).hexdigest()


def _map_roots(edges: dict[str, set[str]]) -> set[str]:
    """Return all members of source components, including peer menus with no outside parent.

    Iterative Kosaraju traversal keeps a long chain within the page budget
    independent of the Python recursion limit.
    """
    parents = {url: set() for url in edges}
    for source, targets in edges.items():
        for target in targets:
            parents[target].add(source)
    seen, order = set(), []
    for start in edges:
        if start in seen:
            continue
        seen.add(start)
        stack = [(start, iter(edges[start]))]
        while stack:
            url, children = stack[-1]
            if (child := next(children, None)) is None:
                stack.pop()
                order.append(url)
            elif child not in seen:
                seen.add(child)
                stack.append((child, iter(edges[child])))
    roots = set()
    while order:
        start = order.pop()
        if start not in seen:
            continue
        component, pending = {start}, [start]
        seen.remove(start)
        while pending:
            for parent in parents[pending.pop()]:
                if parent in seen:
                    seen.remove(parent)
                    component.add(parent)
                    pending.append(parent)
        if all(parents[node] <= component for node in component):
            roots.update(component)
    return roots


class Columns:
    def __init__(self):
        self._candidates: dict[str, tuple[str, str]] = {}
        self._singles: dict[str, tuple[str, str]] = {}
        self.members: set[str] = set()
        self.standalone: set[str] = set()
        self._roots: dict[str, str] = {}
        self._map_only: set[str] = set()
        self.history: set[str] = set()
        self.origins: set[str] = set()
        self._ambiguous: set[str] = set()
        self.routes: dict[str, tuple[str, str]] = {}
        self.records: dict[str, Record] = {}
        self.unsupported: set[str] = set()
        self.incomplete: set[str] = set()
        self.disputes: dict[str, str] = {}
        self.verified: set[str] = set()

    def observe(self, url: str, page: Page) -> None:
        # Only a successfully accepted listing can introduce an article or pagination.
        parent = self.records.get(url)
        pages = set(parent.facts.get("pages", ())) if parent else set()
        entries = {item["url"] for item in parent.facts.get("entries", ())} if parent else set()
        for target, title, category in page.single_pages:
            if not eligible_single(target):
                continue
            if target in self._map_only and (target in self.routes or self._singles[target][0]):
                if self._singles[target] != (title, category):
                    self._ambiguous.add(target)
            elif target in self._map_only:
                # Only a real menu can establish a name and category. A map
                # placeholder is not a conflicting claim.
                self._map_only.discard(target)
                self._singles[target] = (title, category)
            elif self._singles.setdefault(target, (title, category)) != (title, category):
                self._ambiguous.add(target)
            if len(self._singles) > 2000:
                raise BudgetExceeded("官网单页入口数量超出限制")
        for target, title, category in page.columns:
            if not eligible(target):
                continue
            if target.endswith(".html") and target not in entries:
                continue
            root = self._roots[url] if target in pages or target.endswith(".html") else target
            previous = self._candidates.get(target)
            if not previous and len(self._candidates) >= 2000:
                raise BudgetExceeded("官网新增栏目和内容数量超出限制")
            if previous and target not in self._map_only and (
                    previous != (title, category) or root != self._roots[target]):
                self._ambiguous.add(target)
                continue
            if target in self._map_only and target in self.routes:
                if previous != (title, category) or root != self._roots[target]:
                    self._ambiguous.add(target)
                continue
            self._map_only.discard(target)
            self._roots[target] = root
            self._candidates[target] = (title, category)

    def sitemap(self, urls: set[str], history: set[str]) -> None:
        # A stale map may list a detached article, a page number or a withdrawn navigation item.
        self.history.update(history)
        self.history.update(url for url in urls if origin_key("menu", url) in self.origins)
        for url in sorted(urls - self.history - self._candidates.keys()):
            if eligible_single(url):
                # Only standalone pages at site root lack a possible parent inventory.
                # A map-only .html below a directory might be a withdrawn article.
                if url.count("/") == 3 and url not in self._singles:
                    self._singles[url] = ("", "AboutVASTARMOR")
                    self._map_only.add(url)
                continue
            numbered = re.search(r"_\d+/$", url) and not re.search(r"/list_\d+/$", url)
            if not eligible(url) or not url.endswith("/") or numbered:
                continue
            if len(self._candidates) >= 2000:
                raise BudgetExceeded("官网新增栏目和内容数量超出限制")
            self._map_only.add(url)
            self._roots[url] = url
            self._candidates[url] = ("", section_for(url) or "AboutVASTARMOR")

    def possible_single(self, url: str, articles: set[str]) -> bool:
        return url not in self.members and url not in articles and origin_key("article", url) not in self.origins

    def _pending_singles(self, seen: set[str], articles: set[str]):
        for url, label in self._singles.items():
            if url not in seen and self.possible_single(url, articles):
                yield url, label

    def map_entries(self, seen: set[str], articles: set[str]) -> dict[str, tuple[str, str]]:
        # A shortcut may be an independent parent of another mapped page,
        # or a detail of a mapped listing. Here it can only propose links.
        result = dict(self._pending_singles(seen, articles))
        result.update((url, self._candidates[url]) for url in sorted(self._map_only) if url.endswith("/"))
        return result

    def prefer_parents(self, links: dict[str, dict[str, tuple[str, str]]]) -> None:
        """Let the accepted parent introduce each child, regardless of map order."""
        # A detail shortcut never names other columns. A named standalone
        # navigation entry remains an independent starting point.
        edges = {url: set() for url in links if url not in self.members}
        named = self._singles.keys() - self._map_only
        labels = {}
        for source in edges:
            for target, label in links[source].items():
                if target in edges and target not in named:
                    edges[source].add(target)
                    labels.setdefault(target, label)
        roots = _map_roots(edges)
        for url in roots.intersection(labels, self._map_only):
            # Peer menus can name a map root. It still needs the map to be
            # discoverable on the next run. Each peer declaration is rechecked.
            entries = self._singles if url.endswith(".html") else self._candidates
            entries[url] = labels[url]
        for url in self._map_only - roots:
            self._map_only.remove(url)
            self._candidates.pop(url, None)
            self._singles.pop(url, None)
            self._roots.pop(url, None)

    def unlisted(self, url: str) -> bool:
        return url in self.history or (eligible(url) and url.endswith(".html")
                                       and url.rsplit("/", 1)[0] + "/" in self.routes)

    def admit(self, seen: set[str]) -> list[str]:
        pending = []
        for url, label in self._candidates.items():
            if url in seen:
                continue
            if len(seen) >= 2000:
                raise BudgetExceeded("官网分页或链接数量超出限制")
            seen.add(url)
            pending.append(url)
            self.routes[url] = label
        return pending

    def singles(self, seen: set[str], articles: set[str]) -> list[str]:
        # A named navigation shortcut cannot turn a detached article into a standalone page.
        for url, label in self._pending_singles(seen, articles):
            self._candidates[url] = label
            self._roots[url] = url
            self.standalone.add(url)
        return self.admit(seen)

    def bind(self, url: str, page: Page) -> Page:
        record, = page.records
        root = self._roots[url]
        facts = {**record.facts, "column_url": root, "column_section": self.routes[url][1],
                 "sitemap_only": root in self._map_only}
        return replace(page, records=(replace(record, facts=facts),))

    def accepted(self, url: str, page: Page) -> None:
        if url in self.routes:
            self.records[url] = page.records[0]
        self.observe(url, page)

    def _group(self) -> dict[str, list[str]]:
        groups = defaultdict(list)
        for url in self.routes:
            groups[self._roots[url]].append(url)
        return groups

    def validate(self) -> list[str]:
        errors = []
        for root, urls in self._group().items():
            pages = {url for url in urls if url.endswith("/") or url in self.standalone}
            entries = set()
            for url in urls:
                record = self.records.get(url)
                if not record:
                    self.incomplete.add(root)
                    continue
                if url in self._ambiguous:
                    self.disputes[record.key] = "官网新增栏目的归属不唯一"
                    self.incomplete.add(root)
                if url not in pages:
                    continue
                if set(record.facts.get("pages", ())) != pages:
                    self.disputes[record.key] = "官网新增栏目的分页未互相印证"
                    self.incomplete.add(root)
                for item in record.facts.get("entries", ()):
                    target = item["url"]
                    article = self.records.get(target)
                    if not article:
                        self.incomplete.add(root)
                        self.disputes[record.key] = "官网新增栏目的详情尚未核验"
                    elif (target in entries or (target.endswith(".html") and self._roots[target] != root)
                          or item["title"] != article.title
                          or item.get("published_date") and item["published_date"] != article.facts.get("published_date")):
                        self.incomplete.add(root)
                        self.disputes[record.key] = self.disputes[article.key] = "官网新增栏目与详情的归属、标题或日期不一致"
                    entries.add(target)
            if root in self.incomplete:
                errors.append(f"官网新增栏目未完成核对 {root}")
            else:
                self.verified.add(root)
        return errors

    def detached(self, history) -> set[str]:
        """An intact parent may withdraw a whole branch despite failures on unrelated pages."""
        parents = defaultdict(set)
        children = defaultdict(set)
        for evidence in history:
            for path, doc in evidence.docs.items():
                if doc.metadata.get("page_type") != "site_column":
                    continue
                facts = evidence.sources[path].get("facts", {})
                root = facts.get("column_url")
                if not root:
                    continue
                linked = {row["url"] for row in facts.get("entries", ()) if row["url"].endswith("/")}
                for target in linked.union(facts.get("column_children", ())):
                    if target != root and target not in self.routes and target not in self._singles:
                        parents[target].add(root)
                        children[root].add(target)
        removed = set()
        pending = deque(self.verified)
        while pending:
            parent = pending.popleft()
            for child in children[parent]:
                parents[child].discard(parent)
                if not parents[child] and child not in removed:
                    removed.add(child)
                    pending.append(child)
        return removed

    def report(self) -> list[dict]:
        result = []
        for root, urls in self._group().items():
            title, category = self.routes[root]
            rows = [self.records[url] for url in urls if url in self.records]
            if not title and root in self.records:
                title = self.records[root].facts["column"]
            status = ("unsupported" if root in self.unsupported else
                      "incomplete" if root in self.incomplete or len(rows) != len(urls) else "parsed")
            result.append({"url": root, "title": title or root, "category": category, "status": status,
                           "pages": sum(row.page_type == "site_column" for row in rows),
                           "articles": sum(row.page_type == "site_article" for row in rows)})
        return result
