"""Explicitly discovered Chinese public columns, separate from the specialised catalogues."""

from __future__ import annotations

from copy import deepcopy
from datetime import date
from hashlib import sha256
import re
from urllib.parse import urljoin, urlsplit

from lxml.html import HtmlElement

from .common import assets, check_coverage, lines, link, links, pagination, record, require, text
from .contracts import ORIGIN, SEEDS, SERIES, Page

_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_PRIVATE = set(("admin administrator whir system manager manage login logout signin register private internal "
                "preview user member account password auth api static template upload uploadfiles en english "
                "backend dashboard cache config cms draft").split())
_SERIES = tuple(name.casefold() for name in SERIES)
_DRIVERS = ("list_19", "list_20", "list_21", "list_22", "list_69")
_SPECIAL = {*_SERIES, *_DRIVERS, "vga", "download", "news", "wallpaper"}
_FIXED = {urlsplit(item).path.strip("/").casefold() for item in SEEDS} | _SPECIAL | {"product", "service", "media"}
_LISTS = {"news-list", "column-list", "article-list"}
_REGIONS = _LISTS | {"info-con", "Quality-con", "about-con", "Terms-use", "article-content",
                     "column-content", "page-content"}
_CATEGORIES = {
    "Products": ("product", "vga", *_SERIES, "产品", "产品中心"),
    "ServiceSupport": ("service", "download", "policy", "manual", "wallpaper", *_DRIVERS, "服务支持", "服务与支持"),
    "SocialMedia": ("media", "news", "社群媒体", "产品新闻"),
    "SalesNetwork": ("network", "销售网络"),
    "AboutVASTARMOR": ("about", "brand", "privacyclause", "useclause", "关于瀚铠"),
}
_NAV = {"header", "footer", "nav", "menu", "column-menu", "column-nav", "sub-menu", "sub-nav",
        "subnav", "sidebar-menu", "download-menu", "category-menu", "nav-menu"}
_SOFT_ERROR = re.compile(
    r"(?<!\d)(?:404|403)(?!\d)|not found|access denied|forbidden|captcha|unexpected error|"
    r"系统错误|访问受限|页面不存在|内容不存在|找不到页面|页面未找到|验证码|人机验证|安全验证|"
    r"请完成验证|请先登录|加载中|正在加载|暂无(?:内容|数据|信息)|正在跳转|页面已删除|链接已失效|"
    r"请启用\s*javascript", re.I,
)


def excluded(path: str) -> bool:
    """Private routes and languages outside the public Chinese site are not coverage gaps."""
    return any(name.startswith(("admin", "whir")) or _PRIVATE.intersection(re.split(r"[-_.]", name))
               for name in path.casefold().split("/"))


def _eligible(url: str, *, single: bool) -> bool:
    if not isinstance(url, str) or not url.startswith(ORIGIN + "/") or len(url) > 600:
        return False
    path = url[len(ORIGIN):]
    article = path.endswith(".html")
    if not article and (single or not path.endswith("/")):
        return False
    parts = path[1:].removesuffix(".html" if article else "/").split("/")
    depth = len(parts) - int(article)
    if depth > 8 or (not single and depth == 0):
        return False
    if excluded(path) or not all(_SLUG.fullmatch(slug) for slug in parts):
        return False
    # A specialised list or leaf occupies its exact level only. A new public
    # directory beneath it must still be discoverable, including its own leaves.
    if depth > 1:
        return True
    root = parts[0].casefold()
    reserved = _SPECIAL if single and depth == 1 else _FIXED
    return root not in reserved and re.sub(r"_[0-9]+$", "", root) not in reserved


def eligible(url: str) -> bool:
    """A supported address shape alone does not establish public membership."""
    return _eligible(url, single=False)


def eligible_single(url: str) -> bool:
    return _eligible(url, single=True)


def section_for(url: str) -> str | None:
    """Nested public paths can identify the section even in a flat navigation menu."""
    root = urlsplit(url).path.strip("/").partition("/")[0].casefold()
    return next((name for name, aliases in _CATEGORIES.items() if root in aliases), None)


def _menu(element: HtmlElement) -> bool:
    return element.tag in {"header", "footer", "nav"} or bool(_NAV.intersection(element.classes))


def _page_menu(parents: list[HtmlElement], column: bool) -> bool:
    """Article cross-links cannot make another article a standalone page."""
    return not any(node.tag == "article" or not column and (node.tag == "main" or _REGIONS.intersection(node.classes))
                   for node in parents)


def _menu_label(anchor: HtmlElement) -> str:
    label = text(anchor, optional=True)
    if re.fullmatch(r"[←<《«\s]*(?:返回(?:列表页?|上一页|上级|上一级)?|上[一]?级|[上下]一[页篇])[→>》»\s]*", label):
        return ""
    return label if len(label) <= 160 else ""


def _category(anchor: HtmlElement, url: str, target: str, default: str) -> str | None:
    for parent in anchor.iterancestors():
        if parent.tag in ("li", "dl"):
            headers = parent.xpath("./a | ./dt/a")
            if headers:
                path = urlsplit(urljoin(url, headers[0].get("href", ""))).path.strip("/").casefold()
                label = text(headers[0], optional=True)
                for name, aliases in _CATEGORIES.items():
                    if path in aliases or label in aliases:
                        return name
        if parent.tag in ("header", "footer") or {"header", "footer"}.intersection(parent.classes):
            return section_for(target)
        if parent.tag == "nav" and parent.getparent().tag == "body":
            return section_for(target)
    return section_for(target) or default


type _Menu = tuple[tuple[str, str, str], ...]


def navigation(doc: HtmlElement, url: str, page: Page) -> tuple[_Menu, _Menu]:
    """Take named menu entries only. Arbitrary cross-links and image assets cannot add columns."""
    found = dict.fromkeys((*page.columns, *page.single_pages))
    entries = set(page.columns)
    ungrouped = {}
    source = page.records[0]
    category = source.path.partition("/")[0]
    own_pages = set(source.facts.get("pages", ()))
    if source.page_type == "site_article":
        own_pages.add(url.rsplit("/", 1)[0] + "/")
    for anchor in doc.xpath("//a[@href]"):
        menu = next((parent for parent in anchor.iterancestors() if _menu(parent)), None)
        if menu is None or "Pages" in menu.classes or "pagination" in menu.classes:
            continue
        target = urljoin(url, anchor.get("href").strip())
        if target == url or target in own_pages or target in page.links:
            continue
        if target.endswith(".html"):
            if not eligible_single(target) or not _page_menu(list(anchor.iterancestors()), source.page_type == "site_column"):
                continue
        elif not target.endswith("/") or not eligible(target):
            continue
        if "download-menu" in menu.classes and any(target in r.facts.get("groups", {}) for r in page.records):
            continue
        if label := _menu_label(anchor):
            if group := _category(anchor, url, target, category):
                found[target, label, group] = None
            else:
                ungrouped[target, label] = None
        require(len(found) + len(ungrouped) <= 2000, "单页公开栏目超出发现上限")
    # A footer shortcut is weaker evidence than the same labelled entry under a named section.
    grouped = {(target, label) for target, label, _ in found}
    for target, label in ungrouped:
        if (target, label) not in grouped:
            found[target, label, "AboutVASTARMOR"] = None
    return (tuple(item for item in found if item[0].endswith("/") or item in entries),
            tuple(item for item in found if item[0].endswith(".html") and item not in entries))


def _dates(element: HtmlElement) -> tuple[str, list[HtmlElement]]:
    dates = element.xpath(".//time") + [item for c in ("tiem", "date", "publish-date")
                                          for item in element.find_class(c)]
    values = set()
    for item in dates:
        value = text(item)
        match = re.fullmatch(r"(?:(?:发布时间|发布日期|日期|时间)\s*[:：]?\s*)?"
                             r"(\d{4})[-./年](\d{1,2})[-./月](\d{1,2})日?(?:[ T]\d\d:\d\d(?::\d\d)?)?", value)
        require(match, "栏目日期格式无法核验")
        values.add(date(*map(int, match.groups())).isoformat())
    require(len(values) <= 1, "同一条目存在不同的发布日期")
    return next(iter(values), ""), dates


def _pages(body: HtmlElement, url: str) -> tuple[str, tuple[str, ...]]:
    if not body.find_class("Pages"):
        require(not body.find_class("pagination"), "未识别的栏目分页")
        return url, ()
    current = body.find_class("page-num-current")
    require(len(current) == 1, "栏目分页缺少明确的当前页")
    number = int(text(current[0]))
    directory = urlsplit(url).path.strip("/")
    if number > 1:
        directory = directory.removesuffix(f"_{number}")
    _, more = pagination(body, url, directory)
    body.find_class("Pages")[0].drop_tree()
    return f"{ORIGIN}/{directory}/", more


def _entry(row: HtmlElement, base: str) -> dict:
    anchors = row.xpath(".//a[@href]")
    require(len(anchors) == 1, "栏目条目必须对应唯一入口")
    anchor = anchors[0]
    target = link(anchor, base)
    require(eligible(target) and target != base, "栏目条目链接无效")
    if target.endswith(".html"):
        require(target.rsplit("/", 1)[0] + "/" == base, "栏目详情不属于当前目录")
    date_value, dates = _dates(row)
    titles = anchor.find_class("tit") or anchor.find_class("title")
    require(len(titles) <= 1, "无法确定栏目条目标题")
    heading = titles[0] if titles else anchor
    excerpts = [*row.find_class("introd"), *row.find_class("summary")]
    title_node = deepcopy(heading)
    for node in list(title_node.iterdescendants()):
        if node.tag == "time" or {"tiem", "date", "publish-date", "introd", "summary"}.intersection(node.classes):
            node.drop_tree()
    title = text(title_node)
    require(len(title) <= 300 and not _SOFT_ERROR.search(title), "栏目条目标题异常")
    result = {"title": title, "url": target}
    if date_value:
        result["published_date"] = date_value
    if excerpts:
        result["excerpt"] = [text(item, optional=True) for item in excerpts]
    check_coverage(row, [heading, *dates, *excerpts])
    return result


def _content(body: HtmlElement) -> tuple[HtmlElement, str]:
    regions = [(node, "." + name) for name in sorted(_REGIONS) for node in body.find_class(name)]
    if regions:
        require(len(regions) == 1, "存在多个栏目正文区域")
        return regions[0]
    regions = body.xpath(".//main | .//article[not(ancestor::main)]")
    require(len(regions) == 1, "官网栏目缺少唯一可辨识的正文区域")
    return regions[0], regions[0].tag


def extract(doc: HtmlElement, url: str, title: str, category: str, *, single: bool = False,
            from_map: bool = False) -> Page:
    """Require a recognised, self-contained body. Never index the entire document as prose."""
    allowed = eligible_single(url) if single else eligible(url)
    require(allowed and category in _CATEGORIES, "栏目地址或分类不明确")
    require(doc.body is not None and not doc.xpath("//meta[translate(@http-equiv,'REFSH','refsh')='refresh']"),
            "官网栏目缺少正文或正在跳转")
    body = deepcopy(doc.body)
    for item in list(body.iterdescendants()):
        if _menu(item) and not {"Pages", "pagination"}.intersection(item.classes):
            item.drop_tree()
    require(not body.xpath(".//form | .//iframe | .//object | .//input[@type='password']"), "栏目正文含动态表单或嵌入内容")
    if doc.xpath("//title"):
        require(not _SOFT_ERROR.search(text(doc.xpath("//title")[0], optional=True)), "官网返回错误页面")

    article = url.endswith(".html") and not single
    region, selector = _content(body)
    base, more = _pages(body, url)
    headings = body.xpath(".//h1")
    if not headings:
        headings = body.xpath(".//main/h2 | .//article/h2")
    if not headings:
        headings = [h for cls in ("about-title", "Quality-title", "article-title")
                    for h in body.find_class(cls)]
        for block in body.find_class("info-title"):
            headings.extend(block.find_class("title"))
    if not headings:
        headings = [h for cls in ("Hd-tit", "column-title") for h in body.find_class(cls)]
    require(len(headings) <= 1, "存在多个栏目标题")
    heading = text(headings[0]) if headings else ""
    require(heading or title and not article and selector.strip(".") in _LISTS,
            "官网栏目缺少明确的标题")
    require(not _SOFT_ERROR.search(heading or title), "官网栏目返回访问限制或错误页")
    if headings:
        headings[0].drop_tree()
    column = title.strip() or heading
    if single:
        require(heading and (from_map or heading == title.strip()), "静态单页标题与导航名称不一致")
    if not article and heading:
        require(column in heading or heading in column, "栏目名称与实际标题不一致")
    require(0 < len(column) <= 300 and "\n" not in column and len(heading) <= 300, "栏目名称无效")
    rows = region.xpath(".//li[not(ancestor::li)]")
    listing = not article and (selector.strip(".") in _LISTS
                               or not single and rows and all(r.xpath(".//a[@href]") for r in rows))
    require(not single or not listing, "静态单页不能冒充栏目列表")
    fields = {"column": column, "pages": [] if article else sorted((url, *more))}
    children = [(item, column, category) for item in more]
    paragraphs = [f"栏目：{column}"]
    if listing:
        require(rows, "栏目列表没有可核验的条目")
        check_coverage(region, rows)
        entries = [_entry(row, base) for row in rows]
        require(len({item["url"] for item in entries}) == len(entries), "栏目列表重复引用同一条目")
        for entry in entries:
            target = entry["url"]
            require(target not in fields["pages"], "栏目列表条目与分页重叠")
            child = column if target.endswith(".html") else entry["title"]
            children.append((target, child, category))
            published = " " + entry["published_date"] if "published_date" in entry else ""
            paragraphs.append(f"- [{entry['title']}]({target}){published}")
        fields.update(column_kind="list", entries=entries)
    else:
        require(not more and not body.find_class("Pages"), "栏目正文含未核验的分页")
        published, dates = _dates(body)
        if published:
            fields["published_date"] = published
            fields["published_label"] = text(dates[0])
            paragraphs.append("发布日期：" + published)
            for node in dates:
                if node.getparent() is not None:
                    node.drop_tree()
        prose = "\n\n".join(lines(region))
        require(prose and not _SOFT_ERROR.search(prose[:100]), "官网栏目无可核验正文")
        if single:
            require(region.xpath(".//text()[normalize-space() and not(ancestor::a)]"),
                    "静态单页仅提供链接，缺少独立正文")
        fields.update(column_kind="article" if article else "page", text=prose)
        paragraphs.append(prose)
        if article:
            base = url.rsplit("/", 1)[0] + "/"
        elif not single:
            # A dedicated page can name child entries, but article cross-links never confer membership.
            entries = {}
            for anchor in region.xpath(".//a[@href]"):
                target = urljoin(url, anchor.get("href"))
                if not eligible(target) or target == base or not target.startswith(base):
                    continue
                label = text(anchor, optional=True)
                if not label:
                    continue
                if target.endswith(".html"):
                    if target.rsplit("/", 1)[0] + "/" != base:
                        continue
                    require(entries.setdefault(target, label) == label, "同一详情存在不同的标题")
                    children.append((target, column, category))
                else:
                    children.append((target, label, category))
            if entries:
                fields["entries"] = [{"title": name, "url": target} for target, name in entries.items()]
                paragraphs.extend(f"- [{name}]({target})" for target, name in entries.items())
    check_coverage(body, (region,), labels=(column, column + "<返回上一页", "返回", "<返回上一页"))
    if not article:
        # The local menu, list and page body can each be the sole public parent.
        # Keep global header and footer shortcuts outside that parent relationship.
        children_urls = {target for target, _, _ in children if target.endswith("/") and target not in fields["pages"]}
        for anchor in doc.xpath("//a[@href]"):
            parents = list(anchor.iterancestors())
            if (not any(_menu(node) for node in parents)
                    or any(node.tag in ("header", "footer") or {"header", "footer"}.intersection(node.classes)
                           for node in parents)):
                continue
            target = urljoin(url, anchor.get("href").strip())
            if ((target.endswith("/") and eligible(target) or eligible_single(target) and _page_menu(parents, True))
                    and target not in fields["pages"] and _menu_label(anchor)):
                children_urls.add(target)
        if children_urls:
            fields["column_children"] = sorted(children_urls)
    resources = assets(region, url)
    associated = links(region, url)
    source = urlsplit(url).path
    stem = sha256(source.encode()).hexdigest()[:24]
    item = record(f"{category}/Columns/{stem}.md", url, heading or column,
                  "site_article" if article else "site_column", "\n\n".join(paragraphs),
                  selector, facts=fields, related=(*(u for u in (base,) if u != url), *more, *associated),
                  resources=resources)
    return Page((item,), columns=tuple(dict.fromkeys(children)))
