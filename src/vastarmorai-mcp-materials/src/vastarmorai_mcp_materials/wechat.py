"""Stable official WeChat identities shared by collection and evidence filtering."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
import posixpath
import re
from urllib.parse import parse_qs, urlsplit

from .documents import _dated, _evidence_status, _string_list
from .records import MaterialDocument, SearchHit, _MaterialSnapshot, _Query


_ACCOUNT = re.compile(r"[a-zA-Z0-9+/]{1,80}={0,2}")
_ID = re.compile(r"[1-9][0-9]{0,24}")


def identity(url: str) -> str:
    """Match all identity fields, ignoring link tracking parameters and fragments."""
    parsed = urlsplit(url)
    album = parsed.path == "/mp/appmsgalbum"
    if (parsed.scheme not in {"http", "https"} or parsed.netloc.lower() != "mp.weixin.qq.com"
            or not album and parsed.path != "/s"):
        raise ValueError("微信入口尚未适配")
    args = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=50)
    names = ("__biz", "album_id", "action") if album else ("__biz", "mid", "idx", "sn")
    if any(len(args.get(k, ())) != 1 for k in names):
        raise ValueError("微信入口缺少唯一标识")
    values = [args[k][0] for k in names]
    if (_ACCOUNT.fullmatch(values[0]) and _ID.fullmatch(values[1])
            and (values[2:] == ["getalbum"] or len(values) == 4 and _ID.fullmatch(values[2])
                 and re.fullmatch("[a-fA-F0-9]{32}", values[3]))):
        return "|".join(values[:2] if album else values)
    raise ValueError("微信来源标识无效")


_ALBUM_TYPES = {"产品评测": "product_review_catalog", "产品视频": "product_video_catalog"}
_LATEST = re.compile(r"最新|最近(?:的)?(?:一|1|发布|上传)")
_PUBLICATION = re.compile(r"文章|图文|推文|正文|[一1]\s*[篇条期]")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_DATE_RANGE = re.compile(
    r"去年|今年|前年|明年|上年|本年|本月|上月|本周|上周|今天|昨日|昨天|季度|半年|"
    r"之前|之后|以前|以后|以来|截至|\d+\s*(?:月|日|号|天|周)|\d{4}\s*[-./]\s*\d"
)
_PRODUCT_SCOPE = re.compile(r"系列|egpu|显存\s*(?:为|是)?\s*\d|\d+\s*g(?:b)?|(?<!\d)[5-9]\d{3}(?!\d)|[白黑红蓝绿银金粉紫]版")


def album_request(text: str) -> tuple[str, ...]:
    """A request for the official album itself, not for one of its publications."""
    if latest := _LATEST.search(text):
        # “最新产品视频专辑入口” names the album. “专辑中最新上传的视频链接” names a post.
        tail = text[latest.end():]
        if _PUBLICATION.search(text) or (re.search(r"视频|评测|上传|发布", latest[0] + tail)
                                         and not re.search(r"专辑|合集", tail)):
            return ()
    if not re.search(r"专辑|合集|入口", text) or not (
        re.search(r"入口|链接|网址|地址|在哪|哪里|哪儿|怎么(?:进入|访问|打开)|如何(?:进入|访问|打开)", text)
        or text.endswith(("专辑", "合集"))
    ):
        return ()
    if not re.search(r"微信|公众号|专辑|合集|官方|官网|产品", text):
        return ()
    return tuple(name for name in _ALBUM_TYPES if name[2:] in text)


def _album_key(url: str) -> str:
    try:
        key = identity(url)
    except ValueError:
        return ""
    return key if key.count("|") == 1 else ""


def _album_url(menu: MaterialDocument, documents: list[MaterialDocument], name: str) -> str:
    links = re.findall(r"\[" + name + r"\]\(([^()\s]+)\)", menu.body)
    if len(links) != 1:
        return ""
    link = links[0]
    if not link.startswith(("https://", "http://")):
        # The shipped overview uses relative links, not the order of related_urls.
        path = posixpath.normpath(posixpath.join(posixpath.dirname(menu.relative_path), link))
        child = next((doc for doc in documents if doc.relative_path == path), None)
        if (not child or child.metadata.get("page_type") != _ALBUM_TYPES[name]
                or _evidence_status(child.metadata) != "verified"):
            return ""
        link = child.source_url
    key = _album_key(link)
    if not key:
        return ""
    matches = [url for url in _string_list(menu.metadata.get("related_urls")) if _album_key(url) == key]
    if len(matches) != 1:
        return ""
    return links[0] if links[0].startswith(("https://", "http://")) else matches[0]


def album_navigation(documents: list[MaterialDocument], topics: tuple[str, ...]) -> MaterialDocument | None:
    """Only a verified homepage navigation label can establish an album's purpose."""
    menus = [doc for doc in documents if doc.category == "SocialMedia" and doc.metadata.get("page_type") == "catalog"
             and doc.source_url.rstrip("/") in {"https://www.vastarmor.com.cn", "https://www.vastarmor.com"}]
    if not menus:
        return None
    menu = menus[0]
    urls = [_album_url(menu, documents, name) for name in topics]
    if (len(menus) != 1 or _evidence_status(menu.metadata) != "verified" or not all(urls)
            or len(set(urls)) != len(urls)):
        return replace(menu, body="", content_body="", title="待核验资料", metadata={
            **menu.metadata, "source_status": "changed_unverified", "transcription_status": "unverified",
            "verified_at": "unknown", "related_urls": [],
        })
    body = "\n".join(f"- [{name}]({url})" for name, url in zip(topics, urls, strict=True))
    return replace(menu, body=body, content_body="", metadata={**menu.metadata, "related_urls": urls})


def latest_request(text: str) -> tuple[str, ...]:
    if not _LATEST.search(text) or album_request(text) or "新闻" in text:
        return ()
    topics = tuple(name for name in _ALBUM_TYPES if name[2:] in text)
    if re.search(r"微信|公众号|专辑|合集", text):
        # A stateless follow-up cannot pick one of two feeds without its topic.
        return topics or (tuple(_ALBUM_TYPES) if _PUBLICATION.search(text) else ())
    return topics if _PUBLICATION.search(text) or any(name in text for name in topics) else ()


def _latest_rows(catalog: MaterialDocument, year: str) -> list[tuple[str, str, str]]:
    """Validate the entire dated roster before selecting the last publication day."""
    account = _album_key(catalog.source_url).partition("|")[0]
    rows = {}
    try:
        for line in catalog.body.splitlines():
            if not line or line in {f"# {catalog.title}", "专辑目录仅证明标题、发布日期和入口。"}:
                continue
            match = re.fullmatch(r"- (\d{4}-\d{2}-\d{2}) \[.+\]\(([^()\s]+)\)", line)
            if not match:
                return []
            published = date.fromisoformat(match[1]).isoformat()
            key = identity(match[2])
            if (key.count("|") != 3 or key.partition("|")[0] != account or key in rows
                    or published > str(catalog.metadata["verified_at"])):
                return []
            rows[key] = (published, line, match[2])
        links = _string_list(catalog.metadata.get("related_urls"))
        if not rows or len(rows) != len(links) or rows.keys() != {identity(url) for url in links}:
            return []
    except ValueError:
        return []
    # Filter after validating all memberships, including those outside the requested year.
    latest = max((day for day, _, _ in rows.values() if day.startswith(year)), default="")
    return [row for row in rows.values() if row[0] == latest]


def latest_album(snapshot: _MaterialSnapshot, documents: list[MaterialDocument],
                 topics: tuple[str, ...], query: _Query) -> tuple[list[SearchHit], str]:
    """Resolve album membership by share identity, independently of ranking and top K."""
    if len(topics) != 1:
        return [], "请指定产品评测或产品视频专辑，两个专辑的发布记录需要分别核对。"
    name = topics[0]
    years = _YEAR.findall(query.text)
    if len(years) > 1 or _DATE_RANGE.search(query.text):
        return [], f"无法按所问时间范围核实{name}的最新条目，请指定单个公历年份。"
    year = years[0] if years else ""
    if (query.skus or query.gpus or query.capacities or query.colors or any(t.variants for t in query.targets)
            or _PRODUCT_SCOPE.search(query.text)):
        # A dated list attests to titles, not the full set of products covered by each post.
        return [], f"{name}专辑目录无法证明每条内容的适用产品，无法核实所问限定范围内的最新条目。"
    unavailable = f"未能核实{name}专辑的完整日期目录，无法确认最新一篇及其正文核验日期。"
    menu = album_navigation(documents, topics)
    if not menu or menu.relative_path in snapshot.warnings or _evidence_status(menu.metadata) != "verified":
        return [], unavailable
    key = _album_key(menu.metadata["related_urls"][0])
    catalogs = [doc for doc in documents if doc.metadata.get("page_type") == _ALBUM_TYPES[name]
                and _album_key(doc.source_url) == key]
    if len(catalogs) != 1:
        return [], unavailable
    catalog = catalogs[0]
    if (catalog.relative_path in snapshot.warnings or _evidence_status(catalog.metadata) != "verified"
            or catalog.metadata.get("source_status") != "body_verified" or not _dated(catalog.metadata)
            or not (rows := _latest_rows(catalog, year))):
        if year:
            return [], f"无法从已核验的{name}专辑目录确认 {year} 年的最新条目。"
        return [], unavailable
    day = rows[0][0]
    checked = str(catalog.metadata["verified_at"])
    period = f"{year} 年" if year else ""
    summary = f"[{name}专辑]({catalog.source_url}) 目录核验于 {checked}，{period}已核验条目中最晚的发布日期为 {day}。"
    urls = [url for _, _, url in rows]
    latest = replace(catalog, body="\n".join(line for _, line, _ in rows), content_body="",
                     metadata={**catalog.metadata, "related_urls": urls})
    hits = [SearchHit(latest, 1.0)]
    members = {identity(url): [] for url in urls}
    for doc in documents:
        if doc.metadata.get("page_type") not in {"product_review_entry", "product_video_entry", "technical_support_article"}:
            continue
        try:
            article = identity(doc.metadata.get("source_url") or doc.source_url)
        except ValueError:
            continue
        if article in members:
            members[article].append(doc)
    bodies = [group[0] for group in members.values() if len(group) == 1
              and _evidence_status(group[0].metadata) == "verified" and _dated(group[0].metadata)
              and group[0].published_date == day and day <= str(group[0].metadata["verified_at"]) and group[0].body]
    current = [doc for doc in bodies if doc.relative_path not in snapshot.warnings
               and doc.metadata.get("source_status") == "body_verified" and str(doc.metadata["verified_at"]) >= checked]
    if len(rows) == 1 and current:
        return [SearchHit(current[0], 1.0), *hits], ""
    if len(rows) > 1:
        summary += f"当天有 {len(rows)} 条记录，没有可核实的先后顺序，无法确认唯一最新一篇。"
    else:
        summary += f"可查看[专辑收录的原文入口]({urls[0]})。"
    if len(current) < len(rows):
        summary += "目录核验日期不能作为正文核验日期。"
        if len(bodies) == len(rows) and not current and len({str(d.metadata["verified_at"]) for d in bodies}) == 1:
            summary += f'正文上次核验于 {bodies[0].metadata["verified_at"]}，本轮未重新核验正文。'
        else:
            summary += "本轮未能确认全部条目的正文及核验日期。"
    return hits, summary
