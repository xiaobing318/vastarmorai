"""Anonymous, bounded collection of official WeChat albums, articles and pictures."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import re
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import httpcore
from lxml import etree, html

from vastarmorai_mcp_materials.wechat import identity as _identity
from vastarmorai_mcp_websearch.network import BODY_LIMIT, Response, WebError, checked_public_url

from .fetcher import Fetcher, WechatStopped


_HOST = "mp.weixin.qq.com"
_ALBUM = "/mp/appmsgalbum"
_IMAGES = {"mmbiz.qpic.cn", "mmbiz.qlogo.cn", "mmecoa.qpic.cn", "mmbiz.qpic.com"}


class Blocked(ValueError):
    """Only a real access challenge stops further WeChat requests in this round."""


class Withdrawn(ValueError):
    """A previously linked article is no longer available at its verified address."""


class Disputed(ValueError):
    """The public article disagrees with its entry in the official album."""


class Shared(ValueError):
    """The card links to a publisher. It is not the publisher's verified body."""

    def __init__(self, original: str):
        super().__init__("微信分享页仅确认原刊入口，未访问第三方正文")
        self.original = original


def _link(url: str, *, image: bool = False) -> str:
    try:
        parsed = checked_public_url(url)
    except WebError as exc:
        raise ValueError("微信来源地址无效") from exc
    if parsed.port is not None or ".." in parsed.path or "//" in parsed.path:
        raise ValueError("微信来源路径无效")
    if image:
        if parsed.host not in _IMAGES or not re.fullmatch(r"/[a-zA-Z0-9_/-]+", parsed.path):
            raise ValueError("微信图片来源尚未适配")
    elif parsed.host != _HOST or parsed.path not in {"/s", _ALBUM}:
        raise ValueError("微信入口尚未适配")
    # Public album links sometimes still use HTTP. Only ever send HTTPS requests.
    return str(parsed.copy_with(scheme="https"))


def identity(url: str) -> str:
    """Never match an article on its title or a volatile referral URL."""
    return _identity(_link(url))


def endpoint(key: str) -> str:
    parts = key.split("|")
    if len(parts) == 2:
        return f"https://{_HOST}{_ALBUM}?" + urlencode(dict(__biz=parts[0], action="getalbum", album_id=parts[1]))
    return f"https://{_HOST}/s?" + urlencode(dict(zip(("__biz", "mid", "idx", "sn"), parts, strict=True)))


async def request(fetcher: Fetcher, url: str, *, image: bool = False) -> Response:
    """Share the first-party round's request gate, byte accounting and cancellation."""
    url = _link(url, image=image)
    if fetcher.wechat_stopped:
        raise WechatStopped("微信访问受限，本轮未发起请求")
    headers = {"user-agent": "VastarmorAI-Materials", "accept-encoding": "identity"}
    try:
        result = await fetcher.wechat_request(url, headers, 32 * 1024**2 if image else BODY_LIMIT)
    except (httpcore.NetworkError, httpcore.TimeoutException, httpcore.ProtocolError, WebError, OSError) as exc:
        raise ValueError(f"微信来源访问失败 ({type(exc).__name__})") from exc
    if result.status in (404, 410):
        raise Withdrawn(f"微信资源返回 HTTP {result.status}")
    if result.status in (401, 403, 429, 503) or 300 <= result.status < 400:
        fetcher.wechat_stopped = True
        raise Blocked(f"微信要求验证、跳转或限流 (HTTP {result.status})，未继续请求")
    if result.status != 200:
        raise ValueError(f"微信资源返回 HTTP {result.status}")
    return result


class Images:
    """Allow the existing raster verification and storage path to use the same limited transport."""

    def __init__(self, fetcher: Fetcher):
        self.fetcher = fetcher

    async def get(self, url: str, **_) -> Response:
        result = await request(self.fetcher, url, image=True)
        # An interstitial is not evidence of the removal of an archived picture.
        head = result.body[:BODY_LIMIT]
        if head.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"<"):
            try:
                _html(head)
            except Blocked:
                self.fetcher.wechat_stopped = True
                raise
            except ValueError:
                pass  # Let the normal image signature check handle a changed format.
        return result


def _html(raw: bytes):
    try:
        text = raw.decode("utf-8-sig")
        doc = html.fromstring(text, parser=html.HTMLParser(no_network=True))
    except (etree.Error, UnicodeError) as exc:
        raise ValueError("微信页面结构无效") from exc
    if doc.xpath('//*[@id="js_verify" or @id="js_wx_verify"]') or any(
        msg in text for msg in ("环境异常，完成验证后即可继续访问", "当前环境异常", "请完成下方验证后继续访问")
    ):
        raise Blocked("微信要求人工验证")
    if not text.rstrip().lower().endswith("</html>"):
        raise ValueError("微信页面不完整")
    return doc, text


@dataclass(frozen=True)
class Entry:
    key: str
    title: str = ""
    published: str = ""


def _date(value: str) -> str:
    if not re.fullmatch("[0-9]{9,10}", value):
        raise ValueError("微信文章日期无效")
    return datetime.fromtimestamp(int(value), ZoneInfo("Asia/Shanghai")).date().isoformat()


def _first_page(key: str, raw: bytes) -> tuple[int, list[dict]]:
    doc, text = _html(raw)
    album = re.search(r"\balbumId:\s*'(\d+)'", text)
    count = re.search(r"\barticle_count:\s*'(\d{1,5})'", text)
    if not album or album[1] != key.split("|")[1] or not count or not 0 < int(count[1]) <= 5000:
        raise ValueError("微信专辑身份或条目数无法核对")
    rows = []
    for li in doc.find_class("js_album_item"):
        dates = li.find_class("js_article_create_time")
        rows.append(dict(url=li.get("data-link"), title=li.get("data-title"), pos_num=li.get("data-pos_num"),
                         create_time=dates[0].text_content().strip() if len(dates) == 1 else "",
                         msgid=li.get("data-msgid"), itemidx=li.get("data-itemidx")))
    return int(count[1]), rows


def _next_page(raw: bytes) -> list[dict]:
    if raw.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"<"):
        _html(raw)  # A continuation may be a challenge page instead of JSON.
    try:
        info = json.loads(raw)
        if info["base_resp"]["ret"] != 0:
            raise ValueError("微信专辑续页暂不可访问")
        items = info["getalbum_resp"]["article_list"]
        if isinstance(items, dict):
            # The last page of the technical album currently contains a single object.
            items = [items]
        if isinstance(items, list) and all(isinstance(item, dict) for item in items):
            return items
    except (KeyError, TypeError, json.JSONDecodeError, RecursionError, UnicodeError):
        pass
    raise ValueError("微信专辑续页不完整")


async def album(fetcher: Fetcher, key: str) -> list[Entry]:
    """Only a complete, duplicate-free sequence can establish membership changes."""
    url = endpoint(key)
    count, rows = _first_page(key, (await request(fetcher, url)).body)
    entries = {}
    direction = -1 if rows and rows[0].get("pos_num") == str(count) else 1
    while rows:
        for item in rows:
            name, link = item.get("title"), item.get("url")
            position = count - len(entries) if direction == -1 else len(entries) + 1
            if not (isinstance(link, str) and isinstance(name, str) and 0 < len(name.strip()) <= 512
                    and str(item.get("pos_num")) == str(position) and len(entries) < count):
                raise ValueError("微信专辑条目缺失、重复或分页不连续")
            article = identity(link)
            parts = article.split("|")
            if (len(parts) != 4 or parts[0] != key.split("|")[0] or article in entries
                    or parts[1:3] != [str(item.get("msgid")), str(item.get("itemidx"))]):
                raise ValueError("微信专辑条目归属或身份重复")
            entries[article] = Entry(article, " ".join(name.split()), _date(str(item.get("create_time"))))
        if len(entries) == count:
            return list(entries.values())
        last = rows[-1]
        query = urlencode(dict(begin_msgid=last["msgid"], begin_itemidx=last["itemidx"], count=10, f="json"))
        try:
            response = await request(fetcher, url + "&" + query)
        except Withdrawn as exc:
            # A stale continuation token says nothing about the album's public entry.
            raise ValueError(f"微信专辑续页不可用，{exc}") from exc
        rows = _next_page(response.body)
    raise ValueError("微信专辑分页尚未采集完整")


@dataclass(frozen=True)
class Article:
    title: str
    text: str
    publisher: str
    published: str
    images: tuple[str, ...]
    video: bool
    duration: int | None
    unsupported: int


def article(entry: Entry, raw: bytes) -> Article:
    doc, text = _html(raw)

    def field(identifier):
        nodes = doc.xpath('//*[@id=$id]', id=identifier)
        return " ".join(nodes[0].text_content().split()) if len(nodes) == 1 else ""

    if field("js_msg_title") in {"该内容已被发布者删除", "该内容已被作者删除", "该内容已被发布者移除"}:
        raise Withdrawn("微信页面明确声明内容已被发布者删除")
    title, publisher = field("activity-name"), field("js_name")
    if not title or len(title) > 512 or not publisher or len(publisher) > 128:
        raise ValueError("未取得微信文章的标题和发布者")
    if entry.title and title != entry.title:
        raise Disputed("微信专辑标题与文章标题不一致")
    stamp = re.search(r"""\b(?:var\s+ct|var\s+create_time)\s*=\s*['"](\d{9,10})['"]""", text)
    published = _date(stamp[1]) if stamp else entry.published
    if published and entry.published and entry.published != published:
        raise Disputed("微信文章与专辑发布日期不一致")
    cards = doc.xpath('//*[@id="js_share_content" or @id="js_share_card"]')
    if cards:
        shares = cards[0].xpath('.//a[@href]/@href')
        if len(cards) != 1 or len(shares) != 1:
            raise Disputed("微信分享页无法唯一确认原刊入口")
        try:
            original = checked_public_url(shares[0])
        except WebError as exc:
            raise Disputed("原刊入口暂时无法核实") from exc
        if original.scheme == "https" and original.host != _HOST:
            raise Shared(str(original))
        raise Disputed("微信分享页的原刊入口不明确")
    content = doc.xpath('//*[@id="js_content"]')
    players = doc.xpath('//*[@id="js_video" or @id="js_video_page"]')
    if not content and players:
        content = [html.Element("div")]
    if len(content) != 1:
        raise ValueError("未取得微信文章完整正文")
    content = content[0]
    for el in content.xpath(".//script|.//style|.//template|.//noscript|.//*[@hidden]"):
        el.drop_tree()
    videos = content.xpath('.//video|.//iframe[@data-vid]|.//mpvideo|.//mp-common-videosnap')
    videos.extend(players)
    durations = {int(n) for el in videos if (n := el.get("data-duration", "")) and re.fullmatch("[1-9][0-9]{0,5}", n)}
    images = {}
    unsupported = 0
    for picture in content.xpath(".//img"):
        address = picture.get("data-src") or picture.get("src")
        if not address:
            unsupported += 1
            continue
        try:
            images[_link(address, image=True)] = None
        except ValueError:
            unsupported += 1
    for el in content.xpath(".//br|.//p|.//section|.//div|.//tr"):
        el.tail = "\n" + (el.tail or "")
    body = "\n".join(" ".join(line.split()) for line in content.text_content().splitlines() if line.strip())
    if not (body or videos or images) or len(body) > 250000 or len(images) > 500:
        raise ValueError("微信正文为空或超出核验范围")
    return Article(title, body, publisher, published, tuple(images), bool(videos),
                   next(iter(durations)) if len(durations) == 1 else None, unsupported)
