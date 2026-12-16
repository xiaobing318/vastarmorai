"""Read organic results from the free providers' HTML pages."""
from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass
from email.message import Message
from urllib.parse import parse_qs, urljoin, urlsplit

from lxml import etree, html

from .network import WebError
from .pages import decode_text


_HIDDEN_STYLE = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse))\b", re.I)


@dataclass(slots=True)
class Candidate:
    url: str
    title: str
    snippet: str
    date: str = ""


def _class(name: str) -> str:
    return f"contains(concat(' ', normalize-space(@class), ' '), ' {name} ')"


def _first(node, xpath: str):
    matches = node.xpath(f"({xpath})[1]")
    return matches[0] if matches else None


def _text(node, limit: int) -> str:
    if node is None:
        return ""
    return " ".join(node.text_content().split())[:limit]


def result_link(base: str, href: str, source: str) -> str:
    """Decode the DDG uddg and Bing a1 formats documented by Strata (MIT)."""
    if not href:
        return ""
    try:
        link = urljoin(base, href)
        url = urlsplit(link)
        site = "bing.com" if source == "bing" else "duckduckgo.com"
        host = (url.hostname or "").lower()
        if host != site and not host.endswith("." + site):
            return link
        query = parse_qs(url.query, max_num_fields=64)
        if site == "bing.com" and url.path == "/ck/a":
            values = query.get("u", [])
            if len(values) == 1 and values[0].startswith("a1"):
                token = values[0][2:]
                return base64.b64decode(token + "=" * (-len(token) % 4),
                                        altchars=b"-_", validate=True).decode("utf-8")
        elif site == "duckduckgo.com" and url.path in {"/l", "/l/"}:
            values = query.get("uddg", [])
            if len(values) == 1:
                return values[0]
    except (ValueError, UnicodeError, binascii.Error):
        pass
    return ""


def _candidate(anchor, snippet, date, base: str, mode: str) -> Candidate | None:
    if anchor is None:
        return None
    link = result_link(base, anchor.get("href", ""), mode)
    title = _text(anchor, 512)
    if not title or not link:
        return None
    try:
        url = urlsplit(link)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
            return None
    except ValueError:
        return None
    return Candidate(link, title, _text(snippet, 2048), date.get("datetime", "") if date is not None else "")


def _naver_results(root) -> list[Candidate]:
    # The date, headline and snippet use the same link marker. Read the text
    # spans to exclude the extra screen-reader label on every anchor.
    cards = root.xpath(f"//*[{_class('fds-web-doc-root')} and {_class('fds-web-normal-doc-root')}]")
    links = ".//a[@href and @data-heatmap-target='.link']"
    rows = []
    for card in cards[:100]:
        headline = _first(card, f"{links}/span[{_class('sds-comps-text-type-headline1')}]")
        if headline is None or headline.xpath(
            f"ancestor::*[{_class('ad')} or @data-result='ad' or @data-type='ad']"
        ):
            continue
        link = headline.getparent().get("href")
        try:
            url = urlsplit(link)
            host = (url.hostname or "").rstrip(".")
        except ValueError:
            continue
        # Keep only direct external links from organic web cards.
        if (url.scheme not in {"http", "https"} or url.username is not None or not host
                or host == "naver.com" or host.endswith(".naver.com")):
            continue
        title = _text(headline, 512)
        if title:
            snippets = card.xpath(f"{links}[@href=$url]/span[{_class('sds-comps-text-type-body1')}]", url=link)
            rows.append(Candidate(link, title, _text(snippets[0], 2048) if snippets else ""))
    return rows


def parse_results(mode: str, body: bytes, base: str, content_type: str = "") -> list[Candidate]:
    invalid = "Search source returned an unrecognized results page."
    if not body or len(body) > 1024 * 1024:
        raise WebError("provider_unavailable", invalid, True)
    try:
        media = Message()
        media["Content-Type"] = content_type
        decoded = decode_text(body, media.get_content_charset(), is_html=True)
        parser = html.HTMLParser(encoding="utf-8", no_network=True)
        root = html.document_fromstring(decoded.encode("utf-8"), parser=parser)
    except (etree.ParserError, ValueError, WebError):
        raise WebError("provider_unavailable", invalid, True) from None
    # Apply the same visibility rules to organic rows, their metadata, and refusal markers.
    for node in root.xpath("//script|//style|//noscript|//template|//input"
                           "|//*[@hidden or @inert or @aria-hidden or @style]"):
        if (node.tag in {"script", "style", "noscript", "template"}
                or "hidden" in node.attrib or "inert" in node.attrib
                or node.get("aria-hidden", "").strip().lower() == "true"
                or (node.tag == "input" and node.get("type", "").strip().lower() == "hidden")
                or _HIDDEN_STYLE.search(node.get("style", ""))):
            if node is root:
                raise WebError("provider_unavailable", invalid, True)
            node.drop_tree()
    _check_challenge_markup(root)
    if mode == "naver":
        _check_refusal_heading(root)
        rows = _naver_results(root)
        if rows or root.xpath(f"//*[@id='notfound' and {_class('api_noresult_wrap')}]"):
            return rows
        raise WebError("provider_unavailable", invalid, True)
    rows = []
    mode_confirmed = True
    bing = mode in {"bing", "bing-cn", "bing-intl"}
    if bing:
        if mode != "bing":
            selected = root.xpath(f"//*[@id='est_cn' or @id='est_en'][{_class('est_selected')}]/@id")
            expected = "est_cn" if mode == "bing-cn" else "est_en"
            mode_confirmed = selected == [expected]
        cards = root.xpath(f"//li[{_class('b_algo')}]")[:100]
        for card in cards:
            if card.xpath(f"ancestor-or-self::*[{_class('b_ad')} or @data-result='ad']"):
                continue
            anchor = _first(card, ".//h2//a")
            snippet = _first(card, f".//p[starts-with(@class, 'b_lineclamp')] | .//*[{_class('b_caption')}]//p")
            row = _candidate(anchor, snippet, _first(card, ".//time"), base, "bing")
            if row:
                rows.append(row)
    else:
        lite = mode == "lite"
        link_class = "result-link" if lite else "result__a"
        cards = root.xpath(f"//a[{_class(link_class)}]")[:100]
        for anchor in cards:
            if anchor.xpath(f"ancestor::*[{_class('result--ad')} or {_class('result__ad')} or "
                            f"{_class('result-sponsored')} or @data-result='ad']"):
                continue
            if lite:
                snippet = None
                for row in anchor.xpath("ancestor::tr[1]/following-sibling::tr[position() <= 4]"):
                    if row.xpath(f".//a[{_class(link_class)}]"):
                        break
                    snippet = _first(row, f".//*[{_class('result-snippet')}]")
                    if snippet is not None:
                        break
                date = None
            else:
                wrapper = anchor.xpath(f"ancestor::*[{_class('result')} or {_class('web-result')}][1]")
                card = wrapper[0] if wrapper else anchor.getparent()
                snippet = _first(card, f".//*[{_class('result__snippet')}]")
                date = _first(card, ".//time")
            row = _candidate(anchor, snippet, date, base, mode)
            if row:
                rows.append(row)
    if not rows:
        # A refusal may replace the whole page, including Bing's mode switch.
        _check_refusal_heading(root)
    if not mode_confirmed:
        raise WebError("provider_unavailable", "Bing did not confirm the requested search mode.", True)
    if rows:
        return rows
    empty_classes = ("b_no", "b_noResults") if bing else (
        "no-results", "result--no-result", "result--no-results",
    )
    empty = " or ".join(_class(name) for name in empty_classes)
    if root.xpath(f"//*[@id='b_no' or @id='no-results' or {empty}]"):
        return []
    raise WebError("provider_unavailable", invalid, True)


def _check_challenge_markup(root) -> None:
    blocked = root.xpath(
        f"//*[@id='challenge-form' or @id='b_captcha' or @id='b_captchaContainer' or @id='captcha' "
        f"or @id='cf-challenge-running' or {_class('anomaly-modal')} or {_class('anomaly-modal__modal')} "
        f"or {_class('b_captcha')}] "
        "| //form[contains(@action, '/anomaly.js')]"
    )
    if blocked:
        raise WebError("rate_limited", "Search source refused the request.", True)


def _check_refusal_heading(root) -> None:
    # Exact prompts only. Search result titles and queries often discuss these messages.
    prompts = {
        "captcha", "unusual traffic", "unusual traffic from your computer network",
        "our systems have detected unusual traffic from your computer network",
        "verify you are human", "verify you are a human", "verify that you are human",
        "please verify you are human", "please verify that you are human", "are you a robot",
        "请验证您是真人", "请验证你是真人", "请完成安全验证",
        "請驗證您是真人", "請驗證你是真人", "請完成安全驗證",
    }
    if any(_text(node, 160).lower().rstrip(" .!?。！？") in prompts
           for node in root.xpath("//title|//h1")):
        raise WebError("rate_limited", "Search source refused the request.", True)
