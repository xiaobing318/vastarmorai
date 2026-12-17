"""Extract a bounded, line-addressable snapshot of a public HTML or text resource."""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import Message
from unicodedata import normalize
from urllib.parse import urljoin

import anyio
from lxml import etree, html

from .network import Response, WebError, checked_public_url, checked_url, fetch
from .payload import fit_payload


_INPUT_LIMIT = 1024 * 1024
_TEXT_LIMIT = 200_000
_LINE_LIMIT = 10_000
_LINE_WIDTH = 1000
_LINK_LIMIT = 200
_NODE_LIMIT = 100_000
_DROP = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u00ad\u200b\u2060\u202a-\u202e\u2066-\u2069\U000e0000-\U000e007f]")
_HTML_START = re.compile(br"<(?:!doctype html|html|head|script|iframe|h[1-6]|main|article|div|font|form|table|a|style|title|b|body|br|p)[\t\n\r\f >]", re.I)
_BINARY_BYTE = re.compile(br"[\x00-\x08\x0b\x0e-\x1a\x1c-\x1f]")
_DECODE_ERROR = "vastarmorai_websearch_decode_replacement"
# A strict text decoder cannot emit a lone surrogate for valid input, even if
# the document contains legitimate U+FFFD characters.
codecs.register_error(_DECODE_ERROR, lambda error: ("\udcff", error.end))
_HIDDEN_STYLE = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse))"
                           r"\s*(?:!\s*important\s*)?(?:;|$)", re.I)
_SKIP = frozenset("title meta base link script style noscript template svg iframe object embed canvas video audio nav".split())
_BLOCK = frozenset(("address article aside blockquote br dd details dialog div dl dt fieldset figcaption "
                    "figure footer form h1 h2 h3 h4 h5 h6 header hr li main ol p pre section table tr ul "
                    "textarea listing xmp").split())
_PREFORMATTED = {"pre", "textarea", "listing", "xmp"}
_SECTIONS = {"article", "section", "main", "aside"}
_CHARSETS = {
    "ascii", "utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be",
    "gb2312", "gbk", "gb18030", "big5", "big5hkscs", "shift_jis", "euc_jp", "euc_kr",
    "iso2022_jp", "koi8-r", "koi8-u", "cp874", "mac-roman",
}
_VERIFICATION_PROMPTS = {
    "captcha", "unusual traffic", "unusual traffic from your computer network",
    "our systems have detected unusual traffic from your computer network",
    "verify you are human", "verify you are a human", "verify that you are human",
    "please verify you are human", "please verify that you are human", "are you a robot",
    "请验证您是真人", "请验证你是真人", "请完成安全验证",
    "請驗證您是真人", "請驗證你是真人", "請完成安全驗證",
}
_LOADING_PROMPTS = {"loading", "加载中"}
_PROMPTS = _LOADING_PROMPTS | _VERIFICATION_PROMPTS
_PROMPT_PREFIXES = {value[:i] for value in _PROMPTS for i in range(1, len(value))}


def is_verification_prompt(value: str) -> bool:
    return " ".join(value.split()).lower().rstrip(" .!?。！？") in _VERIFICATION_PROMPTS


def _loading(value: str) -> bool:
    return "".join(value.split()).lower().rstrip(".…。") in _LOADING_PROMPTS


def _extend_prompt(previous: str, line: str) -> str | None:
    """Keep only known prompts and their prefixes, even across a hard line break."""
    part = " ".join(line.split()).lower()
    # A break can split a word or separate words. A complete short prompt
    # may still continue with punctuation or the rest of a longer prompt.
    candidates = [previous + part, previous + " " + part] if previous else [part]
    if previous in _PROMPTS:
        candidates.append(part)
    for phrase in candidates:
        compact = "".join(phrase.split())
        if compact.rstrip(".…。") in _LOADING_PROMPTS:
            return compact.rstrip(".…。")
        if compact and any(word.startswith(compact) for word in _LOADING_PROMPTS):
            return compact
        if is_verification_prompt(phrase):
            return phrase.rstrip(" .!?。！？")
        if phrase in _PROMPT_PREFIXES:
            return phrase
    return None


def _is_html(data: bytes, mime: str) -> bool:
    if mime in {"text/html", "application/xhtml+xml"}:
        return True
    if mime:
        if mime.startswith("text/") or (mime.startswith("application/") and (
            mime in {"application/xml", "application/json"} or mime.endswith(("+json", "+xml"))
        )):
            return False
        raise WebError("unsupported_content", "Only HTML and text resources can be read.")
    if data.startswith((codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE)):
        start = data[:4096].decode("utf-16", errors="ignore").lstrip().encode("utf-8")
        return bool(start.startswith(b"<!--") or _HTML_START.match(start))
    start = data.removeprefix(codecs.BOM_UTF8).lstrip(b" \t\n\r\f")
    if start.startswith(b"<!--") or _HTML_START.match(start):
        return True
    if _BINARY_BYTE.search(data[:1024]):
        raise WebError("unsupported_content", "Response content is not text.")
    return False


def _meta_charset(data: bytes) -> str | None:
    # Only tag and attribute bytes matter in this bounded HTML prescan.
    parser = html.HTMLParser(encoding="iso-8859-1", no_network=True)
    try:
        document = html.document_fromstring(data[:4096], parser=parser)
    except (ValueError, etree.ParserError):
        return None
    for meta in document.iter("meta"):
        if any(node.tag in {"script", "style", "noscript", "template", "textarea", "title", "xmp"}
               for node in meta.iterancestors()):
            continue
        if label := meta.get("charset", "").strip():
            return label
        if meta.get("http-equiv", "").strip().lower() == "content-type":
            content = Message()
            content["Content-Type"] = meta.get("content", "")
            if label := content.get_content_charset():
                return label
    return None


def decode_text(data: bytes, declared: str | None, is_html: bool, truncated: bool = False) -> str:
    if data.startswith((codecs.BOM_UTF32_BE, codecs.BOM_UTF32_LE)):
        raise WebError("unsupported_content", "UTF-32 resources are not supported.")
    has_bom = True
    hints = ()
    if data.startswith(codecs.BOM_UTF8):
        choices = ["utf-8-sig"]
    elif data.startswith((codecs.BOM_UTF16_BE, codecs.BOM_UTF16_LE)):
        choices = ["utf-16"]
    else:
        has_bom = False
        hints = (declared, _meta_charset(data) if is_html else None)
        choices = [*hints, "utf-8"]
    best = None
    for charset in dict.fromkeys(choices):
        if not charset:
            continue
        try:
            canonical = codecs.lookup(charset).name
        except (LookupError, ValueError):
            continue
        if canonical not in _CHARSETS and not re.fullmatch(r"(?:iso8859-\d+|cp125[0-8])", canonical):
            continue
        # HTML treats the common ISO-8859-1 label as Windows-1252.
        encoding = "cp1252" if canonical == "iso8859-1" else canonical
        try:
            decoder = codecs.getincrementaldecoder(encoding)(errors=_DECODE_ERROR)
            value = decoder.decode(data, final=not truncated)
        except UnicodeError:
            continue
        errors = value.count("\udcff")
        if "\x00" in value or errors * 100 > len(value):
            continue
        if not errors:
            return value
        if best is None or errors < best[0]:
            best = (errors, value, has_bom or charset in hints)
    if best is not None:
        errors, value, explicit = best
        # ASCII markup is identical in both encodings. Only the non-ASCII
        # text helps distinguish damaged UTF-8 from a wholly misread heading.
        if explicit or errors == 1 or errors * 2 <= sum(not ch.isascii() for ch in value):
            return value.replace("\udcff", "\ufffd")
    if not has_bom:
        # Unlabelled Chinese pages are common. An implicit legacy codec must not
        # scramble readable UTF-8 merely because one byte needs replacement.
        try:
            value = codecs.getincrementaldecoder("gb18030")().decode(data, final=not truncated)
        except UnicodeError:
            pass
        else:
            if "\x00" not in value:
                return value
    if best is not None:
        return best[1].replace("\udcff", "\ufffd")
    raise WebError("unsupported_content", "The resource cannot be decoded as readable text.")


@dataclass(frozen=True, slots=True)
class Snapshot:
    url: str
    title: str
    fetched_at: str
    lines: tuple[str, ...]
    links: tuple[dict, ...]
    truncated: bool
    links_truncated: bool
    size_bytes: int

    def read(self, page_id: str, start_line: int = 1, max_lines: int = 200, *, cache: dict | None = None) -> dict:
        first = start_line - 1
        lines = [{"line": i + 1, "text": self.lines[i]} for i in range(first, min(len(self.lines), first + max_lines))]
        next_line = start_line + len(lines)
        result = {
            "contract_version": 1, "page_id": page_id, "url": self.url, "title": self.title,
            "fetched_at": self.fetched_at, "truncated": self.truncated, "total_lines": len(self.lines),
            "lines": lines, "next_start_line": next_line if next_line <= len(self.lines) else None,
            "links": [link for link in self.links if start_line <= link["line"] < next_line],
            "links_truncated": self.links_truncated,
        }
        if cache is not None:
            result["cache"] = cache
        return fit_payload(result)

    def find(self, page_id: str, pattern: str, case_sensitive: bool = False,
             start_line: int = 1, max_matches: int = 20) -> dict:
        def comparable(text: str) -> str:
            if case_sensitive:
                return text
            # Compose after folding so a plain e does not match an accented é.
            return normalize("NFC", normalize("NFD", text).casefold())

        needle = comparable(pattern)
        matches = []
        next_line = None
        for i in range(start_line - 1, len(self.lines)):
            line = self.lines[i]
            if needle not in comparable(line):
                continue
            if len(matches) == max_matches:
                next_line = i + 1
                break
            matches.append({"line": i + 1, "text": line})
        return fit_payload({"contract_version": 1, "page_id": page_id, "matches": matches,
                            "snapshot_truncated": self.truncated,
                            "truncated": next_line is not None, "next_start_line": next_line})


class _Full(Exception):
    """Stop walking once the snapshot reaches its character, line or node budget."""


class _Text:
    def __init__(self):
        self.lines: list[str] = []
        self.current = ""
        self.prefix = ""
        self.pending_space = False
        self.pre_whitespace = ""
        self.length = 0
        self.line_count = 0
        self.marker_width = 0
        self._prompt_fragment: str | None = ""
        self._has_verification = False
        self.truncated = False
        self.capture: list | None = None

    @property
    def only_loading(self) -> bool:
        return not self.lines or (not self._has_verification and self._prompt_fragment in _LOADING_PROMPTS)

    @property
    def only_verification(self) -> bool:
        return self._has_verification and self._prompt_fragment in _PROMPTS

    def discard_output(self) -> None:
        # The previous block has ended. Keep its character and line charges.
        self.lines.clear()
        self._prompt_fragment = ""
        self._has_verification = False

    def boundary(self) -> None:
        if self.current:
            # Recognize complete prompts across line breaks, excluding only
            # markers added by the renderer. Never match a truncated prefix.
            if self._prompt_fragment is not None:
                self._prompt_fragment = _extend_prompt(self._prompt_fragment, self.current[self.marker_width:])
                self._has_verification |= self._prompt_fragment in _VERIFICATION_PROMPTS
            self.lines.append(self.current)
            self.line_count += 1
            self.marker_width = 0
            self.current = ""
        self.prefix = ""
        self.pending_space = False
        self.pre_whitespace = ""

    def emit(self, value: str, preserve: bool) -> None:
        value = _DROP.sub("", value)
        pieces = re.split(r"(\r\n?|\n|[^\S\r\n]+)", value) if preserve else re.split(r"(\s+)", value)
        for piece in pieces:
            if not piece:
                continue
            if preserve and piece in {"\n", "\r", "\r\n"}:
                self.boundary()
                continue
            if piece.isspace():
                if preserve:
                    self.pre_whitespace += re.sub(r"[^\t]", " ", piece[:_LINE_WIDTH - len(self.pre_whitespace)])
                else:
                    self.pending_space = bool(self.current)
                continue
            indent = self.pre_whitespace
            self.pre_whitespace = ""
            if len(self.current) + int(self.pending_space) >= _LINE_WIDTH:
                self.boundary()
            if not self.current:
                self.marker_width = len(self.prefix)
            prefix = (self.prefix or (" " if self.current and self.pending_space else "")) + indent
            if self.capture is not None and len(self.capture[1]) < 200 and piece.strip():
                if self.capture[0] is None:
                    wrapped = (len(self.current) + len(prefix)) // _LINE_WIDTH
                    self.capture[0] = len(self.lines) + 1 + wrapped
                separator = " " if self.capture[1] and (indent or self.pending_space or not self.current) else ""
                self.capture[1] = (self.capture[1] + separator + piece[:200])[:200]
            self.prefix = ""
            self.pending_space = False
            segment = prefix + piece
            offset = 0
            while offset < len(segment):
                if self.line_count >= _LINE_LIMIT:
                    raise _Full
                total_room = _TEXT_LIMIT - self.length - self.line_count
                if total_room <= 0:
                    raise _Full
                used = min(_LINE_WIDTH - len(self.current), len(segment) - offset, total_room)
                self.current += segment[offset:offset + used]
                offset += used
                self.length += used
                if offset < len(segment) and len(self.current) == _LINE_WIDTH:
                    self.boundary()


def _hidden(node) -> bool:
    return (node.tag in _SKIP or (node.get("hidden", "").lower() != "until-found" and "hidden" in node.attrib)
            or (node.tag == "dialog" and "open" not in node.attrib)
            or node.get("aria-hidden", "").strip().lower() == "true" or node.get("role", "").lower() == "navigation"
            or bool(_HIDDEN_STYLE.search(node.get("style", ""))))


def _visible(node) -> bool:
    return not _hidden(node) and not any(_hidden(parent) for parent in node.iterancestors())


def _verification_form(form) -> bool:
    return form.get("id") in {"challenge-form", "captcha", "captcha-form", "b_captcha"} or (
        "/anomaly.js" in form.get("action", "")
    )


def _visible_verification_form(form) -> bool:
    if not _verification_form(form) or not _visible(form) or "hidden" in form.attrib:
        return False
    # Folded text can be useful in a snapshot, but a hidden form cannot
    # establish a challenge. Only the first summary of closed details is shown.
    child = form
    for parent in form.iterancestors():
        if "hidden" in parent.attrib:
            return False
        if parent.tag == "details" and "open" not in parent.attrib:
            if child.tag != "summary" or parent.find("summary") is not child:
                return False
        child = parent
    return True


def _short(text: str, limit: int) -> str:
    return " ".join(_DROP.sub("", text).split())[:limit]


def _title(text: str) -> str:
    value = _short(text, 512)
    return "" if _loading(value) else value


def _html_url(base: str, href: str) -> str:
    # Link attributes may contain embedded spaces, unlike tool input URLs.
    href = href.strip().translate({9: None, 10: None, 13: None}).replace(" ", "%20")
    return str(checked_url(urljoin(base, href)))


class _Article:
    def __init__(self, url: str, text: _Text):
        self.url = self.base = url
        self.text = text
        self.links: dict[str, dict] = {}
        self.links_truncated = False
        self.nodes = 0
        self.first_heading = ""
        self.placeholder = None

    def render(self, node, *, preserve: bool = False, in_section: bool = False, lists: tuple = ()) -> None:
        self.nodes += 1
        if self.nodes > _NODE_LIMIT:
            raise _Full
        tag = node.tag
        if node is self.placeholder:
            self.text.boundary()
            return
        if not isinstance(tag, str) or _hidden(node):
            return
        if tag == "button" and any(_verification_form(form) for form in node.iterancestors("form")):
            return
        in_section = in_section or tag in _SECTIONS
        if not in_section and (tag in {"header", "footer"} or node.get("role") in {"banner", "contentinfo"}):
            return
        if tag in _BLOCK:
            self.text.boundary()
        heading_start = len(self.text.lines) if tag == "h1" and not self.first_heading else None
        if tag in {"ol", "ul"}:
            try:
                number = min(max(int(node.get("start", "1")), 0), 1_000_000_000)
            except ValueError:
                number = 1
            lists = (*lists, [tag, number])
        if tag == "li" and lists:
            current_list = lists[-1]
            marker = "- " if current_list[0] == "ul" else f"{current_list[1]}. "
            current_list[1] += 1
            self.text.prefix = "  " * min(len(lists) - 1, 8) + marker
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.text.prefix = "#" * int(tag[1]) + " "
        elif tag in {"td", "th"} and self.text.current:
            self.text.prefix = " | "
        capture = self.text.capture
        is_link = tag == "a" and bool(node.get("href"))
        if is_link:
            self.text.capture = [None, ""]
        preserve = preserve or tag in _PREFORMATTED
        if tag == "img" and node.get("alt") and node.get("role", "").lower() not in {"none", "presentation"}:
            self.text.emit(node.get("alt"), preserve)
        if node.text:
            self.text.emit(node.text, preserve)
        for child in node:
            self.render(child, preserve=preserve, in_section=in_section, lists=lists)
            if child.tail:
                self.text.emit(child.tail, preserve)
        if is_link:
            if not self.text.capture[1] and node.get("aria-label"):
                self.text.emit(node.get("aria-label"), preserve)
            line, label = self.text.capture
            self.text.capture = capture
            self.add_link(node.get("href"), line or len(self.text.lines) + 1, label)
        if tag in _BLOCK:
            self.text.boundary()
        if heading_start is not None:
            self.first_heading = _title(" ".join(self.text.lines[heading_start:]).removeprefix("# "))

    def add_link(self, href: str, line: int, label: str):
        try:
            url = _html_url(self.base, href)
            checked_public_url(url)
        except (ValueError, WebError):
            return
        if url == self.url:
            return
        existing = self.links.get(url)
        if existing and (existing["text"] or not label):
            return
        if not existing and len(self.links) >= _LINK_LIMIT:
            self.links_truncated = True
            return
        self.links[url] = {"url": url, "line": line, "text": _short(label, 200)}

    def parse(self, decoded: str) -> str:
        if not decoded.strip():
            return self.url
        parser = html.HTMLParser(encoding="utf-8", no_network=True, remove_comments=True, remove_pis=True)
        try:
            document = html.document_fromstring(decoded.encode("utf-8"), parser=parser)
        except (ValueError, etree.ParserError) as exc:
            raise WebError("unsupported_content", "Cannot parse HTML resource.") from exc
        self.text.truncated |= any("depth" in error.message.lower() for error in parser.error_log)
        if _hidden(document):
            return self.url
        base = next((node for node in document.iter("base") if "href" in node.attrib
                     and not any(parent.tag in {"template", "noscript", "svg", "math"}
                                 for parent in node.iterancestors())), None)
        if base is not None and base.get("href"):
            try:
                self.base = _html_url(self.url, base.get("href"))
            except (ValueError, WebError):
                pass
        title_node = document.find("./head/title")
        title = _title("".join(title_node.itertext())) if title_node is not None else ""
        if not title:
            for node in document.findall("./head/meta"):
                if node.get("property", "").lower() == "og:title" and (title := _title(node.get("content", ""))):
                    break
        root = None
        first_article = None
        for node in document.iter("main", "article"):
            if not _visible(node):
                continue
            if node.tag == "main":
                root = node
                break
            first_article = node if first_article is None else False
        if root is None and first_article is not None and first_article is not False:
            root = first_article
        challenge = any(_visible_verification_form(form) for form in document.iter("form"))
        try:
            if root is not None:
                self.render(root)
            prompt = self.text.only_loading or (challenge and self.text.only_verification)
            if root is None or (prompt and not self.links):
                # Skip only loading placeholders. Keep their tail and check
                # the rest of the page before rejecting a short prompt.
                if self.text.only_loading:
                    self.placeholder = root
                self.text.discard_output()
                self.first_heading = ""
                # libxml may place visible HTML5 containers in an implicit
                # head. Walk it and the body in order, skipping metadata.
                for child in document:
                    self.render(child)
        except _Full:
            self.text.truncated = True
        self.text.boundary()
        if self.text.lines and not self.links:
            if self.text.only_loading:
                raise WebError("unsupported_content", "Only a loading prompt was found. The page may require JavaScript.")
            if challenge and self.text.only_verification:
                raise WebError("unsupported_content", "The page requires verification.")
        return title or self.first_heading or self.url


def parse_page(response: Response) -> Snapshot:
    if not 200 <= response.status < 300:
        raise WebError("upstream_http_error", f"Remote resource returned HTTP {response.status}.",
                       response.status == 429 or response.status >= 500)
    media = Message()
    content_type = response.headers.get("content-type", "")
    media["Content-Type"] = content_type
    mime = content_type.partition(";")[0].strip().lower()
    data = response.body[:_INPUT_LIMIT]
    is_html = _is_html(data, mime)
    text = _Text()
    text.truncated = len(response.body) > _INPUT_LIMIT
    decoded = decode_text(data, media.get_content_charset(), is_html, text.truncated)
    url = str(checked_url(response.url))
    article = _Article(url, text)
    if is_html:
        title = article.parse(decoded)
    else:
        title = url
        try:
            text.emit(decoded, preserve=True)
        except _Full:
            text.truncated = True
    text.boundary()
    if is_html and not text.lines and not article.links:
        detail = ("No readable HTML text or links were found within the extraction limits."
                  if text.truncated else "The page has no readable HTML text or links. It may require JavaScript.")
        raise WebError("unsupported_content", detail)
    lines = tuple(text.lines or [""])
    links = tuple(article.links.values())
    for link in links:
        link["line"] = min(link["line"], len(lines))
    # Charge Unicode storage and per-item overhead as well as links against the shared cache.
    size = sum(64 + len(line) * 4 for line in lines) + sum(256 + 4 * (len(v["text"]) + len(v["url"])) for v in links)
    return Snapshot(url, title, datetime.now(timezone.utc).isoformat(), lines, links, text.truncated,
                    article.links_truncated, size + 512 + 4 * (len(url) + len(title)))


async def open_page(url: str) -> Snapshot:
    response = await fetch(url)
    return await anyio.to_thread.run_sync(parse_page, response)
