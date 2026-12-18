"""Use the page's actual title and body. URL slugs are not authoritative topic labels."""

from lxml.html import HtmlElement

from .common import assets, check_body, lines, links, nodes, one, record, require, text
from .contracts import Page


def about(doc: HtmlElement, url: str, slug: str) -> Page:
    records = []
    facts = {}
    if slug in ("about", "brand"):
        section = one(doc, "about-con")
        heading = one(doc, "about-title")
        title = text(heading)
        require(("愿景" in title) == (slug == "brand"), "品牌入口与页面标题不符")
        check_body(doc, heading, section)
        locator = ".about-con"
        if slug == "about":
            kind, path = "about", "About/index"
            records.append(record("AboutVASTARMOR/index.md", url, "关于 VASTARMOR",
                                  "catalog", title, ".about-title", role="company"))
        else:
            kind, path = "brand_vision", "BrandVision/index"
    else:
        section = one(doc, "Terms-use")
        check_body(doc, section)
        title = text(nodes(doc, "//title")[0]).split("-瀚铠")[0].strip()
        locator = ".Terms-use"
        kind = "website_terms"
        path = "Terms/PrivacyClause" if slug == "privacyclause" else "Terms/UseClause"
    paragraphs = lines(section)
    require(paragraphs, f"缺少官网正文 {slug}")
    body = "\n\n".join(paragraphs)
    if kind == "website_terms":
        opening = paragraphs[0]
        if "隐私" in opening and "隐私" not in title:
            topic = "隐私政策"
        elif "使用条款" in opening and "使用条款" not in title:
            topic = "使用条款"
        else:
            topic = ""
        if topic:
            note = f"页面标题为“{title}”，正文开头涉及{topic}。以下按此页面原文记录。"
            facts["conflicts"] = [note]
            body = f"{note}\n\n## 官网正文\n\n{body}"
    records.append(record(
        f"AboutVASTARMOR/{path}.md", url, title, kind, body, locator,
        facts=facts, resources=assets(section, url), related=links(section, url),
    ))
    return Page(tuple(records))
