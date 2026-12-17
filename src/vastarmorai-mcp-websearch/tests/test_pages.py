import codecs

import pytest

from vastarmorai_mcp_websearch import pages, payload
from vastarmorai_mcp_websearch.network import Response, WebError


def page(data, mime="text/html; charset=utf-8"):
    body = data.encode() if isinstance(data, str) else data
    return pages.parse_page(Response("https://example.org/page", 200, {"content-type": mime}, body))


def test_numbered_window_links_and_literal_unicode_find():
    snap = page("""<head><title>  Example  article </title><base href="/docs/"></head>
      <body><nav>Skip</nav><main><h1>Résumé</h1>
      <p>Read <a href="rules#one">the <b>rules</b></a> carefully.</p>
      <p style="display: none">Hidden</p>
      <p>Straße. [literal]</p><p><a href="rules#two">same target</a></p>
      </main><footer>Footer</footer></body>""")
    first = snap.read("page1", 1, 2)
    assert first["title"] == "Example article"
    assert first["lines"] == [{"line": 1, "text": "# Résumé"}, {"line": 2, "text": "Read the rules carefully."}]
    assert first["links"] == [{"url": "https://example.org/docs/rules", "text": "the rules", "line": 2}]
    assert first["next_start_line"] == 3 and first["total_lines"] == 4
    assert snap.read("page1", 3)["links"] == []
    assert snap.read("page1", 3)["next_start_line"] is None
    assert snap.find("page1", "STRASSE")["matches"][0]["line"] == 3
    assert snap.find("page1", "[literal]")["matches"][0]["line"] == 3
    assert snap.find("page1", "[.*]")["matches"] == []
    assert snap.find("page1", "STRASSE", case_sensitive=True)["matches"] == []


def test_text_encoding_and_find_resume():
    snap = page(codecs.BOM_UTF16_LE + "    alpha\n中\n\talpha\nALPHA".encode("utf-16le"), "text/plain")
    assert snap.read("id")["lines"][0]["text"] == "    alpha"
    hits = snap.find("id", "alpha", max_matches=2)
    assert [match["line"] for match in hits["matches"]] == [1, 3]
    assert hits["truncated"] is True and hits["next_start_line"] == 4
    assert snap.find("id", "alpha", start_line=4)["next_start_line"] is None
    chinese = '<meta charset="gbk"><p>示例</p>'.encode("gbk")
    assert page(chinese, "text/html").lines == ("示例",)


def test_type_sniffing_only_at_document_start():
    assert page("Use <p> for a paragraph", "").lines == ("Use <p> for a paragraph",)
    anchor = page(codecs.BOM_UTF8 + b'  <A href="/target">link</A>', "")
    assert anchor.lines == ("link",)
    assert anchor.links[0]["url"] == "https://example.org/target"
    for data, mime in [(b"file\x02body", ""), (b"<svg/>", "image/svg+xml")]:
        with pytest.raises(WebError) as error:
            page(data, mime)
        assert error.value.code == "unsupported_content"
    assert page(b'{"message":"<p>"}', "application/example+json").lines == ('{"message":"<p>"}',)


def test_meta_prescan_only_honors_html_tags_and_preserves_valid_replacement_character():
    assert page('<meta charset="windows-1252">中文', "text/plain").lines == ('<meta charset="windows-1252">中文',)
    for misleading in [
        '<!-- <meta charset="windows-1252"> -->',
        '<script>const label = \'<meta charset="windows-1252">\';</script>',
        '<code>&lt;meta charset="windows-1252"&gt;</code>',
        '<template><meta charset="windows-1252"></template>',
    ]:
        snap = page(f'{misleading}<main><p>中文\ufffd</p></main>', "text/html")
        assert snap.lines == ("中文\ufffd",)
    gbk = '<meta http-equiv="content-type" content="text/html; charset=gbk"><p>中文</p>'.encode("gbk")
    assert page(gbk, "text/html").lines == ("中文",)


def test_link_lines_on_wrap_and_after_final_block(monkeypatch):
    monkeypatch.setattr(pages, "_LINE_WIDTH", 8)
    snap = page('<main>1234567 <a href="/label">x</a><p>end</p><a href="/empty"></a></main>')
    assert snap.lines == ("1234567", "x", "end")
    assert snap.read("id", 1, 1)["links"] == []
    assert snap.read("id", 2, 1)["links"] == [{"line": 2, "url": "https://example.org/label", "text": "x"}]
    assert snap.read("id", 3, 1)["links"] == [{"line": 3, "url": "https://example.org/empty", "text": ""}]


def test_html_links_accept_spaces_in_path_and_base():
    snap = page('<head><base href="/my docs/"></head><p><a href="file with spaces.pdf">manual</a></p>')
    assert snap.links[0]["url"] == "https://example.org/my%20docs/file%20with%20spaces.pdf"


def test_preformatted_ignores_trailing_whitespace_and_blank_lines():
    snap = page("<pre> \t \n  first  \n \t \n\tsecond   \n</pre>")
    assert snap.lines == ("  first", "\tsecond")


def test_result_and_snapshot_limits(monkeypatch):
    monkeypatch.setattr(pages, "_TEXT_LIMIT", 24)
    monkeypatch.setattr(pages, "_LINE_WIDTH", 8)
    snap = page("123456789012345678901234567890", "text/plain")
    assert snap.truncated and len("\n".join(snap.lines)) == 24
    assert all(len(line) <= 8 for line in snap.lines)
    monkeypatch.setattr(pages, "_TEXT_LIMIT", 200_000)
    monkeypatch.setattr(pages, "_LINE_WIDTH", 1000)
    monkeypatch.setattr(payload, "PAYLOAD_LIMIT", 2048)
    large = page("\n".join(["a" * 500] * 20), "text/plain")
    response = large.read("id")
    assert payload.payload_size(response) <= 2048 and response["next_start_line"] == len(response["lines"]) + 1
    found = large.find("id", "a")
    assert payload.payload_size(found) <= 2048 and found["next_start_line"] == len(found["matches"]) + 1


@pytest.mark.parametrize(("data", "content_type"), [(b"%PDF", "application/pdf"), (b"\x00\x01", ""),
                                                      (b"\xff" * 20, "text/plain")])
def test_unsupported_resource(data, content_type):
    with pytest.raises(WebError) as error:
        page(data, content_type)
    assert error.value.code == "unsupported_content"


@pytest.mark.asyncio
async def test_upstream_error_and_fetches_once(monkeypatch):
    async def unavailable(url):
        return Response(url, 503, {}, b"")

    monkeypatch.setattr(pages, "fetch", unavailable)
    with pytest.raises(WebError) as error:
        await pages.open_page("https://example.org/")
    assert error.value.code == "upstream_http_error" and error.value.retryable


@pytest.mark.parametrize("tag", ["main", "article", "h2", "h6"])
def test_html_fragment_with_no_content_type(tag):
    snapshot = page(f'<{tag}>Guide <a href="/reference">reference</a></{tag}>', "")
    assert snapshot.links[0]["url"] == "https://example.org/reference"
    assert snapshot.find("id", "Guide reference")["matches"]


def test_table_separator_waits_for_visible_cell_text():
    snapshot = page("<table><tr><td>One</td><td> </td><td>\n Two</td><td></td></tr></table>")
    assert snapshot.lines == ("One | Two",)
    assert snapshot.find("id", "One | Two")["matches"][0]["line"] == 1


def test_image_links_and_accessible_names_keep_the_correct_line_and_base():
    snapshot = page('''<head><base target="_blank"><base href="/docs/"></head>
        <main><p>Choose <a href="policy"><img alt="Warranty terms"></a>.</p>
        <p><a href="support" aria-label="Contact support"><svg></svg></a></p>
        <p><img role="presentation" alt="decorative">End</p></main>''')
    assert snapshot.lines == ("Choose Warranty terms.", "Contact support", "End")
    assert snapshot.read("id", 1, 1)["links"] == [
        {"line": 1, "url": "https://example.org/docs/policy", "text": "Warranty terms"},
    ]
    assert snapshot.read("id", 2, 1)["links"] == [
        {"line": 2, "url": "https://example.org/docs/support", "text": "Contact support"},
    ]


def test_heading_fallback_uses_visible_selected_article_and_public_links():
    snapshot = page('''<body><svg><title>Logo</title></svg><h1 hidden>Hidden heading</h1>
        <main><h1>Public <span hidden>Draft</span>notice</h1>
        <a href="http://localhost/internal">Local link</a>
        <a href="https://example.net/news">Read the notice</a></main></body>''')
    assert snapshot.title == "Public notice"
    assert "Local link" in snapshot.lines[-1]
    assert [link["url"] for link in snapshot.links] == ["https://example.net/news"]


def test_utf16_bom_without_mime_distinguishes_plain_text_from_html():
    source = '<html><main><h1>说明</h1><p>保修条款</p></main></html>'
    for encoding, bom in (("utf-16-be", codecs.BOM_UTF16_BE), ("utf-16-le", codecs.BOM_UTF16_LE)):
        assert page(bom + source.encode(encoding), "").lines == ("# 说明", "保修条款")
        assert page(bom + 'some <p> notation'.encode(encoding), "").lines == ("some <p> notation",)


def test_script_only_page_reports_why_no_original_body_is_available():
    with pytest.raises(WebError) as error:
        page('<title>Online app</title><main><div id="root"></div><script>load()</script></main>')
    assert error.value.code == "unsupported_content" and not error.value.retryable


@pytest.mark.parametrize("title", ["产品驱动", "保修政策"])
def test_unlabelled_chinese_heading_is_not_diluted_by_ascii_markup(title):
    source = "<script>" + "x" * 1300 + "</script><main><h1>" + title + "</h1></main>"
    snapshot = page(source.encode("gb18030"), "text/html")
    assert snapshot.title == title
    assert snapshot.find("id", title)["matches"] == [{"line": 1, "text": "# " + title}]
    # A single damaged byte in otherwise readable UTF-8 must not switch the whole page to GB18030.
    damaged = source.encode("utf-8").replace(b"</h1>", b"\x81@</h1>")
    assert page(damaged, "text/html").title == title + "\ufffd@"


@pytest.mark.parametrize("tag", ["template", "noscript"])
def test_inert_base_does_not_override_active_document_base(tag):
    source = (f'<head><{tag}><base href="https://old.example/"></{tag}>'
              '<base href="/manual/"></head><body><a href="terms">Terms</a></body>')
    assert page(source).links == ({"line": 1, "text": "Terms", "url": "https://example.org/manual/terms"},)


@pytest.mark.parametrize("article", ['<article><h1>Warranty</h1><p>Two years.</p></article>',
                                      '<p>Two years.</p>'])
def test_empty_main_falls_back_to_the_readable_body(article):
    snapshot = page(f'<body><main><div hidden>Loading...</div></main>{article}</body>')
    assert snapshot.lines[-1] == "Two years."
    assert not snapshot.truncated


@pytest.mark.parametrize("placeholder", [
    "<h1> LoAdInG ... </h1>", "<ol><li>加载中…</li></ol>", "<span>加载</span>中。。。",
])
def test_loading_main_keeps_tail_and_renumbers_article(placeholder):
    snap = page(f'''<title>Loading…</title><body><main>{placeholder}</main>型号
        <article><h1>驱动下载</h1><p><a href="/drivers">RX 9070 XT</a></p></article></body>''')
    assert snap.title == "驱动下载"
    assert snap.lines == ("型号", "# 驱动下载", "RX 9070 XT")
    assert snap.read("id", 1, 2)["next_start_line"] == 3
    assert snap.read("id", 3)["links"] == [{"line": 3, "url": "https://example.org/drivers", "text": "RX 9070 XT"}]
    assert snap.find("id", "9070")["matches"] == [{"line": 3, "text": "RX 9070 XT"}]


@pytest.mark.parametrize("start", ["<title>Loading…</title>", "<script>ignored()</script>"])
@pytest.mark.parametrize("suffix", ["", "<div>附录</div>"])
def test_loading_main_before_article_without_explicit_body(start, suffix):
    snap = page(start + '<main>Loading...</main><article><h1>驱动</h1><a href="/more">详情</a></article>' + suffix)
    assert snap.title == "驱动"
    assert snap.lines == ("# 驱动", "详情") + (("附录",) if suffix else ())
    assert snap.links == ({"line": 2, "url": "https://example.org/more", "text": "详情"},)


@pytest.mark.parametrize("attribute", ['aria-hidden=" TRUE "', 'style="visibility:collapse"'])
def test_hidden_document_does_not_expose_body_or_links(attribute):
    with pytest.raises(WebError) as error:
        page(f'<html {attribute}><body><main>隐藏</main><a href="/hidden">链接</a></body></html>')
    assert error.value.code == "unsupported_content"


@pytest.mark.parametrize("placeholder", ["", "Loading..."])
def test_placeholder_keeps_separate_blocks_and_link_positions(placeholder):
    snap = page(f'<body><a href="/a">RX 90</a><main>{placeholder}</main><a href="/b">70 XT</a></body>')
    assert snap.lines == ("RX 90", "70 XT")
    assert snap.find("id", "RX 9070 XT")["matches"] == []
    assert [link["line"] for link in snap.links] == [1, 2]
    assert snap.read("id", 1, 1)["next_start_line"] == 2


@pytest.mark.parametrize("prompt", ["Loading...", "加载中…", "加载中。。。", "加 载 中…", "Lo ad ing..."])
def test_loading_prompt_can_wrap_before_or_within_punctuation(prompt):
    for index in range(1, len(prompt)):
        main = f"<main>{prompt[:index]}<br>{prompt[index:]}</main>"
        snap = page(main + '<article><a href="/guide">指南</a></article>')
        assert snap.lines == ("指南",) and snap.links[0]["line"] == 1
        with pytest.raises(WebError) as error:
            page(main)
        assert error.value.code == "unsupported_content"
    assert page(f"<main>{prompt}<br>驱动</main>").lines == (prompt, "驱动")


def test_verification_matches_complete_wrapped_prompts_only():
    for prompt in pages._VERIFICATION_PROMPTS:
        for index in range(1, len(prompt)):
            content = f'{prompt[:index]}<br>{prompt[index:]}'
            form = f'<form id="challenge-form">{content}</form>'
            with pytest.raises(WebError) as error:
                page(form)
            assert error.value.code == "unsupported_content"
            assert page(content).lines
            assert page(form + "<p>FAQ</p>").lines[-1] == "FAQ"
            assert page(form + '<a href="/help">Help</a>').links
    hidden = '<main>CAPTCHA</main><form id="challenge-form" style="visibility: collapse ! important"></form>'
    assert page(hidden).lines == ("CAPTCHA",)


@pytest.mark.parametrize("container", ["figure", "details open", "dialog open", "support-card"])
def test_implicit_head_and_body_render_the_same_content(container):
    title = '<title>Loading</title><meta name="description" content="ignored"><script>ignored()</script>'
    body = (f'<main>Loading...</main><{container}><article><h1>正文</h1>'
            f'<a href="/guide">详情</a></article></{container.split()[0]}>')
    explicit = page(title + "<body>" + body + "</body>")
    implicit = page(title + body)
    assert implicit.lines == explicit.lines == ("# 正文", "详情")
    assert implicit.links == explicit.links and implicit.links[0]["line"] == 2


def test_verification_checks_visible_form_and_remaining_document_together():
    prompt = "<main><h1>CAPTCHA</h1></main>"
    form = '<form id="challenge-form"></form>'
    snap = page(prompt + form + '<article><a href="/guide">Guide</a></article>')
    assert snap.lines == ("# CAPTCHA", "Guide") and snap.links[0]["line"] == 2
    assert page(prompt + f"<dialog>{form}</dialog>").lines == ("# CAPTCHA",)
    assert page('<main><form id="challenge-form" hidden></form>Loading</main><p>CAPTCHA</p>').lines == ("CAPTCHA",)
    assert page(f"<details><summary>CAPTCHA</summary>{form}</details>").lines == ("CAPTCHA",)
    assert page(prompt + f'<div hidden="until-found">{form}</div>').lines == ("# CAPTCHA",)
    assert page(prompt + form + "<p>Loading...</p><p>FAQ</p>").lines == ("# CAPTCHA", "Loading...", "FAQ")


@pytest.mark.parametrize("source", [
    "<main>加载中...</main>", "<div>Loading</div>",
    '<h1>Verify you are human!</h1><form id="challenge-form"></form>',
    '<title>Verify you are human</title><form id="challenge-form"><p>请完成安全验证。</p></form>',
    '<h1>Verify you are human</h1><main><form id="challenge-form">Loading...</form></main>',
    '<main>CAPTCHA</main><dialog open><form id="challenge-form"></form></dialog>',
    '<form id="captcha">Verify you are human</form>',
    '<form id="challenge-form"><p>请完成安全验证</p><button>继续</button></form>',
    '<form id="challenge-form"><h1>Verify you are human</h1><p>Loading...</p><button>Continue</button></form>',
    '<main>Verify you are human</main><form id="challenge-form">Loading...</form>',
    '<form id="challenge-form">Verify<br>you are human</form>',
    '<details open><summary>CAPTCHA</summary><form id="challenge-form"></form></details>',
    '<details><summary>CAPTCHA<form id="challenge-form"></form></summary></details>',
])
def test_unreadable_placeholder_or_visible_challenge(source):
    with pytest.raises(WebError) as error:
        page(source)
    assert error.value.code == "unsupported_content" and not error.value.retryable


def test_short_articles_links_and_hidden_challenges_remain_readable():
    assert page("Loading...", "text/plain").lines == ("Loading...",)
    assert page("<pre># Loading</pre>").lines == ("# Loading",)
    assert page("<main>Loading drivers</main>").lines == ("Loading drivers",)
    assert page("<main><h1>Loading...</h1><h1>驱动列表</h1></main>").title == "驱动列表"
    assert page('<main><a href="/next">加载中</a></main>').links[0]["url"] == "https://example.org/next"
    assert page("<h1>CAPTCHA</h1>").lines == ("# CAPTCHA",)
    assert page('<div aria-hidden=" TRUE "><form id="challenge-form"></form></div><p>CAPTCHA</p>').lines == ("CAPTCHA",)
    article = page('<article><h1>CAPTCHA</h1><form id="challenge-form"></form><p>如何验证</p></article>')
    assert article.lines == ("# CAPTCHA", "如何验证")
    snap = page('<div aria-hidden=" true "><main>隐藏</main></div><p style="visibility: collapse !important">旧</p>'
                '<p>新</p>')
    assert snap.lines == ("新",)


def test_challenge_form_without_content_type():
    with pytest.raises(WebError) as error:
        page('<form id="challenge-form">Verify you are human</form>', "")
    assert error.value.code == "unsupported_content"


@pytest.mark.parametrize(("limit", "value"), [("_LINE_LIMIT", 2), ("_TEXT_LIMIT", 5), ("_NODE_LIMIT", 4)])
def test_loading_fallback_does_not_replenish_extraction_budget(monkeypatch, limit, value):
    monkeypatch.setattr(pages, limit, value)
    body = "<p>甲乙</p>" if limit == "_TEXT_LIMIT" else "<p>甲</p><p>乙</p>"
    snap = page(f"<body><main>加载中</main>{body}</body>")
    assert snap.truncated and snap.lines == ("甲",)


def test_no_visible_content_in_bounded_html_prefix_is_reported(monkeypatch):
    monkeypatch.setattr(pages, "_INPUT_LIMIT", 64)
    with pytest.raises(WebError, match="within the extraction limits") as error:
        page("<script>" + "x" * 80 + "</script><p>Beyond the byte limit</p>")
    assert error.value.code == "unsupported_content"
    partial = page("<p>Visible</p><script>" + "x" * 80 + "</script>")
    assert partial.truncated and partial.lines == ("Visible",)
