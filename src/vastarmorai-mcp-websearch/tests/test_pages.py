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


def test_no_visible_content_in_bounded_html_prefix_is_reported(monkeypatch):
    monkeypatch.setattr(pages, "_INPUT_LIMIT", 64)
    with pytest.raises(WebError, match="within the extraction limits") as error:
        page("<script>" + "x" * 80 + "</script><p>Beyond the byte limit</p>")
    assert error.value.code == "unsupported_content"
    partial = page("<p>Visible</p><script>" + "x" * 80 + "</script>")
    assert partial.truncated and partial.lines == ("Visible",)
