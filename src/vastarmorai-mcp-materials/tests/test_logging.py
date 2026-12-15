from __future__ import annotations

import json
import logging
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

import pytest

from vastarmorai_mcp_materials.materials import MaterialIndex, _material_diagnostic
from vastarmorai_mcp_materials.server import _IndexLogObserver, _McpPropagationError, _log_exception, _register_tool

from .helpers import make_config, write_material


class _ToolRegistry:
    search: Callable[..., Any]

    def tool(self, **_: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def register(function: Callable[..., Any]) -> Callable[..., Any]:
            self.search = function
            return function
        return register


def _events(caplog: pytest.LogCaptureFixture) -> list[dict[str, Any]]:
    return [json.loads(record.message) for record in caplog.records if record.name == "vastarmorai.mcp"]


@pytest.mark.asyncio
async def test_mcp_tool_logs_name_duration_count_without_query_or_result(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.mcp")
    with TemporaryDirectory(prefix="vastarmor-log-test-") as temporary:
        root = Path(temporary)
        write_material(
            root, "Products/example.md", title="private-product-secret",
            source_url="https://private-source.example/secret", body="private-body-secret",
        )
        index = MaterialIndex(make_config(root).materials)
        observer = _IndexLogObserver(index)
        registry = _ToolRegistry()
        _register_tool(registry, "get_products_info", "Products", index, "Products", observer)  # type: ignore[arg-type]
        result = await registry.search(query="private-product-secret")
        assert len(result.structuredContent["results"]) == 1
        with pytest.raises(ValueError):
            await registry.search(query="private-query-secret", limit=0)
    events = _events(caplog)
    successful = next(event for event in events if event["event"] == "mcp_tool" and event["status"] == "ok")
    assert successful["tool"] == "get_products_info"
    assert successful["category"] == "Products"
    assert successful["resultCount"] == 1
    assert successful["durationMs"] >= 0
    failed = next(event for event in events if event["event"] == "mcp_tool" and event["status"] == "error")
    assert failed["errorType"] == "ValueError"
    assert failed["errorMessage"] == "limit must be between 1 and 10"
    assert failed["resultCount"] == 0
    assert "secret" not in json.dumps(events)
    assert "private-query-secret" not in caplog.text
    failed_record = next(record for record in caplog.records if record.exc_info)
    assert failed_record.exc_info[0] is ValueError
    assert "Traceback (most recent call last)" in caplog.text


def test_index_logs_changed_diagnostics_even_when_counts_are_unchanged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.mcp")
    with TemporaryDirectory(prefix="vastarmor-index-log-") as temporary:
        root = Path(temporary)
        write_material(root, "Products/good.md", title="Good", source_url="https://example.com", body="Good")
        broken = root / "Products/first-broken.md"
        broken.write_text('+++\nprivate-body-secret = "unterminated\n+++\n', encoding="utf-8")
        observer = _IndexLogObserver(MaterialIndex(make_config(root).materials))
        assert observer.report() == (1, 1)
        assert observer.report() == (1, 1)
        renamed = root / "Products/second-broken.md"
        broken.rename(renamed)
        assert observer.report() == (1, 1)
        assert observer.report() == (1, 1)
        broken = renamed
        broken.write_text("# Repaired\n\nPublic content\n", encoding="utf-8")
        assert observer.report() == (2, 0)
    events = _events(caplog)
    assert len(events) == 3
    for event, name in zip(events[:2], ("first-broken.md", "second-broken.md")):
        assert event["documentCount"] == 1
        assert event["errorCount"] == 1
        assert len(event["diagnostics"]) == 1
        diagnostic = event["diagnostics"][0]
        assert diagnostic["relativePath"] == f"Products/{name}"
        assert diagnostic["errorType"] == "TOMLDecodeError"
        assert diagnostic["stage"] == "parse_front_matter"
        assert diagnostic["errorCode"] == "invalid_front_matter"
        assert diagnostic["line"] == 2
        assert diagnostic["column"] > 0
        assert set(diagnostic) == {
            "relativePath", "errorType", "stage", "errorCode", "line", "column",
            "errorMessage", "traceback",
        }
        assert "Illegal character" in diagnostic["errorMessage"]
        assert "Traceback (most recent call last)" in diagnostic["traceback"]
        assert "TOMLDecodeError" in diagnostic["traceback"]
        assert diagnostic["errorMessage"] in diagnostic["traceback"]
    assert events[2] == {"event": "material_index", "documentCount": 2, "errorCount": 0, "diagnostics": []}
    assert "private-body-secret" not in json.dumps(events)


def test_material_diagnostics_preserve_raw_exception_messages_and_locate_invalid_utf8() -> None:
    diagnostic = _material_diagnostic("Products/broken.md", ValueError("private-exception-secret"))
    assert diagnostic.as_log_record() == {
        "relativePath": "Products/broken.md", "errorType": "ValueError",
        "stage": "parse_document", "errorCode": "invalid_material",
        "errorMessage": "private-exception-secret",
        "traceback": "ValueError: private-exception-secret\n",
    }
    assert "private-exception-secret" not in diagnostic.summary()
    with TemporaryDirectory(prefix="vastarmor-encoding-log-") as temporary:
        root = Path(temporary)
        target = root / "Products/encoding.md"
        target.parent.mkdir()
        target.write_bytes(b"# Safe title\nprivate-body-secret \xff\n")
        index = MaterialIndex(make_config(root).materials)
        count, diagnostics = index.diagnostic_snapshot()
        assert count == 0
        record = diagnostics[0].as_log_record()
        assert {key: value for key, value in record.items() if key not in {"errorMessage", "traceback"}} == {
            "relativePath": "Products/encoding.md", "errorType": "UnicodeDecodeError",
            "stage": "read_document", "errorCode": "invalid_encoding",
            "line": 2, "column": 21,
        }
        assert "can't decode byte 0xff" in record["errorMessage"]
        assert record["errorMessage"] in record["traceback"]
        assert "UnicodeDecodeError" in record["traceback"]
        assert "private-body-secret" not in json.dumps(diagnostics[0].as_log_record())
        assert "private-body-secret" not in index.errors[0]


def test_unterminated_front_matter_has_safe_actionable_diagnostic(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.mcp")
    with TemporaryDirectory(prefix="vastarmor-front-matter-log-") as temporary:
        root = Path(temporary)
        target = root / "Products/broken.md"
        target.parent.mkdir()
        target.write_text('+++\ntitle = "private-body-secret"\n', encoding="utf-8")
        index = MaterialIndex(make_config(root).materials)
        observer = _IndexLogObserver(index)

        assert observer.report() == (0, 1)
        assert observer.report() == (0, 1)
        event = _events(caplog)[0]
        diagnostic = event["diagnostics"][0]
        assert {key: value for key, value in diagnostic.items() if key not in {"errorMessage", "traceback"}} == {
            "relativePath": "Products/broken.md",
            "errorType": "ValueError",
            "stage": "parse_front_matter",
            "errorCode": "unterminated_front_matter",
            "line": 1,
        }
        assert diagnostic["errorMessage"] == "unterminated TOML front matter"
        assert "_UnterminatedFrontMatterError: unterminated TOML front matter" in diagnostic["traceback"]
        assert len(_events(caplog)) == 1
        assert "unterminated_front_matter" in index.errors[0]
        assert "private-body-secret" not in json.dumps(event)
        assert "private-body-secret" not in index.errors[0]
        assert temporary not in index.errors[0]


def test_exception_chain_is_logged_once_with_original_messages_and_without_locals(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.mcp")
    original_message = "api_key=unchanged-original-error"
    unused_local = "do-not-collect-local-variables"
    try:
        try:
            raise ValueError(original_message)
        except ValueError as cause:
            raise RuntimeError("outer token=unchanged") from cause
    except RuntimeError as error:
        _log_exception("inner_stage", error, stage="inner", errorCode="inner_failed")
        try:
            raise _McpPropagationError("service failed") from error
        except RuntimeError as wrapper:
            _log_exception("outer_stage", wrapper, stage="outer", errorCode="outer_failed")
    records = [record for record in caplog.records if record.name == "vastarmorai.mcp"]
    assert len(records) == 2
    assert sum(record.exc_info is not None for record in records) == 1
    assert _events(caplog)[0]["errorMessage"] == "outer token=unchanged"
    assert original_message in caplog.text
    assert "The above exception was the direct cause" in caplog.text
    assert unused_local not in caplog.text


def test_new_cleanup_error_logs_its_frames_without_repeating_logged_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.mcp")
    try:
        raise ValueError("first-original-failure")
    except ValueError as original:
        _log_exception("original", original)
        try:
            raise OSError("second-cleanup-failure")
        except OSError as cleanup:
            _log_exception("cleanup", cleanup)
            try:
                raise _McpPropagationError("outer cleanup wrapper") from cleanup
            except _McpPropagationError as wrapper:
                _log_exception("outer", wrapper)
    records = [record for record in caplog.records if record.name == "vastarmorai.mcp"]
    events = _events(caplog)
    assert len(records) == 3
    assert sum(record.exc_info is not None for record in records) == 1
    assert events[1]["errorMessage"] == "second-cleanup-failure"
    assert "test_new_cleanup_error_logs_its_frames" in events[1]["traceback"]
    assert "OSError: second-cleanup-failure" in events[1]["traceback"]
    assert "first-original-failure" not in events[1]["traceback"]
    assert "traceback" not in events[2]


def test_material_snapshot_stores_only_exception_text_and_keeps_public_summary_stable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="vastarmorai.mcp")
    with TemporaryDirectory(prefix="vastarmor-raw-diagnostic-") as temporary:
        root = Path(temporary)
        write_material(root, "Products/broken.md", title="Sample", source_url="https://example.com", body="Sample")
        message = "token=first-original-io-error"

        def broken_read(self: MaterialIndex, path: Path) -> Any:
            try:
                raise ValueError("original-parser-cause")
            except ValueError as cause:
                raise PermissionError(message) from cause

        monkeypatch.setattr(MaterialIndex, "_parse_document", broken_read)
        index = MaterialIndex(make_config(root).materials)
        observer = _IndexLogObserver(index)
        assert observer.report() == (0, 1)
        assert observer.report() == (0, 1)
        first = _events(caplog)[0]["diagnostics"][0]
        assert first["errorMessage"] == message
        assert message in first["traceback"]
        assert "original-parser-cause" in first["traceback"]
        assert "The above exception was the direct cause" in first["traceback"]
        assert len(_events(caplog)) == 1
        message = "token=changed-original-io-error"
        assert observer.report() == (0, 1)
        assert observer.report() == (0, 1)
        assert len(_events(caplog)) == 2
        assert _events(caplog)[1]["diagnostics"][0]["errorMessage"] == message
        diagnostic = index.diagnostic_snapshot()[1][0]
        assert all(
            getattr(diagnostic, field.name) is None
            or isinstance(getattr(diagnostic, field.name), (str, int))
            for field in fields(diagnostic)
        )
        assert index.errors == ("Products/broken.md: PermissionError [material_io_error]",)
