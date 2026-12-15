"""Keep a complete web tool payload within its compact UTF-8 JSON budget."""
import json

from .network import WebError

PAYLOAD_LIMIT = 240 * 1024


def payload_size(value) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def fit_payload(result: dict) -> dict:
    if payload_size(result) <= PAYLOAD_LIMIT:
        return result
    result["truncated"] = True
    size = payload_size(result)
    for field in ("links", "lines", "matches", "results"):
        items = result.get(field)
        while items and size > PAYLOAD_LIMIT:
            removed = items.pop()
            # A non-empty remainder loses the comma preceding the removed item.
            size -= payload_size(removed) + bool(items)
            if field == "links" and not result["links_truncated"]:
                result["links_truncated"] = True
                size -= 1  # false -> true
            elif field in {"lines", "matches"}:
                resume = removed["line"]
                size += payload_size(resume) - payload_size(result["next_start_line"])
                result["next_start_line"] = resume
        if size <= PAYLOAD_LIMIT:
            return result
    raise WebError("response_too_large", "Result exceeds the response budget.")
