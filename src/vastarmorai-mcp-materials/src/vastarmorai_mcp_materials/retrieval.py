"""Embedding input formatting and deterministic, document-level rank fusion."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

from .config import (
    DOCUMENT_TEMPLATE, INPUT_BYTES, MIN_CONTENT_BYTES, MIN_SIMILARITY, QUERY_TEMPLATE,
    EmbeddingSettings, validate_dimensions,
)
from .records import _SemanticBudget

if TYPE_CHECKING:
    from .materials import MaterialDocument, SearchHit, _Query

type Vector = array[float]
type Vectors = Mapping[str, Sequence[Vector]]
type Scorer = Callable[[Iterable[str]], Mapping[str, float]]
INDEX_VERSION = "chunk-3/l2/f32le"
UNIT_TOLERANCE = 1e-6
_URL_OR_DIGEST = re.compile(r"https?://[^\s)\]]+|\b[0-9a-fA-F]{64}\b")


def query_prompt(query: str, settings: EmbeddingSettings | None = None) -> str:
    template = settings.query_template if settings else QUERY_TEMPLATE
    prompt = template.replace("{query}", query)
    if len(prompt.encode()) > (settings.input_bytes if settings else INPUT_BYTES):
        raise ValueError("嵌入查询超出输入预算")
    return prompt


def document_frame(title: str, settings: EmbeddingSettings | None = None) -> tuple[str, str, int]:
    template = settings.document_template if settings else DOCUMENT_TEMPLATE
    if settings and "{title}" in template:
        # The validated fixed frame always leaves room for one arbitrary code point.
        fixed = template.replace("{title}", "").replace("{text}", "")
        available = settings.input_bytes - len(fixed.encode())
        title_limit = min(available // 2, available - MIN_CONTENT_BYTES)
        title = title.encode()[:title_limit].decode(errors="ignore")
    prefix, _, suffix = template.partition("{text}")
    prefix, suffix = prefix.replace("{title}", title), suffix.replace("{title}", title)
    budget = (settings.input_bytes if settings else INPUT_BYTES) - len(prefix.encode()) - len(suffix.encode())
    if budget < MIN_CONTENT_BYTES:
        raise ValueError("嵌入标题超出输入预算")
    return prefix, suffix, budget


def document_prompts(title: str, body: str, settings: EmbeddingSettings | None = None) -> Iterator[str]:
    """Keep adjacent paragraphs together. Never split a Unicode character."""
    prefix, suffix, budget = document_frame(title, settings)
    body = _URL_OR_DIGEST.sub("", body).strip()
    chunk = ""
    for line in body.splitlines():
        if not line.strip():
            continue
        if chunk:
            combined = chunk + "\n" + line
            if len(combined.encode()) <= budget:
                chunk = combined.rstrip()
                continue
            yield prefix + chunk + suffix
        data = line.encode()
        offset = 0
        while len(data) - offset > budget:
            piece = data[offset:offset + budget].decode(errors="ignore")
            yield prefix + piece + suffix
            offset += len(piece.encode())
        # A space at a split within a line still separates words in the source.
        chunk = data[offset:].decode().rstrip() if offset else line.strip()
    if chunk:
        yield prefix + chunk + suffix


def prompt_digest(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def checked_vector(values: Sequence[float], dimensions: int | None = None) -> Vector:
    """Normalize once before converting to compact float32, including extreme magnitudes."""
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise ValueError("嵌入向量必须为数值序列")
    width = len(values)
    validate_dimensions(width)
    if dimensions is not None and (type(dimensions) is not int or dimensions != width):
        raise ValueError("嵌入向量维度无效")
    # Avoid overflowing float conversion on arbitrarily large JSON integers.
    limit = sys.float_info.max
    if any(type(value) not in (int, float) or not -limit <= value <= limit for value in values):
        raise ValueError("嵌入向量必须为有限数值")
    scale = max(map(abs, values))
    if scale == 0:
        raise ValueError("嵌入向量不能全为零")
    scaled = [value / scale for value in values]
    norm = math.hypot(*scaled)
    return array("f", (value / norm for value in scaled))


def _check_deadline(deadline: float | _SemanticBudget | None) -> None:
    if isinstance(deadline, _SemanticBudget):
        deadline = deadline.deadline
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("向量评分超时")


def vector_scores(query: Vector, paths: Iterable[str], vectors: Vectors, *,
                  deadline: float | None = None) -> dict[str, float]:
    """Use the best passage per document. Checked unit vectors make a dot product cosine."""
    scores = {}
    for path in paths:
        _check_deadline(deadline)
        for chunk in vectors.get(path, ()):
            score = math.sumprod(query, chunk)
            _check_deadline(deadline)
            if not math.isfinite(score):
                raise ValueError("向量评分无效")
            # Rounding a unit vector to float32 can put its self-dot just below 1.
            if score >= 1 - UNIT_TOLERANCE and query == chunk:
                score = 1.0
            scores[path] = max(scores.get(path, -1.0), min(score, 1.0))
    return scores


def qualified_scores(text: Mapping[str, float], images: Mapping[str, float],
                     settings: EmbeddingSettings) -> dict[str, float]:
    """Apply each threshold before fusion, preserving the unfiltered set of eligible website paths."""
    scores = {path: value for path, value in text.items() if settings.min_similarity <= value <= 1}
    for path, value in images.items():
        if path in text and settings.image_threshold <= value <= 1:
            scores[path] = max(scores.get(path, -1.0), value)
    return scores


def fuse(lexical: Iterable[str], semantic: Iterable[str]) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in (lexical, semantic):
        for rank, path in enumerate(dict.fromkeys(ranking), 1):
            scores[path] = scores.get(path, 0.0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)


def model_key(settings: EmbeddingSettings) -> str:
    if settings.dimensions is None:
        raise ValueError("嵌入模型尚未完成维度探测")
    identity = [INDEX_VERSION, settings.text_digest or settings.digest, settings.model, settings.dimensions,
                settings.query_template, settings.document_template, settings.input_bytes]
    return prompt_digest(json.dumps(identity, separators=(",", ":")))


def document_keys(document: MaterialDocument, settings: EmbeddingSettings | None = None) -> Iterator[tuple[str, str]]:
    from .documents import SITE_PAGES, _evidence_status, _is_catalog
    if _evidence_status(document.metadata) != "verified":
        return
    body = document.content_body or document.body
    if document.metadata.get("page_type") in SITE_PAGES:
        if _is_catalog(document):
            return
        if (column := document.metadata.get("column")) and column not in body:
            body = column + "\n" + body
    for prompt in document_prompts(document.title, body, settings):
        yield prompt_digest(prompt), prompt
    if interpretation := getattr(document, "interpretation", ""):
        # Keep the independently verified body prompts stable across re-readings.
        for prompt in document_prompts(document.title, interpretation, settings):
            yield prompt_digest(prompt), prompt


def rank_interpretations(query: _Query, lexical: list[SearchHit]) -> list[SearchHit]:
    """Give already eligible originals a small bonus for matching concepts."""
    from .materials import SearchHit

    if len(lexical) < 2 or not can_expand(query, lexical):
        return lexical
    terms = {term for term in query.tokens if len(term) > 1}
    if not terms:
        return lexical
    ranked = []
    for hit in lexical:
        doc = hit.document
        if (doc.interpretation and any(term in doc.searchable for term in terms)):
            # At most two original body matches. The original score threshold,
            # product identity, topic and evidence filters have already run.
            overlap = sum(term in doc.interpretation for term in terms)
            hit = SearchHit(doc, hit.score + 3 * overlap / len(terms))
        ranked.append(hit)
    return sorted(ranked, key=lambda hit: -hit.score)


def can_expand(query: _Query, lexical: Sequence[SearchHit]) -> bool:
    from .materials import DOCK, _evidence_status, _tutorial_scope, driver_systems
    from .support import official_hotline
    from .terms import _DRIVER_VERSION
    from .wechat import album_request
    return not (
        query.skus or query.gpus or query.capacities or query.colors or query.catalog_requested
        or query.intents or query.video_requested or len(query.targets) != 1 or official_hotline(query.text)
        or album_request(query.text)
        or query.targets[0].variants or DOCK.search(query.text)
        or _DRIVER_VERSION.search(query.text) or driver_systems(query.text) or any(_tutorial_scope(query))
        or any(_evidence_status(hit.document.metadata) != "verified" for hit in lexical)
    )


def hybrid_hits(candidates: Sequence[MaterialDocument], query: _Query,
                lexical: list[SearchHit], scores: Mapping[str, float] | Scorer,
                min_similarity: float = MIN_SIMILARITY, *,
                deadline: float | _SemanticBudget | None = None) -> list[SearchHit]:
    """Never broaden a scoped request or substitute a missing source."""
    from .materials import SearchHit, _evidence_status, _is_catalog
    from .ranking import _topic_candidates, tie_key
    if not can_expand(query, lexical):
        return lexical
    terms = tuple(token for token in query.tokens if len(token) > 1)
    if not terms:
        return lexical
    eligible = []
    for doc in _topic_candidates(candidates, query):
        _check_deadline(deadline)
        if (_evidence_status(doc.metadata) == "verified" and not _is_catalog(doc)
                and doc.metadata.get("page_type") != "driver_entry"
                and any(term in doc.searchable for term in terms)):
            eligible.append(doc)
    if not eligible:
        return lexical
    # The managed index can defer both inference and scoring until after filtering.
    if callable(scores):
        _check_deadline(deadline)
        scores = scores(doc.relative_path for doc in eligible)
    hits = {hit.document.relative_path: hit for hit in lexical}
    paths = list(hits)
    semantic = []
    for doc in eligible:
        _check_deadline(deadline)
        path = doc.relative_path
        if not min_similarity <= scores.get(path, -1) <= 1:
            continue
        hits.setdefault(path, SearchHit(doc, scores[path]))
        semantic.append(path)
    if semantic and hits[semantic[0]].document.managed:
        semantic.sort(key=lambda path: (-scores[path], tie_key(hits[path].document)))
    else:
        semantic.sort(key=scores.get, reverse=True)
    _check_deadline(deadline)
    return [hits[path] for path in fuse(paths, semantic)]
