"""EmbeddingGemma input formatting and deterministic, document-level rank fusion."""
from __future__ import annotations

import hashlib
import math
import re
import struct
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .materials import MaterialDocument, SearchHit, _Query

BINARY_VECTOR = struct.Struct("<768f")
type Vector = tuple[float, ...]
type Vectors = Mapping[str, Sequence[Vector]]
INDEX_VERSION = "embeddinggemma-2/chunk-1/mean/l2/768"
# The held-out comparisons cover this model and threshold together.
MIN_SIMILARITY = 0.70
# Byte fallback tokenization cannot require more tokens than UTF-8 bytes.
# Leave room for special tokens and reject oversized queries without truncating.
INPUT_BYTES = 2000
_URL_OR_DIGEST = re.compile(r"https?://[^\s)\]]+|\b[0-9a-fA-F]{64}\b")


def query_prompt(query: str) -> str:
    prompt = f"task: search result | query: {query}"
    if len(prompt.encode()) > INPUT_BYTES:
        raise ValueError("Embedding query exceeds the input budget")
    return prompt


def document_prompts(title: str, body: str) -> Iterator[str]:
    """Keep adjacent paragraphs together. Never split a Unicode character."""
    prefix = f"title: {title} | text: "
    budget = INPUT_BYTES - len(prefix.encode())
    if budget < 4:
        raise ValueError("Embedding title exceeds the input budget")
    body = _URL_OR_DIGEST.sub("", body).strip()
    chunk = ""
    for line in body.splitlines():
        if not line.strip():
            continue
        if chunk and len((chunk + "\n" + line).encode()) > budget:
            yield prefix + chunk
            chunk = ""
        data = line.encode()
        offset = 0
        while len(data) - offset > budget:
            piece = data[offset:offset + budget].decode(errors="ignore")
            yield prefix + piece
            offset += len(piece.encode())
        chunk = (chunk + "\n" + data[offset:].decode()).strip()
    if chunk:
        yield prefix + chunk


def prompt_digest(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def checked_vector(values: Iterable[float]) -> Vector:
    vector = tuple(values)
    if (len(vector) != 768 or any(type(value) not in (int, float) for value in vector)
            or not abs(math.hypot(*vector) - 1) <= 0.001):
        raise ValueError("Expected 768 finite, L2-normalized embedding components")
    return vector


def vector_scores(query: Vector, paths: Iterable[str], vectors: Vectors) -> dict[str, float]:
    """Use the best passage per document. Checked unit vectors make a dot product cosine."""
    return {path: max(math.sumprod(query, chunk) for chunk in vectors[path]) for path in paths if vectors.get(path)}


def fuse(lexical: Iterable[str], semantic: Iterable[str]) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in (lexical, semantic):
        for rank, path in enumerate(dict.fromkeys(ranking), 1):
            scores[path] = scores.get(path, 0.0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)


def model_key(digest: str) -> str:
    return f"{INDEX_VERSION}/{digest}"


def document_keys(document: MaterialDocument) -> Iterator[tuple[str, str]]:
    from .materials import _evidence_status
    if _evidence_status(document.metadata) != "verified":
        return
    for prompt in document_prompts(document.title, document.content_body or document.body):
        yield prompt_digest(prompt), prompt


def can_expand(query: _Query, lexical: Sequence[SearchHit]) -> bool:
    from .materials import DOCK, _evidence_status, _tutorial_scope, driver_systems
    from .terms import _DRIVER_VERSION
    return not (
        query.skus or query.gpus or query.capacities or query.colors or query.catalog_requested
        or query.intents or query.video_requested or len(query.targets) != 1
        or query.targets[0].variants or DOCK.search(query.text)
        or _DRIVER_VERSION.search(query.text) or driver_systems(query.text) or any(_tutorial_scope(query))
        or any(_evidence_status(hit.document.metadata) != "verified" for hit in lexical)
    )


def hybrid_hits(candidates: Sequence[MaterialDocument], query: _Query,
                lexical: list[SearchHit], scores: Mapping[str, float]) -> list[SearchHit]:
    """Never broaden a scoped request or substitute a missing source."""
    from .materials import SearchHit, _evidence_status, _is_catalog
    from .ranking import tie_key
    if not can_expand(query, lexical):
        return lexical
    hits = {hit.document.relative_path: hit for hit in lexical}
    paths = list(hits)
    semantic = []
    for doc in candidates:
        path = doc.relative_path
        if (scores.get(path, 0) < MIN_SIMILARITY or _evidence_status(doc.metadata) != "verified"
                or _is_catalog(doc) or doc.metadata.get("page_type") == "driver_entry"):
            continue
        if not any(len(token) > 1 and token in doc.searchable for token in query.tokens):
            continue
        hits.setdefault(path, SearchHit(doc, scores[path]))
        semantic.append(path)
    if semantic and hits[semantic[0]].document.managed:
        semantic.sort(key=lambda path: (-scores[path], tie_key(hits[path].document)))
    else:
        semantic.sort(key=scores.get, reverse=True)
    return [hits[path] for path in fuse(paths, semantic)]
