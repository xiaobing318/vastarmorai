"""Shared identities and read-only retrieval for multimodal knowledge fragments."""
from __future__ import annotations

import http.client
import json
import re
import sqlite3
import time
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from threading import Lock

from vastarmorai_mcp_runtime.paths import ordinary_path

from . import database, embedding_client, knowledge_metrics as metrics, preview_candidates, preview_observations
from . import pixel_access, retrieval, vector_store as store
from .config import EmbeddingSettings, MaterialSettings, current_embedding
from .fragment_scope import frame_key, safety_blocks, searchable, serving_copy, unavailable_frames
from .records import _SemanticBudget
from .semantic_activity import SemanticAttempt

CHANNELS = ("original", "copy", "image")
type Fragment = tuple[str, int]


def cache_path(path: Path) -> Path:
    root = store.cache_path(path)
    return root.parent / "knowledge" / root.name


@dataclass(frozen=True, slots=True)
class Plan:
    target: store.Manifest
    images: dict[str, Fragment]
    owners: dict[str, list[Fragment]]


def _digest(value: object) -> str:
    return retrieval.prompt_digest(json.dumps(value, sort_keys=True, separators=(",", ":")))


def _chart_terms(rows: list[dict]) -> str:
    """Keep the tested lengths together and leave exact measurements to the evidence query."""
    if not rows:
        return ""
    devices, models = set(), set()
    groups = defaultdict(set)
    for row in rows:
        name, unit = metrics.METRICS.get(row["metric"], (row["metric"], ""))
        channel = metrics.CHANNELS.get(row["channel"], row["channel"])
        devices.add(f'{row["gpu"]} {row["cards"]}卡')
        models.add(f'{row["model"]} {row["quantization"]}')
        title = " ".join(filter(None, (name, unit, channel, row["mode"], row["split"], row["category"])))
        lengths = tuple(row[key] for key in ("pp", "tg", "ctx"))
        groups[title, lengths].add(row["concurrency"])
    lines = ["大模型推理性能测试", *sorted(devices), *sorted(models)]
    previous = None
    for (title, lengths), concurrency in sorted(groups.items()):
        if title != previous:
            lines.append(title)
            previous = title
        tokens = [f"{field}{length}" for field, length in zip(("输入", "生成", "上下文"), lengths) if length]
        lines.append(" ".join([*tokens, "并发" + "、".join(map(str, sorted(concurrency)))]))
    # Let the normal document chunker enforce the current model's byte budget.
    return "\n".join(lines)


def _chart_conditions(rows: list[dict]) -> str:
    """Attach only observed combinations of axes to the interpretation, never measured values."""
    groups = defaultdict(set)
    for row in rows:
        key = tuple(row[field] for field in (
            "gpu", "cards", "model", "quantization", "channel", "metric", "mode", "split", "category",
            "pp", "tg", "ctx",
        ))
        groups[key].add(row["concurrency"])
    lines = []
    for key, concurrency in sorted(groups.items()):
        gpu, cards, model, quant, channel, metric, mode, split, category, pp, tg, ctx = key
        name, unit = metrics.METRICS.get(metric, (metric, ""))
        channel = metrics.CHANNELS.get(channel, channel)
        mode = metrics.CHANNELS.get(mode, mode)
        label = " ".join(filter(None, (mode, channel if channel not in name else "", name, unit, split, category)))
        counts = "、".join(map(str, sorted(concurrency)))
        lines.append(f"{gpu} {cards}卡 {model} {quant} {label} 输入{pp} 生成{tg} 上下文{ctx} 并发{counts}")
    return "\n".join(lines)


def _omissions(item: dict) -> tuple[set[tuple], set[tuple]]:
    # Missing views prevent image replays. Safety decisions also cover literal text and chart records.
    return unavailable_frames(item), safety_blocks(item)


def _inputs(item: dict, index: int, settings: EmbeddingSettings,
            channels: Iterable[str], omissions: tuple[set[tuple], set[tuple]], permit: str = ""
            ) -> Iterator[tuple[str, str]]:
    fragment = item["fragments"][index]
    blocked, denied = omissions
    if denied and frame_key(fragment) in denied:
        return
    excluded = bool(blocked) and frame_key(fragment) in blocked
    factual = bool(fragment.get("facts") or fragment.get("records"))
    observations = ([] if factual or excluded or not permit or fragment.get("pending")
                    else preview_observations.observations(fragment))
    if not (factual or observations):
        return
    for channel in channels:
        if channel == "image":
            if permit and fragment.get("visual") and not excluded:
                # Include the view and parser version. A replaced inline illustration
                # must never reuse the embedding of its predecessor.
                key = _digest(["png-2", permit, settings.digest, settings.image_template,
                               embedding_client.IMAGE_EDGE, item["digest"],
                               item.get("relatedDigests", []), item["name"], index, fragment["location"]])
                yield key, ""
            continue
        if channel == "original":
            if not factual:
                continue
            body = "\n".join([*fragment.get("literals", ()), _chart_terms(fragment.get("records", []))])
        elif channel == "copy":
            body = "\n".join(observations or fragment.get("facts", ()))
        else:
            raise ValueError("未知的资料向量通道")
        for prompt in retrieval.document_prompts("", body, settings):
            yield retrieval.prompt_digest(prompt), prompt
        if channel == "copy" and fragment.get("records"):
            for prompt in retrieval.document_prompts("", _chart_conditions(fragment["records"]), settings):
                yield retrieval.prompt_digest(prompt), prompt


def plan(revision: str, entries: dict[str, dict], settings: EmbeddingSettings,
         channels: Iterable[str] = CHANNELS, *, official: dict[str, dict] | None = None,
         deadline: float | None = None, permits: pixel_access.Permits = pixel_access.NONE) -> Plan:
    """Use only the active, eligible pairs, never filenames or other provenance in prompts."""
    prompts, paths, images, owners = {}, {}, {}, {}
    channels = tuple(channels)
    for identity, item in entries.items():
        if not searchable(item):
            continue
        item = serving_copy(item)
        omissions = _omissions(item)
        for index in range(len(item["fragments"])):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError
            keys = {}
            permit = permits.key(revision, identity, item, index) if item["fragments"][index].get("visual") else ""
            for key, text in _inputs(item, index, settings, channels, omissions, permit):
                if key in keys:
                    continue
                keys[key] = None
                prompts[key] = text
                owners.setdefault(key, []).append((identity, index))
                if not text:
                    images[key] = (identity, index)
            if keys:
                paths[f"{identity}/{index}"] = tuple(keys)
    if official and "image" in channels:
        for path, item in official.items():
            if item.get("state") not in ("ready", "partial"):
                continue
            item = serving_copy(item, official=True)
            approved = {frame_key(p) for p in item["fragments"]
                        if p.get("facts") or p.get("records") or p.get("observations")}
            approved.difference_update(unavailable_frames(item))
            for index, fragment in enumerate(item["fragments"]):
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError
                if (fragment.get("visual") is not True or frame_key(fragment) not in approved
                        or not fragment.get("url", "").startswith(("https://", "http://"))):
                    continue
                permit = permits.key(revision, path, item, index)
                if not permit:
                    continue
                key = _digest(["official-png-2", permit, settings.digest, settings.image_template,
                               embedding_client.IMAGE_EDGE, fragment["sha256"], fragment["name"], fragment["location"]])
                prompts[key] = ""
                images[key] = (path, index)
                owners.setdefault(key, []).append((path, index))
                paths[f"{path}/{index}"] = (key,)
    target = store.Manifest(revision, retrieval.model_key(settings), _digest(paths), settings.dimensions, prompts, paths)
    return Plan(target, images, owners)


class _EntryKeys:
    """Bound the cache by chunk count. Never retain original content, query scope or vectors."""

    def __init__(self, limit: int):
        self.limit = limit
        self.count = 0
        self.lock = Lock()
        self.entries = OrderedDict()

    def get(self, scope: tuple, identity: str, item: dict, settings: EmbeddingSettings,
            channels: tuple[str, ...], deadline: float, permits=pixel_access.NONE) -> tuple[tuple[int, str, bool], ...]:
        # database._read_pair verifies the complete pair before the snapshot is
        # admitted. Unstamped, ad hoc inputs never populate or reuse this cache.
        if not searchable(item):
            return ()
        stamp = item.get("stamp")
        cacheable = identity == item.get("id") and isinstance(stamp, str) and len(stamp) == 64
        key = scope, identity, stamp
        if cacheable:
            with self.lock:
                if key in self.entries:
                    self.entries.move_to_end(key)
                    return self.entries[key]
            if database.pair_stamp(item) != stamp:
                raise ValueError("录入资料的理解副本修订不匹配")
        chunks = []
        item = serving_copy(item)
        omissions = _omissions(item)
        for index in range(len(item["fragments"])):
            if time.monotonic() >= deadline:
                raise TimeoutError
            permit = (permits.key(permits.revision, identity, item, index)
                      if item["fragments"][index].get("visual") else "")
            # Only pixel inputs have no text. Keep the modality on cache hits, never the prompt or threshold.
            digests = {key: not text for key, text in _inputs(item, index, settings, channels, omissions, permit)}
            chunks.extend((index, digest, image) for digest, image in digests.items())
        result = tuple(chunks)
        if cacheable and 0 < len(result) <= self.limit and time.monotonic() < deadline:
            with self.lock:
                if key not in self.entries:
                    while self.count + len(result) > self.limit:
                        _, removed = self.entries.popitem(last=False)
                        self.count -= len(removed)
                    self.entries[key] = result
                    self.count += len(result)
        return result


_entry_keys = _EntryKeys(32768)


def _read(path: Path, target: store.Manifest, deadline: float) -> dict[str, tuple[retrieval.Vector]]:
    """Validate only requested hashes so finished text remains usable while images build."""
    store.stamp(path)
    uri = ordinary_path(database.checked_file(path)).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.03)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        store.check_format(db)
        row = db.execute("SELECT generation,revision,model FROM metadata WHERE id=1").fetchone()
        if not row or not store.valid_generation(row[0]) or row[1:] != (target.revision, target.model):
            return {}
        vectors = {}
        for keys in batched(target.prompts, 128):
            placeholders = ",".join("?" for _ in keys)
            for key, value, fingerprint in db.execute(
                f"SELECT digest,value,checksum FROM vectors WHERE digest IN ({placeholders})", keys,
            ):
                if time.monotonic() >= deadline:
                    raise TimeoutError
                vectors[key] = (store.checked_chunk(target, key, value, fingerprint),)
        return vectors


def official_scores(settings: MaterialSettings, revision: str, vector: retrieval.Vector, paths: Iterable[str],
                    official: dict[str, dict], deadline: float) -> dict[str, float]:
    """Rerank only website paths admitted by hybrid_hits, reusing its text query vector."""
    if not official or settings.database is None or time.monotonic() >= deadline:
        return {}
    try:
        embedding = current_embedding(settings)
        if not embedding or not embedding.vision:
            return {}
        eligible = {path: official[path] for path in paths if path in official}
        if not eligible:
            return {}
        permits = pixel_access.fetch(revision, deadline)
        if not permits.frames:
            return {}
        requested = plan(revision, {}, embedding, ("image",), official=eligible, deadline=deadline, permits=permits)
        if not requested.images:
            return {}
        vectors = _read(cache_path(settings.database), requested.target, deadline)
        scores, fragments = {}, {}
        for key, value in retrieval.vector_scores(vector, vectors, vectors, deadline=deadline).items():
            if value >= embedding.image_threshold:
                for path, index in requested.owners[key]:
                    scores[path] = max(scores.get(path, -1.0), value)
                    fragments[path, index] = value
        if (scores and pixel_access.fetch(revision, deadline).covers(permits)
                and embedding == current_embedding(settings) and time.monotonic() < deadline):
            with database.reader(settings.database, timeout=0.01) as db:
                if database.read_head(db).revision == revision and time.monotonic() < deadline:
                    if preview_candidates.enabled():
                        preview_candidates.scores().update(fragments)
                    return scores
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, OverflowError, RecursionError):
        pass
    return {}


def language_prompt(query: str, settings: EmbeddingSettings) -> str | None:
    """Hint at the collection language for a Latin-script question with no accepted match."""
    if re.search(r"[\u4e00-\u9fff]", query) or len(re.findall("[a-zA-Z]{2,}", query)) < 3:
        return None
    try:
        return retrieval.query_prompt(query + " 请在中文资料中查找答案。", settings)
    except ValueError:
        return None


def _corroborated(candidates, owners, values, embedding, channels, deadline, permits):
    # The language hint can inflate the score of unrelated Chinese documents.
    # Require independent views of the same eligible fragment above threshold.
    # First narrow the work. The channel-specific check below decides which views count.
    minimum = embedding.min_similarity
    if "image" in channels:
        minimum = min(minimum, embedding.image_threshold)
    matches = {owner for key, value in values.items() if value >= minimum for owner in owners[key]}
    scores, omissions = {}, {}
    for identity, index in matches:
        if time.monotonic() >= deadline:
            raise TimeoutError
        item = serving_copy(candidates[identity])
        evidence = {}
        if identity not in omissions:
            omissions[identity] = _omissions(item)
        permit = permits.key(permits.revision, identity, item, index) if item["fragments"][index].get("visual") else ""
        for channel in channels:
            threshold = embedding.image_threshold if channel == "image" else embedding.min_similarity
            for key, _ in _inputs(item, index, embedding, (channel,), omissions[identity], permit):
                if values.get(key, -1) >= threshold:
                    evidence.setdefault(key, set()).add(channel)
        if len(evidence) >= 2 and len(set().union(*evidence.values())) >= 2:
            scores[identity, index] = max(values[key] for key in evidence)
    return scores


def score(settings: MaterialSettings, revision: str, query: str, candidates: dict[str, dict],
          *, channels: Iterable[str] = CHANNELS) -> dict[Fragment, float]:
    """Score the best matching channel per eligible fragment without requiring shared words."""
    if not candidates or settings.database is None:
        return {}
    attempt = SemanticAttempt(_SemanticBudget(0.45))
    deadline = attempt.budget.deadline
    if time.monotonic() >= deadline:
        return {}
    try:
        embedding = current_embedding(settings)
        if not embedding or database.head(settings.database).revision != revision:
            return {}
        channels = tuple(channel for channel in channels if embedding.vision or channel != "image")
        model = retrieval.model_key(embedding)
        permits = pixel_access.NONE
        if (("image" in channels or "copy" in channels)
                and any(p.get("visual") for item in candidates.values() for p in item["fragments"])):
            permits = pixel_access.fetch(revision, deadline)
        image_scope = None
        if "image" in channels:
            image_scope = embedding.digest, retrieval.prompt_digest(embedding.image_template)
        scope = revision, model, image_scope, channels, permits.scope()
        owners = defaultdict(list)
        images = set()
        for identity, item in candidates.items():
            if time.monotonic() >= deadline:
                return {}
            for index, key, image in _entry_keys.get(scope, identity, item, embedding, channels, deadline, permits):
                owners[key].append((identity, index))
                if image:
                    images.add(key)
        if not owners:
            return {}
        # A filtered read only needs the approved digest keys, never a full
        # build manifest, original prompts or a previous query's owner list.
        requested = store.Manifest(revision, model, "", embedding.dimensions, dict.fromkeys(owners, ""), {})
        path = cache_path(settings.database)
        vectors = _read(path, requested, deadline)
        # Never hold a database read lock while waiting on the local model.
        if not vectors or time.monotonic() >= deadline:
            return {}
        prompt = retrieval.query_prompt(query, embedding)
        vector = attempt.request(embedding_client.request_embeddings, embedding, prompt)
        deadline = attempt.budget.deadline
        scores = {}
        values = retrieval.vector_scores(vector, vectors, vectors, deadline=deadline)
        scored = len(values)
        for key, value in values.items():
            threshold = embedding.image_threshold if key in images else embedding.min_similarity
            if value >= threshold:
                for owner in owners[key]:
                    scores[owner] = max(scores.get(owner, -1.0), value)
        # Observation-only scores must not disable the existing English fallback for factual evidence.
        def factual(position: Fragment) -> bool:
            owner, index = position
            part = serving_copy(candidates[owner])["fragments"][index]
            return bool(part.get("facts") or part.get("records"))

        if (len(channels) > 1 and (hint := language_prompt(query, embedding)) and not any(map(factual, scores))
                and (not scores or any(factual(pos) for group in owners.values() for pos in group))):
            expanded = attempt.request(embedding_client.request_embeddings, embedding, hint)
            values = retrieval.vector_scores(expanded, vectors, vectors, deadline=deadline)
            scored += len(values)
            for position, value in _corroborated(candidates, owners, values, embedding, channels, deadline,
                                                 permits).items():
                scores.setdefault(position, value)
        if permits.frames and not pixel_access.fetch(revision, deadline).covers(permits):
            # A veto or policy change during the query invalidates all affected visual scores.
            text = plan(revision, candidates, embedding, channels, deadline=deadline)
            scores = {}
            for key, value in retrieval.vector_scores(vector, vectors, vectors, deadline=deadline).items():
                if value >= embedding.min_similarity:
                    for position in text.owners.get(key, ()):
                        scores[position] = max(scores.get(position, -1.0), value)
        if (embedding == current_embedding(settings) and database.head(settings.database).revision == revision
                and time.monotonic() < deadline):
            attempt.accept(scored, scores)
            return scores
    except (OSError, sqlite3.Error, http.client.HTTPException, ValueError, KeyError, TypeError,
            OverflowError, RecursionError):
        pass
    attempt.discard()
    return {}
