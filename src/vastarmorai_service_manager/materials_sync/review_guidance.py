"""Recheck one inference without passing private guidance to independent readers."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
import hmac
import re
import secrets
import unicodedata

import httpx
from vastarmorai_mcp_materials import evidence_projection as evidence

from . import catalog, evidence_review, knowledge_understand as understand, review_safety, vision_model
from .pipeline import contracts, progress, readers
from .summary_policy import EmptyMaterial, MissingSummary
from .vision import _Pause, _Unreleased

_SECRET = secrets.token_bytes(32)
_HASH = re.compile("[0-9a-f]{64}")


class Unconfirmed(ValueError):
    def __init__(self):
        super().__init__("无法从同一原件独立核实该观点，请核对原件及所选位置")


class Unsafe(Unconfirmed):
    def __init__(self, location, verdict):
        super().__init__()
        self.location = location
        self.verdict = verdict


class Retry(RuntimeError):
    def __init__(self):
        super().__init__("未取得有效的重新理解或独立复核结果")


def _seal(position, result):
    # Completed checkpoints may be replayed within this process only.
    return hmac.digest(_SECRET, bytes.fromhex(evidence.digest([position, result])), "sha256").hex()


def check(position: dict, suggestion: dict) -> None:
    """Verify private provenance before merging the proof with the original witnesses."""
    if not isinstance(position, dict) or not isinstance(suggestion, dict):
        raise Unconfirmed
    try:
        body = dict(suggestion)
        seal = body.pop("seal")
        if (isinstance(seal, str) and _HASH.fullmatch(seal)
                and hmac.compare_digest(seal, _seal(position, body))):
            return
    except (TypeError, KeyError, ValueError, RecursionError):
        pass
    raise Unconfirmed


def _position(position, guide):
    if (not isinstance(guide, str) or not guide.strip() or len(guide) > 1000
            or any(c not in "\n\t" and unicodedata.category(c) in ("Cc", "Cf", "Cs") for c in guide)
            or review_safety.FORGED.search(guide)):
        raise Unconfirmed
    if (position["kind"] not in ("fact", "observation") or position["channelSource"] not in ("knowledge", "official")
            or type(position["row"]) is not int or position["row"] != 0
            or type(position["index"]) is not int or position["index"] < 0
            or type(position["number"]) is not int or position["number"] < 0
            or type(position["pixelsOnly"]) is not bool
            or not isinstance(position["value"], str) or evidence.digest(position["value"]) != position["digest"]
            or not all(_HASH.fullmatch(position[k]) for k in ("guideRevision", "inputDigest", "source", "origin"))):
        raise Unconfirmed
    return contracts.Position(position["channelSource"], position["source"], position["number"], position["member"])


def _reopen(read, position, origin):
    view = read()
    if (view["location"] != position["location"] or not view.get("image") or view.get("records")
            or position["pixelsOnly"] and view["text"]
            or evidence.origin(view, position["source"]) != position["origin"]
            or origin.fingerprint([view]) != position["inputDigest"]):
        raise Unconfirmed
    if review_safety.FORGED.search(view["text"]):
        raise Unsafe(view["location"], "blocked")
    return view


def _safe(part):
    if part.get("safety") != "allowed":
        raise Unsafe(part["location"], "blocked" if part.get("safety") == "blocked" else "unknown")


def _values(part, kind):
    _safe(part)
    if kind == "observation":
        return [understand.observation(row) for row in part.get("_observations", ())]
    return part["candidates"][part["literalCount"]:]


def _match(position, guided, part):
    """Use only an independently derived value, retaining its actual occurrence number."""
    kind, index = position["kind"], position["index"]
    values = _values(part, kind)
    if values.count(guided) != 1:
        raise Unconfirmed
    match = values.index(guided)
    value = values[match]
    if kind == "observation":
        rows = part["_observations"]
        if index >= len(rows):
            raise Unconfirmed
        rows[index], rows[match] = rows[match], rows[index]
    else:
        # Empty slots do not become candidates. Keep the real table rows and literal passages.
        start = part["literalCount"]
        if not 0 <= index - start < 10:
            raise Unconfirmed
        part["candidates"][start:] = [None] * (index - start) + [value]
        part["rows"][start:] = [0] * (index - start + 1)
        part.pop("_observations", None)
    return value


async def _generate(vision, probe, read, guide, position, cancelled, pool):
    origin = _position(position, guide)
    kind, index = position["kind"], position["index"]
    if cancelled():
        raise CancelledError
    revision = (await readers.cpu(pool, vision.repository.head)).revision
    identities = (await vision.prepare(probe)).copy()
    if cancelled():
        raise CancelledError
    model = identities.get("visual")
    expected = model
    if position["channelSource"] == "official":
        from .official_understanding import _processor

        expected = _processor(identities)
    if not model or expected != position["model"]:
        raise Unconfirmed
    worker = getattr(vision, "_resident", None)
    policies = {stage: (vision.effort(stage), vision.execution_for(stage).copy())
                for stage in ("understand", "verify", "align")}

    def guard():
        if cancelled():
            raise CancelledError
        if (vision.identities != identities or not vision.current() or getattr(vision, "_resident", None) != worker
                or any((vision.effort(k), vision.execution_for(k)) != v for k, v in policies.items())):
            raise _Pause

    async def check_revision():
        # Each request is independently admitted against the live revision. Keep the
        # blind read and the subsequent alignment bound to the same original as well.
        if (await readers.cpu(pool, vision.repository.head)).revision != revision:
            raise catalog.StaleRevision("审核单的原件或证据已变化")
        guard()

    async def reopen():
        await check_revision()
        result = await readers.cpu(pool, _reopen, read, position, origin)
        await check_revision()
        return result

    async def dispatch(request):
        await check_revision()
        try:
            answer = await progress.dispatch(vision, probe, request, cancelled)
        except (CancelledError, _Pause, _Unreleased):
            raise
        except Exception:
            # A superseded or cancelled round cannot spend a retry on a stale failure.
            await check_revision()
            raise
        await check_revision()
        level, execution = policies[request.purpose]
        channel = "text" if request.purpose == "align" else "visual"
        if (not _HASH.fullmatch(getattr(request, "input_digest", ""))
                or getattr(request, "effort", None) != level
                or getattr(request, "execution", "") != execution[channel] or not execution[channel]):
            raise Unconfirmed
        return answer

    contracts.configure(dispatch, vision)
    view = await reopen()
    if view["text"] and evidence_review.conflicts([view["text"], guide], [guide], grouped=False):
        raise Unconfirmed
    focus = understand.extract(view)
    prompt, text = understand._reading(view, focus["text"], "", guide=guide, kind=kind)
    operation = contracts.request("understand", vision_model.deep_complete, prompt=prompt,
                                  image=view["image"], json_object=True)
    operation.location = [position["inputDigest"], position["guideRevision"]]
    answer = await dispatch(operation)
    understand._interpret(focus, answer, sent_text=text)
    guided = _values(focus, kind)
    if len(guided) != 1 or not guided[0]:
        raise Unconfirmed
    # No guide, prompted text, prior response or candidate enters the fresh read.
    del prompt, focus, answer, operation, view
    fresh = await reopen()
    operation = contracts.request("understand", understand.understand, fragment=fresh, context="")
    operation.location = position["inputDigest"]
    part = await dispatch(operation)
    value = _match(position, guided[0], part)
    del fresh, operation, guided
    original = await reopen()
    for field in ("owner", "url", "sha256", "name"):
        if field in original:
            part[field] = original[field]
    part.update(inputDigest=position["inputDigest"], actualByStage={"understand": policies["understand"][0]})
    # Strict review keeps incomplete responses retryable and uses the existing blind
    # image read, witness alignment, contradiction checks and numbered proofs.
    try:
        await evidence_review._run(part, original, [value] if kind == "fact" else [],
                                   dispatch, model, position["source"], None, strict=True)
    except (Unconfirmed, catalog.StaleRevision, vision_model.ContextOverflow):
        raise
    except (ValueError, RecursionError):
        _safe(part)
        raise Retry from None
    await check_revision()
    _safe(part)
    proof = evidence.approved(part, position["source"], kind).get(index)
    if (not proof or proof.get("stage") != "verify" or "manual" in proof
            or not _HASH.fullmatch(proof.get("blindInput", "")) or proof["origin"] != position["origin"]
            or proof["digest"] != evidence.digest(value) or proof.get("execution") != policies["align"][1]["text"]
            or proof["effort"] != policies["align"][0]):
        raise Unconfirmed
    witness = part["witnesses"][kind][proof["evidence"]]
    result = dict(guideRevision=position["guideRevision"], model=model, value=value,
                  proof=dict(proof, evidence=0), witnesses={kind: [witness]}, actualByStage=part["actualByStage"])
    return {**result, "seal": _seal(position, result)}


async def generate(vision, probe, read, guide: str, position: dict, cancelled) -> dict:
    """Return only a private, position-bound proof. Cancellation and preemption pass through."""
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="review-reader") as pool:
            return await _generate(vision, probe, read, guide, position.copy(), cancelled, pool)
    except (Unconfirmed, Retry, catalog.StaleRevision):
        raise
    except MissingSummary as exc:
        if exc.blocked:
            raise Unsafe(position["location"], "blocked") from None
        raise Retry from None
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (408, 425, 429) or exc.response.status_code >= 500:
            raise Retry from None
        raise Unconfirmed from None
    except (vision_model.InvalidReply, httpx.TransportError, TimeoutError, ConnectionError):
        raise Retry from None
    except (EmptyMaterial, ValueError, TypeError, KeyError, IndexError, RecursionError):
        raise Unconfirmed from None
