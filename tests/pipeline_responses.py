"""Stage-aware replies for tests concerned with the interpretation itself."""

from functools import wraps
import json


def matching(request):
    """Support equal fixture passages at their independent evidence addresses."""
    from tests.review_responses import response

    data = json.loads(request.keywords["prompt"].rsplit("\n", 1)[-1])
    available = dict(data["证据"])
    pairs = []
    for key, candidate in data["候选"].items():
        source = next((k for k, value in available.items() if value == candidate), None)
        if source is None:
            pairs.append((int(key), -1, "uncertain"))
        else:
            pairs.append((int(key), int(source), "supported"))
            del available[source]
    return response(*pairs)


def staged(generate):
    """Route preliminary checks and numbered alignment without changing a test's reader."""
    @wraps(generate)
    async def dispatch(*args, **kwargs):
        operation = next((arg for arg in (*args, *kwargs.values()) if hasattr(arg, "purpose")), None)
        purpose = getattr(operation, "purpose", None)
        if purpose == "validity":
            return "valid"
        if purpose == "align":
            return matching(operation)
        result = await generate(*args, **kwargs)
        if purpose in ("understand", "confirm"):
            for part in result if isinstance(result, list) else [result]:
                if isinstance(part, dict):
                    part.setdefault("safety", "allowed")
        return result

    return dispatch
