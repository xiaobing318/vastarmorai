"""Scripted summary responses for staged readings."""
from collections import Counter
from copy import deepcopy

from tests.pipeline_responses import staged

from vastarmorai_service_manager.materials_sync import knowledge_worker as worker


class Reading:
    """Reopen only durable checkpoint data between attempts, as a restarted worker would."""

    def __init__(self, item, decide):
        self.item = item
        self.initial = worker.initial(item, lambda: False)
        assert self.initial["state"] == "pending" and self.initial["fragments"] == []
        self.decide = decide
        self.seen = Counter()
        self.saved = None

    def save(self, checkpoint):
        self.saved = deepcopy(checkpoint)

    @staged
    async def generate(self, request):
        if request.purpose == "verify":
            return '{"blocked":false,"facts":[]}'
        if request.func is worker.understand.synthesize:
            return "综合说明"
        part = request.keywords.get("fragment") or request.keywords["overview"]
        label = part["location"]
        self.seen[label] += 1
        summary = self.decide(label, self.seen[label])
        result = {**worker.understand.extract(part), "summary": summary}
        return [result] if request.func is worker.understand.understand_chart else result

    async def read(self, attempt, *, model="v1", visual="v1"):
        return await worker.interpret(self.item, self.initial, deepcopy(self.saved),
                                      {"text": model, "visual": visual}, self.generate,
                                      self.save, lambda: False, attempt=attempt)
